"""把检索候选池落盘，并输出失败归因表。

用法：
    python scripts/dump_candidates.py --candidate-k 100
    python scripts/dump_candidates.py --limit 5 --with-text          # 冒烟测试
    python scripts/dump_candidates.py --from-dump data/evaluation/xxx.json   # 只重打报告

产物：
    data/evaluation/candidates_<build_id>_k<k>.json

为什么落盘而不是每次都跑检索：
    45 条 query 的候选池一次检索要加载 bge-m3 + 查 Chroma（分钟级），
    而融合策略、阈值、章节权重的实验只需要 chunk 级 similarity 与 rank。
    落盘之后所有排序实验都退化成纯 Python 计算（秒级），
    并且实验之间共享同一批候选，指标差异只可能来自排序逻辑本身。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

for path in (SRC, ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from cookrag.embeddings.embedding_service import EmbeddingService
from cookrag.evaluation.attribution import classify, render_report, summarize
from cookrag.evaluation.dataset_io import (
    build_path_map,
    load_dataset,
    load_recipe_metadata,
    prepare_queries,
)
from cookrag.retrieval.fusion import dedupe_by_chunk_id
from cookrag.retrieval.query import RecipeNameIndex
from cookrag.retrieval.service import RetrievalService
from cookrag.retrieval.vector_retriever import VectorRetriever
from cookrag.schemas.retrieval import RetrievalConfig
from cookrag.storage.vector_store import VectorStore

DEFAULT_OUTPUT_DIR = ROOT / "data" / "evaluation"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CookRAG 候选池落盘与失败归因")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=ROOT / "tests" / "evaluation" / "dataset.json",
    )
    parser.add_argument("--candidate-k", type=int, default=100)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--min-similarity", type=float, default=0.55)
    parser.add_argument("--name-boost", type=float, default=0.1)
    parser.add_argument("--limit", type=int, default=None, help="只跑前 N 条，便于调试")
    parser.add_argument(
        "--with-text",
        action="store_true",
        help="把 chunk 正文一并落盘（后续做上下文实验时需要，文件会大一个量级）",
    )
    parser.add_argument(
        "--from-dump",
        type=Path,
        default=None,
        help="跳过检索，直接对已有 dump 重新计算归因（改完归因逻辑后重放）",
    )
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def build_service(config: RetrievalConfig):
    embedder = EmbeddingService()
    store = VectorStore()
    retriever = VectorRetriever(embedder, store)
    return RetrievalService(retriever, store, config), store


def dump_chunks(chunks, with_text: bool) -> list[dict]:
    records = []

    for rank, chunk in enumerate(chunks, 1):
        record = {
            "chunk_id": chunk.chunk_id,
            "recipe_id": chunk.recipe_id,
            "recipe_name": chunk.recipe_name,
            "category": chunk.category,
            "section": chunk.section,
            "section_title": chunk.section_title,
            "source_path": chunk.source_path,
            "similarity": round(chunk.similarity, 6),
            "rank": rank,
        }
        if with_text:
            record["text"] = chunk.text
        records.append(record)

    return records


def collect(args: argparse.Namespace) -> dict:
    config = RetrievalConfig(
        top_k=args.top_k,
        candidate_k=args.candidate_k,
        min_similarity=args.min_similarity,
        name_boost=args.name_boost,
    )

    dataset = load_dataset(args.dataset)
    service, store = build_service(config)

    total_records = store.count()
    if total_records == 0:
        raise SystemExit("向量库为空，请先运行 python scripts/index.py")

    print(f"索引记录数：{total_records}")

    # 预热一次，避免第一条 query 把模型初始化时间算进耗时
    service.search_raw("预热查询", 1)

    metadatas, metadata_source = load_recipe_metadata(store)
    print(f"元数据来源：{metadata_source}（{len(metadatas)} 道菜）")

    path_to_id = build_path_map(metadatas)
    name_index = RecipeNameIndex(metadatas)
    prepared, skipped = prepare_queries(dataset, path_to_id, name_index)

    if args.limit:
        prepared = prepared[: args.limit]

    if skipped:
        print(f"\n跳过 {len(skipped)} 条：")
        for query_id, reason in skipped:
            print(f"  - {query_id}: {reason}")

    if not prepared:
        raise SystemExit("没有可评估的 query")

    queries = []
    started = time.perf_counter()

    for item in prepared:
        chunks = dedupe_by_chunk_id(service.search_raw(item["question"], config.candidate_k))
        queries.append({
            "id": item["id"],
            "question": item["question"],
            "type": item["type"],
            "relevant": sorted(item["relevant"]),
            "normalized": item["normalized"],
            "matched_name": item["matched_name"],
            "name_ids": sorted(item["name_ids"]),
            "chunks": dump_chunks(chunks, args.with_text),
        })

    elapsed = time.perf_counter() - started
    print(f"\n候选池落盘：{len(queries)} 条 query，{elapsed:.1f}s")

    collection_meta = store.metadata()

    return {
        "meta": {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "dataset": str(args.dataset),
            "build_id": collection_meta.get("build_id"),
            "embedding_model": collection_meta.get("embedding_model"),
            "chunk_count": total_records,
            "metadata_source": metadata_source,
            "with_text": args.with_text,
            "config": config.model_dump(),
        },
        "skipped": [{"id": query_id, "reason": reason} for query_id, reason in skipped],
        "queries": queries,
    }


def attach_attribution(payload: dict) -> dict:
    """基于 dump 重新计算归因，允许改完逻辑后对同一份候选重放。"""

    config = RetrievalConfig(**payload["meta"]["config"])
    rows = []

    for query in payload["queries"]:
        result = classify(
            query["chunks"],
            set(query["relevant"]),
            config,
            set(query.get("name_ids") or []),
        )
        rows.append({
            "id": query["id"],
            "question": query["question"],
            "type": query["type"],
            **result,
        })

    payload["attribution"] = {"rows": rows, "summary": summarize(rows)}
    return payload


def main() -> int:
    args = parse_args()

    if args.from_dump:
        payload = json.loads(args.from_dump.read_text(encoding="utf-8"))
        payload = attach_attribution(payload)
        print(render_report(payload["attribution"]["rows"], payload["attribution"]["summary"]))
        return 0

    payload = collect(args)
    payload = attach_attribution(payload)

    rows = payload["attribution"]["rows"]
    print(render_report(rows, payload["attribution"]["summary"]))

    output = args.output
    if output is None:
        build_id = payload["meta"]["build_id"] or datetime.now().strftime("%Y%m%d_%H%M%S")
        output = DEFAULT_OUTPUT_DIR / f"candidates_{build_id}_k{args.candidate_k}.json"

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"\n候选池与归因已写入：{output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
