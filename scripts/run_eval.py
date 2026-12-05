"""检索评测入口。

用法：
    python scripts/run_eval.py --mode all --sweep
    python scripts/run_eval.py --mode collapse --min-similarity 0.5
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

for path in (SRC, ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from cookrag.embeddings.embedding_service import EmbeddingService
from cookrag.retrieval.fusion import collapse_by_recipe, dedupe_by_chunk_id
from cookrag.retrieval.query import RecipeNameIndex, normalize_query
from cookrag.retrieval.service import RetrievalService
from cookrag.retrieval.vector_retriever import VectorRetriever
from cookrag.schemas.retrieval import RetrievalConfig
from cookrag.storage.sqlite_store import DEFAULT_DB_PATH, SQLiteChunkStore
from cookrag.storage.vector_store import VectorStore
from tests.evaluation.evaluator import aggregate, evaluate_case


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CookRAG 检索评测")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=ROOT / "tests" / "evaluation" / "dataset.json",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--candidate-k", type=int, default=40)
    parser.add_argument("--min-similarity", type=float, default=0.55)
    parser.add_argument(
        "--mode",
        choices=["baseline", "collapse", "collapse_boost", "all"],
        default="all",
    )
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="对 min_similarity 做扫描，复用同一批召回结果",
    )
    parser.add_argument(
        "--sweep-values",
        default="0.40,0.45,0.50,0.55,0.60",
        help="逗号分隔的阈值列表，仅 --sweep 时生效",
    )
    parser.add_argument("--limit", type=int, default=None, help="只跑前 N 条，便于调试")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="结果 JSON 路径，默认写入 tests/evaluation/results/",
    )
    return parser.parse_args()


def load_dataset(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError("dataset.json 必须是 JSON 数组")

    return data


def build_service(config: RetrievalConfig):
    embedder = EmbeddingService()
    store = VectorStore()
    retriever = VectorRetriever(embedder, store)
    service = RetrievalService(retriever, store, config)
    return service, store


def load_recipe_metadata(store: VectorStore) -> tuple[list[dict], str]:
    """优先从 SQLite 事实层读取菜谱元数据，缺失时回退到 Chroma。

    事实层是唯一可信来源：即使向量库被重建或部分损坏，
    菜名索引与 source_path → recipe_id 映射也不受影响。
    """

    if Path(DEFAULT_DB_PATH).exists():
        with SQLiteChunkStore(DEFAULT_DB_PATH) as sqlite_store:
            rows = sqlite_store.list_recipe_metadata()
        if rows:
            return rows, "sqlite"

    return store.list_recipe_metadata(), "chroma"


def build_path_map(metadatas: list[dict]) -> dict[str, str]:
    mapping = {}

    for metadata in metadatas:
        source_path = metadata.get("source_path")
        recipe_id = metadata.get("recipe_id")

        if (
            isinstance(source_path, str)
            and isinstance(recipe_id, str)
            and source_path
            and recipe_id
        ):
            mapping[source_path] = recipe_id

    return mapping


def prepare_queries(
    dataset: list[dict],
    path_to_id: dict[str, str],
    name_index: RecipeNameIndex,
):
    prepared = []
    skipped = []

    for item in dataset:
        query_id = item.get("id") or item.get("question", "<unknown>")
        question = item.get("question")
        query_type = item.get("type", "unknown")
        sources = item.get("relevant_sources") or []

        if not isinstance(question, str) or not question.strip():
            skipped.append((query_id, "缺少 question"))
            continue

        if not isinstance(sources, list):
            skipped.append((query_id, "relevant_sources 必须是数组"))
            continue

        missing = [source for source in sources if source not in path_to_id]
        if missing:
            skipped.append((query_id, f"source_path 不存在：{missing}"))
            continue

        if not sources and query_type != "no_answer":
            skipped.append((query_id, "relevant_sources 为空但 type 不是 no_answer"))
            continue

        normalized = normalize_query(question)
        matched_name, matched_ids = name_index.match(normalized)
        boosted_ids = (
            set(matched_ids)
            if matched_name
            and RecipeNameIndex.is_name_query(normalized, matched_name)
            else set()
        )

        prepared.append({
            "id": query_id,
            "question": question,
            "type": query_type,
            "relevant": {path_to_id[source] for source in sources},
            "normalized": normalized,
            "matched_name": matched_name,
            "name_ids": boosted_ids,
        })

    return prepared, skipped


def retrieve_all(
    service: RetrievalService,
    prepared: list[dict],
    candidate_k: int,
):
    cached = []

    for item in prepared:
        started = time.perf_counter()
        chunks = dedupe_by_chunk_id(
            service.search_raw(item["question"], candidate_k)
        )
        latency_ms = (time.perf_counter() - started) * 1000
        cached.append((chunks, latency_ms))

    return cached


def baseline_rank(chunks, k: int) -> list[str]:
    seen = set()
    recipe_ids = []

    for chunk in chunks[:k]:
        if chunk.recipe_id not in seen:
            seen.add(chunk.recipe_id)
            recipe_ids.append(chunk.recipe_id)

    return recipe_ids


def run_config(
    prepared: list[dict],
    cached: list[tuple[list, float]],
    config: RetrievalConfig,
    mode: str,
) -> list[dict]:
    rows = []

    for item, (chunks, retrieval_ms) in zip(prepared, cached, strict=False):
        started = time.perf_counter()

        if mode == "baseline":
            recipe_ids = baseline_rank(chunks, config.top_k)
            unique_count = len({
                chunk.recipe_id for chunk in chunks[:config.top_k]
            })
            matched_name = None
            boosted = False
        else:
            boosted_ids = (
                item["name_ids"] if mode == "collapse_boost" else set()
            )
            recipes = collapse_by_recipe(chunks, config, boosted_ids)
            recipe_ids = [recipe.recipe_id for recipe in recipes]
            unique_count = len(recipes)
            matched_name = item["matched_name"] if mode == "collapse_boost" else None
            boosted = bool(boosted_ids) if mode == "collapse_boost" else False

        overhead_ms = (time.perf_counter() - started) * 1000
        latency_ms = retrieval_ms + overhead_ms

        is_no_answer = item["type"] == "no_answer" or not item["relevant"]

        row = {
            "id": item["id"],
            "question": item["question"],
            "type": item["type"],
            "relevant_ids": sorted(item["relevant"]),
            "retrieved_ids": recipe_ids,
            "unique": unique_count,
            "latency_ms": latency_ms,
            "matched_name": matched_name,
            "boosted": boosted,
            "no_answer_hit": None,
            "metrics": None,
        }

        if is_no_answer:
            row["no_answer_hit"] = 1.0 if not recipe_ids else 0.0
        else:
            row["metrics"] = evaluate_case(
                item["relevant"],
                recipe_ids,
                config.top_k,
            )

        rows.append(row)

    return rows


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0

    ordered = sorted(values)
    position = (len(ordered) - 1) * p / 100
    lower = math.floor(position)
    upper = math.ceil(position)

    if lower == upper:
        return ordered[int(position)]

    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def summarize(rows: list[dict]) -> dict:
    answerable = [row for row in rows if row["metrics"] is not None]
    no_answer = [row for row in rows if row["no_answer_hit"] is not None]

    summary = aggregate([row["metrics"] for row in answerable])

    summary["unique@k"] = (
        sum(row["unique"] for row in answerable) / len(answerable)
        if answerable else 0.0
    )
    summary["no_answer_acc"] = (
        sum(row["no_answer_hit"] for row in no_answer) / len(no_answer)
        if no_answer else 0.0
    )
    summary["p95_ms"] = percentile([row["latency_ms"] for row in rows], 95)
    summary["n_answerable"] = len(answerable)
    summary["n_no_answer"] = len(no_answer)

    return summary


def summarize_by_type(rows: list[dict]) -> dict:
    buckets = defaultdict(list)

    for row in rows:
        buckets[row["type"]].append(row)

    return {
        query_type: summarize(type_rows)
        for query_type, type_rows in sorted(buckets.items())
    }


def format_run(run: dict) -> str:
    summary = run["summary"]
    threshold = "-" if run["threshold"] is None else f"{run['threshold']:.2f}"

    return (
        f"{run['mode']:<16} {threshold:>9} "
        f"{summary.get('hit@k', 0):>10.4f} "
        f"{summary.get('recall@k', 0):>10.4f} "
        f"{summary.get('mrr', 0):>8.4f} "
        f"{summary.get('ndcg@k', 0):>8.4f} "
        f"{summary.get('unique@k', 0):>9.2f} "
        f"{summary.get('no_answer_acc', 0):>7.2f} "
        f"{summary.get('p95_ms', 0):>8.1f} "
        f"{len(run['rows']):>4d}"
    )


def print_runs(runs: list[dict]):
    print("\n检索评测结果")
    print("-" * 110)
    print(
        f"{'mode':<16} {'thr':>9} {'Hit@K':>10} {'Recall@K':>10} "
        f"{'MRR':>8} {'nDCG@K':>8} {'Unique@K':>9} {'NoAns':>7} "
        f"{'p95(ms)':>8} {'N':>4}"
    )

    for run in runs:
        print(format_run(run))

    print("-" * 110)

    for run in runs:
        threshold = "-" if run["threshold"] is None else f"{run['threshold']:.2f}"
        print(f"\n[{run['mode']} thr={threshold}] 按类型：")

        for query_type, summary in run["by_type"].items():
            total = summary.get("n_answerable", 0) + summary.get("n_no_answer", 0)

            if query_type == "no_answer":
                print(
                    f"  {query_type:<16} "
                    f"NoAns={summary.get('no_answer_acc', 0):.2f} "
                    f"N={total}"
                )
                continue

            print(
                f"  {query_type:<16} "
                f"Hit@K={summary.get('hit@k', 0):.3f} "
                f"MRR={summary.get('mrr', 0):.3f} "
                f"nDCG@K={summary.get('ndcg@k', 0):.3f} "
                f"NoAns={summary.get('no_answer_acc', 0):.2f} "
                f"N={total}"
            )


def main() -> int:
    args = parse_args()

    dataset = load_dataset(args.dataset)
    config = RetrievalConfig(
        top_k=args.top_k,
        candidate_k=args.candidate_k,
        min_similarity=args.min_similarity,
    )

    service, store = build_service(config)

    total_records = store.count()
    if total_records == 0:
        print(
            "向量库为空，请先运行 python scripts/build_vector_index.py",
            file=sys.stderr,
        )
        return 1

    print(f"索引记录数：{total_records}")

    # 预热一次，避免第一条查询把模型初始化时间算进 p95
    try:
        service.search_raw("预热查询", 1)
    except Exception as error:
        print(f"预热失败：{error}", file=sys.stderr)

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
        print("没有可评估的 query", file=sys.stderr)
        return 1

    cached = retrieve_all(service, prepared, config.candidate_k)

    modes = (
        ["baseline", "collapse", "collapse_boost"]
        if args.mode == "all"
        else [args.mode]
    )

    sweep_values = []
    if args.sweep:
        sweep_values = [
            float(value)
            for value in args.sweep_values.split(",")
            if value.strip()
        ]

    runs = []

    for mode in modes:
        if mode == "baseline":
            rows = run_config(prepared, cached, config, mode)
            runs.append({
                "mode": mode,
                "threshold": None,
                "summary": summarize(rows),
                "by_type": summarize_by_type(rows),
                "rows": rows,
            })
            continue

        thresholds = sweep_values or [config.min_similarity]

        for threshold in thresholds:
            current_config = config.model_copy(
                update={"min_similarity": threshold}
            )
            rows = run_config(prepared, cached, current_config, mode)
            runs.append({
                "mode": mode,
                "threshold": threshold,
                "summary": summarize(rows),
                "by_type": summarize_by_type(rows),
                "rows": rows,
            })

    print_runs(runs)

    output = args.output or (
        ROOT
        / "tests"
        / "evaluation"
        / "results"
        / f"run_{datetime.now():%Y%m%d_%H%M%S}.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "dataset": str(args.dataset),
        "config": config.model_dump(),
        "sweep_values": sweep_values,
        "skipped": [
            {"id": query_id, "reason": reason}
            for query_id, reason in skipped
        ],
        "runs": runs,
    }

    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"\n明细已写入：{output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
