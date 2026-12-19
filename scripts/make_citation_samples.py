"""生成引用一致性检查样本：从 dataset_dev.json 取固定 10 条，真调 LLM 并落盘。

用法（PowerShell，先设 $env:HF_HUB_OFFLINE="1"）：
    .venv/Scripts/python.exe scripts/make_citation_samples.py
    .venv/Scripts/python.exe scripts/make_citation_samples.py --force
    .venv/Scripts/python.exe scripts/make_citation_samples.py --ids name_001,step_002

已有样本默认跳过，可中断后续跑；只读 dataset_dev，不碰 test。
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

from cookrag.embeddings.embedding_service import EmbeddingService  # noqa: E402
from cookrag.generation.answer import answer_query  # noqa: E402
from cookrag.generation.context import ContextBuilder  # noqa: E402
from cookrag.generation.llm import chat  # noqa: E402
from cookrag.retrieval.service import RetrievalService  # noqa: E402
from cookrag.retrieval.vector_retriever import VectorRetriever  # noqa: E402
from cookrag.schemas.retrieval import RetrievalConfig  # noqa: E402
from cookrag.storage.sqlite_store import DEFAULT_DB_PATH, SQLiteChunkStore  # noqa: E402
from cookrag.storage.vector_store import VectorStore  # noqa: E402

DATASET = ROOT / "tests" / "evaluation" / "dataset_dev.json"
DEFAULT_OUTPUT = ROOT / "data" / "evaluation" / "citation_samples.json"
SAMPLE_IDS = [
    "name_001",        # 宫保鸡丁（已人工验收）
    "name_003",        # 糖醋排骨
    "step_002",        # 奶油蘑菇汤
    "step_003",        # 戚风蛋糕烤多久（高置信）
    "step_004",        # 清蒸鲈鱼蒸几分钟（高置信）
    "quantity_002",    # 淡奶油用量
    "ingredient_001",  # 多菜上下文
    "multi_003",       # 不用烤箱的甜点
    "semantic_004",    # 奶香浓郁的汤
    "no_answer_001",   # 佛跳墙：验证拒答跳过
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="生成引用一致性检查的真实问答样本")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--ids", default=",".join(SAMPLE_IDS))
    parser.add_argument("--force", action="store_true", help="重跑已存在的样本")
    return parser.parse_args()


def load_existing(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    args = parse_args()
    wanted = [item.strip() for item in args.ids.split(",") if item.strip()]
    dataset = {
        item["id"]: item
        for item in json.loads(args.dataset.read_text(encoding="utf-8"))
    }
    missing = [sample_id for sample_id in wanted if sample_id not in dataset]
    if missing:
        raise SystemExit(f"dataset 中不存在这些 id：{missing}")

    existing = [] if args.force else load_existing(args.output)
    done = {item.get("id") for item in existing}
    todo = [sample_id for sample_id in wanted if sample_id not in done]
    if not todo:
        print("所有样本已存在，无需重跑（用 --force 重跑）")
        return 0

    store = SQLiteChunkStore(DEFAULT_DB_PATH)
    print("加载 embedding 模型…", flush=True)
    service = RetrievalService(
        VectorRetriever(EmbeddingService(), VectorStore()),
        store,
        RetrievalConfig(
            abstain_policy="name_guard",   # 与 ask.py 生产入口一致
            top_k=3,
            min_similarity=0.55,
            max_chunks_per_recipe=6,
        ),
    )
    builder = ContextBuilder(store, budget=3000, score_margin=0.10)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    for sample_id in todo:
        item = dataset[sample_id]
        t0 = time.perf_counter()
        result = answer_query(
            item["question"], service=service, builder=builder, chat_fn=chat,
        )
        record = {
            "id": sample_id,
            "type": item["type"],
            "question": item["question"],
            "answered": result.answered,
            "answer": result.text,
            "context": result.context,
            "abstain_reason": result.abstain_reason,
            "sources": [
                {
                    "recipe_id": s.recipe_id,
                    "recipe_name": s.recipe_name,
                    "source_path": s.source_path,
                    "score": round(s.score, 3),
                }
                for s in result.sources
            ],
            "generated_at": datetime.now().isoformat(timespec="seconds"),
        }
        existing = [r for r in existing if r.get("id") != sample_id]
        existing.append(record)
        args.output.write_text(
            json.dumps(existing, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(
            f"[{sample_id}] answered={result.answered} "
            f"{time.perf_counter() - t0:.0f}s -> {args.output}",
            flush=True,
        )

    store.close()
    print(f"完成 {len(todo)} 条，总耗时 {time.perf_counter() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
