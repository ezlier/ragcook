"""ask 最小闭环：检索 → 上下文 → LLM → 答案 + 来源。

用法：
    python scripts/ask.py "宫保鸡丁怎么做？"
    python scripts/ask.py "宫保鸡丁怎么做？" --no-llm --debug
    python scripts/ask.py "佛跳墙怎么做？"
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from cookrag.embeddings.embedding_service import EmbeddingService  # noqa: E402
from cookrag.generation.answer import answer_query  # noqa: E402
from cookrag.generation.context import ContextBuilder  # noqa: E402
from cookrag.retrieval.service import RetrievalService  # noqa: E402
from cookrag.retrieval.vector_retriever import VectorRetriever  # noqa: E402
from cookrag.schemas.retrieval import RetrievalConfig  # noqa: E402
from cookrag.storage.sqlite_store import DEFAULT_DB_PATH, SQLiteChunkStore  # noqa: E402
from cookrag.storage.vector_store import VectorStore  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CookRAG 问答")
    parser.add_argument("question", nargs="+", help="问题，可带空格")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--budget", type=int, default=3000)
    parser.add_argument("--min-similarity", type=float, default=0.55)
    parser.add_argument("--no-llm", action="store_true", help="只打印上下文，不调用模型")
    parser.add_argument("--debug", action="store_true", help="打印拒答原因与上下文统计")
    parser.add_argument(
        "--score-margin",
        type=float,
        default=0.10,
        help="上下文最多保留比 top1 低多少分的菜谱，默认 0.10",
    )
    parser.add_argument("--save", type=Path, default=None, help="把问答结果追加到 JSON 列表")
    parser.add_argument("--max-tokens", type=int, default=None, help="生成 token 上限")
    parser.add_argument("--stream", action="store_true", help="流式输出回答")

    return parser.parse_args()


def main() -> int:
    args = parse_args()
    question = " ".join(args.question)

    store = SQLiteChunkStore(args.db)
    print("正在加载 embedding 模型（首次约 10-20s）…", flush=True)  # 冷启动提示
    started = time.perf_counter()
    embedder = EmbeddingService()
    print(f"模型就绪：{time.perf_counter() - started:.1f}s", flush=True)

    service = RetrievalService(
        VectorRetriever(embedder, VectorStore()), store,
        RetrievalConfig(
            abstain_policy="name_guard",  # 生产入口必须显式指定
            top_k=args.top_k,
            min_similarity=args.min_similarity,
            max_chunks_per_recipe=6,  # 默认 2 会饿死上下文
        ),
    )
    builder = ContextBuilder(
        store, budget=args.budget, score_margin=args.score_margin,
    )

    stream_state = {"done": False}
    if args.no_llm:
        chat_fn = lambda messages: ""  # noqa: E731  不调用模型，只跑检索与上下文

    elif args.stream:
        from cookrag.generation.llm import chat

        def emit(token: str) -> None:
            if not stream_state["done"]:
                stream_state["done"] = True
                print(f"\n问题：{question}\n---------- 流式回答 ----------", flush=True)
            print(token, end="", flush=True)

        chat_fn = partial(chat, max_tokens=args.max_tokens, on_token=emit)

    else:
        from cookrag.generation.llm import chat  # 延迟导入：无 .env 时 --no-llm 也能跑
        chat_fn = partial(chat, max_tokens=args.max_tokens)

    started_answer = time.perf_counter()
    result = answer_query(question, service=service, builder=builder, chat_fn=chat_fn)
    total_ms = (time.perf_counter() - started_answer) * 1000

    if args.save is not None:
        record = {
            "question": question,
            "answered": result.answered,
            "answer": result.text,
            "context": result.context,
            "abstain_reason": result.abstain_reason,
            "sources": [
                {"recipe_id": s.recipe_id, "recipe_name": s.recipe_name,
                 "source_path": s.source_path, "score": s.score}
                for s in result.sources
            ],
        }
        records = json.loads(args.save.read_text("utf-8")) if args.save.exists() else []
        records.append(record)
        args.save.parent.mkdir(exist_ok=True, parents=True)
        args.save.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")

    if not stream_state["done"]:
        print(f"\n问题：{question}")
    if not result.answered:
        print(f"\n{result.text}")
    elif args.no_llm:
        print(f"\n---------- 上下文（{result.context_chars} 字）----------\n{result.context}")
    else:
        if args.stream:
            print()
        else:
            print(f"\n---------- 回答 ----------\n{result.text}")

    if result.sources:
        print("\n---------- 来源 ----------")
        for index, source in enumerate(result.sources, 1):
            print(f"  {index}. {source.recipe_name}  {source.score:.3f}  {source.source_path}")

    if args.debug:
        print(
            f"\n[debug] policy={result.policy} abstain={result.abstain_reason} "
            f"ctx={result.context_chars} 检索={result.latency_ms:.0f}ms "
            f"总={total_ms:.0f}ms notes={result.notes}"
        )

    store.close()
    return 0 if result.answered else 2  # 2 = 拒答，便于脚本化判断


if __name__ == "__main__":
    raise SystemExit(main())
