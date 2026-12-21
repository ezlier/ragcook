"""多轮 chat CLI：检索 → 上下文 → LLM → 回答 + 来源，支持追问改写与斜杠命令。

命令：/clear 清空历史；/sources 上一轮来源；/history 历史；/debug 上一轮调试；/exit 退出
"""

from __future__ import annotations

import argparse
import sys
import time
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from cookrag.embeddings.embedding_service import EmbeddingService  # noqa: E402
from cookrag.generation.answer import Answer, answer_query  # noqa: E402
from cookrag.generation.context import ContextBuilder  # noqa: E402
from cookrag.generation.session import (  # noqa: E402
    ChatSession,
    format_debug,
    format_history,
    format_sources,
)
from cookrag.retrieval.service import RetrievalService  # noqa: E402
from cookrag.retrieval.vector_retriever import VectorRetriever  # noqa: E402
from cookrag.schemas.retrieval import RetrievalConfig  # noqa: E402
from cookrag.storage.sqlite_store import DEFAULT_DB_PATH, SQLiteChunkStore  # noqa: E402
from cookrag.storage.vector_store import VectorStore  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CookRAG 多轮问答")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--budget", type=int, default=3000)
    parser.add_argument("--min-similarity", type=float, default=0.55)
    parser.add_argument("--score-margin", type=float, default=0.10)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--max-history", type=int, default=20)
    parser.add_argument("--no-llm", action="store_true", help="只跑检索与上下文，不调模型")
    parser.add_argument("--stream", action="store_true", help="流式输出回答")
    parser.add_argument("--debug", action="store_true", help="每轮打印调试信息")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    store = SQLiteChunkStore(args.db)
    recipe_names = store.list_recipe_names()
    ingredients = store.list_recipe_ingredients()

    print("正在加载 embedding 模型（首次约 10-20s）…", flush=True)
    started = time.perf_counter()
    embedder = EmbeddingService()
    print(f"模型就绪：{time.perf_counter() - started:.1f}s", flush=True)

    service = RetrievalService(
        VectorRetriever(embedder, VectorStore()), store,
        RetrievalConfig(
            abstain_policy="name_guard",  # 生产入口必须显式指定
            top_k=args.top_k,
            min_similarity=args.min_similarity,
            max_chunks_per_recipe=6,
        ),
    )
    builder = ContextBuilder(store, budget=args.budget, score_margin=args.score_margin)

    def answer_fn(query: str) -> Answer:
        if args.no_llm:
            chat_fn = lambda messages: ""  # noqa: E731
        elif args.stream:
            from cookrag.generation.llm import chat

            def emit(token: str) -> None:
                print(token, end="", flush=True)

            chat_fn = partial(chat, max_tokens=args.max_tokens, on_token=emit)
        else:
            from cookrag.generation.llm import chat

            chat_fn = partial(chat, max_tokens=args.max_tokens)
        return answer_query(query, service=service, builder=builder, chat_fn=chat_fn)

    session = ChatSession(
        answer_fn=answer_fn,
        recipe_names=recipe_names,
        ingredients_by_recipe=ingredients,
        max_history=args.max_history,
    )

    print("CookRAG 多轮问答：输入问题；/sources /history /debug /clear /exit")
    while True:
        try:
            line = input("\n你> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue

        if line.startswith("/"):
            command = line.split()[0].lower()
            if command in {"/exit", "/quit"}:
                break
            if command == "/clear":
                session.clear()
                print("会话历史已清空")
            elif command == "/sources":
                print(format_sources(session.last_sources()))
            elif command == "/history":
                print(format_history(session.history))
            elif command == "/debug":
                turns = session.history
                print(format_debug(turns[-1]) if turns else "暂无历史")
            else:
                print(f"未知命令：{command}（可用 /sources /history /debug /clear /exit）")
            continue

        prepared = session.prepare(line)
        print(f"\n问题：{prepared.question}")
        if prepared.rewritten:
            print(f"（追问改写 → {prepared.search_query}）")

        started_turn = time.perf_counter()
        answer = answer_fn(prepared.search_query)
        total_ms = (time.perf_counter() - started_turn) * 1000
        session.record(prepared, answer)

        if not answer.answered:
            print(f"\n{answer.text}")
        elif args.no_llm:
            print(f"\n---------- 上下文（{answer.context_chars} 字）----------\n{answer.context}")
        elif args.stream:
            print()
        else:
            print(f"\n---------- 回答 ----------\n{answer.text}")

        if answer.sources:
            print("\n---------- 来源 ----------")
            for index, source in enumerate(answer.sources, 1):
                print(f"  {index}. {source.recipe_name}  {source.score:.3f}  {source.source_path}")

        if args.debug:
            print(
                f"\n[debug] policy={answer.policy} abstain={answer.abstain_reason} "
                f"ctx={answer.context_chars} 检索={answer.latency_ms:.0f}ms "
                f"总={total_ms:.0f}ms notes={answer.notes}"
            )

    store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
