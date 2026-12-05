"""从 SQLite 重建 Chroma 向量索引。

职责单一：读取事实层的 chunk，向量化后写入 Chroma。
- 写入 documents 的是 `text`（干净正文）；
- 送去 embedding 的是 `embed_text`（附带菜名与章节标题）。

用法：
    python scripts/index.py                 # 全量重建
    python scripts/index.py --limit 32      # 只重建前 32 条，做冒烟测试
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from tqdm import tqdm  # noqa: E402

from cookrag.embeddings.embedding_service import EmbeddingService  # noqa: E402
from cookrag.storage.sqlite_store import DEFAULT_DB_PATH, SQLiteChunkStore  # noqa: E402
from cookrag.storage.vector_store import DEFAULT_CHROMA_DIR, VectorStore  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="从 SQLite 重建 Chroma 索引")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--chroma", type=Path, default=DEFAULT_CHROMA_DIR)
    parser.add_argument("--collection", default="howtocook_recipes")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int, default=None, help="只重建前 N 条")
    parser.add_argument("--build-id", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    store = SQLiteChunkStore(args.db)
    total = store.count()

    if total == 0:
        print("SQLite 中没有 chunk，请先运行 scripts/ingest.py", file=sys.stderr)
        return 1

    batch_size = args.limit or total
    build_id = args.build_id or datetime.now().strftime("%Y%m%d_%H%M%S")

    print(f"SQLite：{args.db}")
    print(f"待重建 chunk：{batch_size} / {total}")
    print(f"build_id：{build_id}")

    embedder = EmbeddingService(
        model_name="BAAI/bge-m3",
        batch_size=8,
        max_length=1024,
    )
    vector_store = VectorStore(
        persist_dir=str(args.chroma),
        collection_name=args.collection,
    )
    vector_store.reset_collection(build_id=build_id, chunk_count=batch_size)

    started = time.perf_counter()
    written = 0
    sample_document = ""

    with tqdm(total=batch_size, desc="Embedding & Indexing", unit="chunk") as progress:
        batches = store.iter_batches(batch_size=args.batch_size)

        for batch in batches:
            if written >= batch_size:
                break
            if written + len(batch) > batch_size:
                batch = batch[: batch_size - written]

            ids = [item["id"] for item in batch]
            documents = [item["text"] for item in batch]
            embed_inputs = [item["embed_text"] for item in batch]
            metadatas = [dict(item["metadata"], build_id=build_id) for item in batch]

            embeddings = embedder.embed_documents(embed_inputs)

            vector_store.upsert(
                ids=ids,
                texts=documents,
                embeddings=embeddings,
                metadatas=metadatas,
            )

            written += len(batch)
            progress.update(len(batch))

            if not sample_document and documents:
                sample_document = documents[0]

    elapsed = time.perf_counter() - started
    records = vector_store.count()

    print("\n========== 索引重建完成 ==========")
    print(f"写入 chunk：{written}")
    print(f"Chroma 记录：{records}")
    print(f"耗时：{elapsed:.1f}s（{written / max(elapsed, 1e-6):.1f} chunk/s）")
    print(f"collection metadata：{vector_store.metadata()}")

    if sample_document:
        print(f"\n样例 documents（应为干净正文）：\n{sample_document[:120]}")

    return 0 if records == written else 1


if __name__ == "__main__":
    raise SystemExit(main())
