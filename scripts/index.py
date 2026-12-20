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
from cookrag.storage.index_builder import full_rebuild, incremental_rebuild
from cookrag.storage.index_state import STATE_FILENAME
from cookrag.storage.sqlite_store import DEFAULT_DB_PATH, SQLiteChunkStore  # noqa: E402
from cookrag.storage.vector_store import DEFAULT_CHROMA_DIR, EMBEDDING_MODEL, VectorStore  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="从 SQLite 重建 Chroma 索引")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--chroma", type=Path, default=DEFAULT_CHROMA_DIR)
    parser.add_argument("--collection", default="howtocook_recipes")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int, default=None, help="全量冒烟：只重建前 N 条")
    parser.add_argument("--build-id", default=None)
    parser.add_argument("--changed-only", action="store_true", help="只重建 content_hash 变化的文档")
    parser.add_argument("--doc-id", action="append", default=None, help="强制重建该 doc_id（可重复）")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    incremental = args.changed_only or bool(args.doc_id)
    if incremental and args.limit is not None:
        raise SystemExit("--limit 只能用于全量冒烟，不能与 --changed-only / --doc-id 同用")
    if incremental and args.build_id:
        raise SystemExit("--build-id 只用于全量重建")

    store = SQLiteChunkStore(args.db)
    if store.count() == 0:
        print("SQLite 中没有 chunk，请先运行 scripts/ingest.py", file=sys.stderr)
        return 1

    embedder = EmbeddingService(model_name=EMBEDDING_MODEL, batch_size=8, max_length=1024)
    vector_store = VectorStore(persist_dir=str(args.chroma), collection_name=args.collection)
    manifest = Path(args.chroma) / STATE_FILENAME
    started = time.perf_counter()

    try:
        if incremental:
            result = incremental_rebuild(
                store, embedder, vector_store,
                manifest_path=manifest,
                batch_size=args.batch_size,
                doc_ids=args.doc_id,
                changed_only=args.changed_only,
            )
            label = "增量"
        else:
            build_id = args.build_id or datetime.now().strftime("%Y%m%d_%H%M%S")
            with tqdm(total=args.limit or store.count(), desc="Embedding & Indexing", unit="chunk") as bar:
                result = full_rebuild(
                    store, embedder, vector_store,
                    manifest_path=manifest, build_id=build_id,
                    batch_size=args.batch_size, limit=args.limit, progress=bar.update,
                )
            label = "全量"
    except RuntimeError as error:
        print(f"\n[error] {error}", file=sys.stderr)
        return 1

    print(f"\n========== 索引{label}完成 ==========")
    print(f"耗时：{time.perf_counter() - started:.1f}s")
    print(f"Chroma 记录：{result['chunk_count']}")
    if "rebuilt" in result:
        print(f"重建文档：{len(result['rebuilt'])}，删除文档：{len(result['deleted'])}")
    print(f"collection metadata：{vector_store.metadata()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
