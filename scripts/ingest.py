"""导入 Markdown 到 SQLite 事实层。

用法：
    python scripts/ingest.py                 # 全量增量导入
    python scripts/ingest.py --force         # 忽略内容哈希，强制重写
    python scripts/ingest.py --limit 5       # 只导入前 5 个文件，便于调试
    python scripts/ingest.py --stats         # 只打印当前统计
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from cookrag.ingestion.pipeline import DEFAULT_DATA_DIR, ingest_all  # noqa: E402
from cookrag.storage.sqlite_store import DEFAULT_DB_PATH, SQLiteChunkStore  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CookRAG 导入（SQLite 事实层）")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--force", action="store_true", help="忽略 content_hash，强制重写")
    parser.add_argument("--limit", type=int, default=None, help="只处理前 N 个文件")
    parser.add_argument("--stats", action="store_true", help="只打印统计，不执行导入")
    parser.add_argument("--quiet", action="store_true", help="不显示进度条")
    return parser.parse_args()


def print_stats(store: SQLiteChunkStore) -> None:
    stats = store.stats()

    print("\n========== 事实层统计 ==========")
    print(f"documents：{stats['documents']}（菜谱 {stats['recipes']}，技巧 {stats['tips']}）")
    print(f"failed：{stats['failed']}，warning：{stats['warned']}，告警条目：{stats['warnings']}")
    print(f"chunks：{stats['chunks']}，总字符：{stats['chars']}")

    if stats["sections"]:
        detail = "，".join(f"{name} {count}" for name, count in stats["sections"].items())
        print(f"章节分布：{detail}")


def main() -> int:
    args = parse_args()
    store = SQLiteChunkStore(args.db)

    print(f"数据库：{args.db}")
    print(f"数据目录：{args.data_dir}")

    if args.stats:
        print_stats(store)
        return 0

    report = ingest_all(
        store,
        args.data_dir,
        force=args.force,
        limit=args.limit,
        progress=not args.quiet,
    )

    print("\n========== 导入结果 ==========")
    for line in report.summary_lines():
        print(line)

    if report.failures:
        print("\n失败文件：")
        for source_path, reason in report.failures:
            print(f"  - {source_path}: {reason}")

    print_stats(store)
    return 1 if report.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
