"""兼容入口：索引构建已迁移到 `scripts/index.py`。

旧版直接从 Markdown 扫描 + 切分 + 向量化，会产生幽灵记录，也无法区分
「存储文本」与「embedding 文本」。现在改为：

    scripts/ingest.py  →  SQLite 事实层
    scripts/index.py   →  从 SQLite 重建 Chroma

本文件仅转发参数，保证旧命令仍然可用。
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

if __name__ == "__main__":
    print("提示：build_vector_index.py 已由 scripts/index.py 替代（先 ingest，再 index）。\n")
    runpy.run_path(str(ROOT / "scripts" / "index.py"), run_name="__main__")
