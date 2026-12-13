"""拒答判据需要的知识装载。

`name_guard` 需要「库里到底有哪些菜名」，`evidence` 需要原料名。
两者都以 SQLite 事实层为准，不从 Chroma metadata 读 —— 理由与评测一致：
向量库是可重建的索引，菜名与原料是事实。
"""

from __future__ import annotations

from pathlib import Path

from cookrag.evaluation.policy import Knowledge
from cookrag.retrieval.query import normalize_query
from cookrag.storage.sqlite_store import DEFAULT_DB_PATH, SQLiteChunkStore


def load_knowledge(db_path: str | Path | None = None) -> Knowledge:
    path = Path(db_path or DEFAULT_DB_PATH)

    if not path.exists():
        raise FileNotFoundError(
            f"缺少事实层 {path}，无法加载菜名/原料；请先运行 scripts/ingest.py"
        )

    with SQLiteChunkStore(path) as store:
        names = frozenset(normalize_query(name) for name in store.list_recipe_names())
        ingredients = store.list_recipe_ingredients()

    return Knowledge(names=names, ingredients=ingredients)
