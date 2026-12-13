"""评测集读写与查询预处理。

`run_eval.py` 与 `dump_candidates.py` 共用这一层：两者必须对
「哪些 query 可用、`source_path` 映射到哪个 `recipe_id`、哪些菜名触发 boost」
得出完全一致的结论，否则两份脚本的指标无法互相解释。
"""

from __future__ import annotations

import json
from pathlib import Path

from cookrag.retrieval.query import RecipeNameIndex, normalize_query
from cookrag.storage.sqlite_store import DEFAULT_DB_PATH, SQLiteChunkStore


def load_dataset(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError("dataset.json 必须是 JSON 数组")

    return data


def load_recipe_metadata(store) -> tuple[list[dict], str]:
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
) -> tuple[list[dict], list[tuple[str, str]]]:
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
