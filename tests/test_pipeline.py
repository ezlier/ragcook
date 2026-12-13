"""导入流水线的幂等性与清理行为。"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from cookrag.ingestion.pipeline import ingest_all
from cookrag.storage.sqlite_store import SQLiteChunkStore

ROOT = Path(__file__).resolve().parents[1]
DISHES = ROOT / "data" / "dishes"

GONGBAO = DISHES / "meat_dish" / "宫保鸡丁" / "宫保鸡丁.md"
SOUP = DISHES / "soup" / "奶油蘑菇汤.md"


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    root = tmp_path / "data" / "dishes"
    (root / "meat_dish").mkdir(parents=True)
    (root / "soup").mkdir(parents=True)
    shutil.copy(GONGBAO, root / "meat_dish" / "宫保鸡丁.md")
    shutil.copy(SOUP, root / "soup" / "奶油蘑菇汤.md")
    return tmp_path / "data"


@pytest.fixture
def store(tmp_path: Path):
    instance = SQLiteChunkStore(tmp_path / "cookrag.db")
    try:
        yield instance
    finally:
        instance.close()


def test_ingest_twice_keeps_counts(data_dir: Path, store: SQLiteChunkStore):
    first = ingest_all(store, data_dir, progress=False)

    assert first.added == 2
    assert first.failed == 0
    assert first.chunks == 17
    assert store.count() == 17

    second = ingest_all(store, data_dir, progress=False)

    assert second.skipped == 2
    assert second.added == 0
    assert second.updated == 0
    assert store.count() == 17


def test_changed_file_replaces_chunks(data_dir: Path, store: SQLiteChunkStore):
    ingest_all(store, data_dir, progress=False)
    before = store.count()

    path = data_dir / "dishes" / "meat_dish" / "宫保鸡丁.md"
    path.write_text(
        path.read_text(encoding="utf-8") + "\n- 额外提示：收汁前尝一次咸淡。\n",
        encoding="utf-8",
    )

    report = ingest_all(store, data_dir, progress=False)

    assert report.updated == 1
    assert report.added == 0
    assert store.count() == before  # 替换而非追加，无幽灵记录
    assert len(store.list_documents()) == 2


def test_force_rebuild_is_stable(data_dir: Path, store: SQLiteChunkStore):
    ingest_all(store, data_dir, progress=False)
    before = store.count()

    report = ingest_all(store, data_dir, progress=False, force=True)

    assert report.updated == 2
    assert report.skipped == 0
    assert store.count() == before


def test_removed_file_is_cleaned(data_dir: Path, store: SQLiteChunkStore):
    ingest_all(store, data_dir, progress=False)

    (data_dir / "dishes" / "soup" / "奶油蘑菇汤.md").unlink()

    report = ingest_all(store, data_dir, progress=False)

    assert report.removed == 1
    assert store.stats()["documents"] == 1
    # 外键级联：文档删除后其 chunk 不应残留
    assert store.count() == 12


def test_template_directory_is_skipped(data_dir: Path, store: SQLiteChunkStore):
    template_dir = data_dir / "dishes" / "template" / "示例菜"
    template_dir.mkdir(parents=True)
    shutil.copy(
        DISHES / "template" / "示例菜" / "示例菜.md",
        template_dir / "示例菜.md",
    )

    report = ingest_all(store, data_dir, progress=False)

    assert report.scanned == 2
    assert report.templates == 1
    assert {doc["source_path"] for doc in store.list_documents()} == {
        "meat_dish/宫保鸡丁.md",
        "soup/奶油蘑菇汤.md",
    }
