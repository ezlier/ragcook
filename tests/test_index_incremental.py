"""增量索引：只重建变化的文档，其他文档的 chunk_id 保持不变。"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from cookrag.ingestion.pipeline import ingest_all
from cookrag.storage.index_builder import (
    current_signature,
    full_rebuild,
    incremental_rebuild,
)
from cookrag.storage.index_state import STATE_FILENAME, IndexState
from cookrag.storage.sqlite_store import SQLiteChunkStore
from cookrag.storage.vector_store import VectorStore

ROOT = Path(__file__).resolve().parents[1]
DISHES = ROOT / "data" / "dishes"
GONGBAO = DISHES / "meat_dish" / "宫保鸡丁" / "宫保鸡丁.md"
SOUP = DISHES / "soup" / "奶油蘑菇汤.md"


class FakeEmbedder:
    """固定 4 维假向量，避免测试加载 BGE-M3。"""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[float(len(text) % 7), 1.0, 2.0, 3.0] for text in texts]


@pytest.fixture
def env(tmp_path: Path):
    data_dir = tmp_path / "data"
    dishes = data_dir / "dishes"
    (dishes / "meat_dish").mkdir(parents=True)
    (dishes / "soup").mkdir(parents=True)
    shutil.copy(GONGBAO, dishes / "meat_dish" / "宫保鸡丁.md")
    shutil.copy(SOUP, dishes / "soup" / "奶油蘑菇汤.md")

    store = SQLiteChunkStore(tmp_path / "cookrag.db")
    ingest_all(store, data_dir, progress=False)
    vectors = VectorStore(persist_dir=tmp_path / "chroma", collection_name="test_recipes")
    manifest = tmp_path / "chroma" / STATE_FILENAME
    embedder = FakeEmbedder()

    result = full_rebuild(
        store,
        embedder,
        vectors,
        manifest_path=manifest,
        build_id="test_build",
        batch_size=4,
    )
    assert result["chunk_count"] == store.count()
    assert result["manifest_written"] is True

    try:
        yield store, embedder, vectors, manifest, data_dir
    finally:
        store.close()


def _doc_id(store: SQLiteChunkStore, filename: str) -> str:
    return next(
        doc["doc_id"]
        for doc in store.list_documents()
        if doc["source_path"].endswith(filename)
    )


def test_full_rebuild_writes_manifest(env):
    store, _embedder, _vectors, manifest, _data_dir = env

    state = IndexState.load(manifest)

    assert state is not None
    assert state.signature == current_signature()
    assert state.build_id == "test_build"
    assert set(state.documents) == set(store.list_document_hashes())


def test_incremental_noop(env):
    store, embedder, vectors, manifest, _data_dir = env
    before = manifest.read_text(encoding="utf-8")

    result = incremental_rebuild(
        store, embedder, vectors, manifest_path=manifest, changed_only=True
    )

    assert result == {"rebuilt": [], "deleted": [], "chunk_count": store.count()}
    assert manifest.read_text(encoding="utf-8") == before


def test_changed_doc_rebuilds_only_that_doc(env):
    store, embedder, vectors, manifest, data_dir = env
    before = vectors.chunk_ids_by_doc()
    changed_id = _doc_id(store, "奶油蘑菇汤.md")
    other_id = _doc_id(store, "宫保鸡丁.md")

    path = data_dir / "dishes" / "soup" / "奶油蘑菇汤.md"
    path.write_text(
        path.read_text(encoding="utf-8") + "\n- 额外提示：冷藏后风味更浓。\n",
        encoding="utf-8",
    )
    ingest_all(store, data_dir, progress=False)

    result = incremental_rebuild(
        store, embedder, vectors, manifest_path=manifest, changed_only=True
    )

    assert result["rebuilt"] == [changed_id]
    assert result["deleted"] == []
    after = vectors.chunk_ids_by_doc()
    assert vectors.count() == store.count()
    # 未改动的文档 chunk_id 原样保留
    assert after[other_id] == before[other_id]
    # 改动的文档：Chroma 里就是 SQLite 当前的 chunk 集合，无旧 chunk 残留
    assert after[changed_id] == store.doc_chunk_ids()[changed_id]

    meta = vectors.metadata()
    assert meta["incremental"] is True
    assert meta["chunk_count"] == store.count()
    assert meta["build_id"] == "test_build"

    # modify 后 metadata 不再含 hnsw:space；新建 VectorStore 仍应通过 space 校验
    reopened = VectorStore(
        persist_dir=manifest.parent, collection_name="test_recipes"
    )
    assert reopened.count() == store.count()


def test_removed_doc_is_deleted_from_chroma(env):
    store, embedder, vectors, manifest, data_dir = env
    gone_id = _doc_id(store, "奶油蘑菇汤.md")
    (data_dir / "dishes" / "soup" / "奶油蘑菇汤.md").unlink()
    ingest_all(store, data_dir, progress=False)

    result = incremental_rebuild(
        store, embedder, vectors, manifest_path=manifest, changed_only=True
    )

    assert result["deleted"] == [gone_id]
    assert result["rebuilt"] == []
    assert gone_id not in vectors.chunk_ids_by_doc()
    assert vectors.count() == store.count()


def test_doc_id_forces_rebuild(env):
    store, embedder, vectors, manifest, _data_dir = env
    target = _doc_id(store, "宫保鸡丁.md")
    other = _doc_id(store, "奶油蘑菇汤.md")
    before = vectors.chunk_ids_by_doc()

    result = incremental_rebuild(
        store, embedder, vectors, manifest_path=manifest, doc_ids=[target]
    )

    assert result["rebuilt"] == [target]
    after = vectors.chunk_ids_by_doc()
    assert after[target] == before[target]
    assert after[other] == before[other]
    assert vectors.count() == store.count()


def test_unknown_doc_id_rejected(env):
    store, embedder, vectors, manifest, _data_dir = env

    with pytest.raises(RuntimeError, match="未知 doc_id"):
        incremental_rebuild(
            store, embedder, vectors, manifest_path=manifest, doc_ids=["not-a-doc"]
        )


def test_signature_mismatch_refuses_incremental(env):
    store, embedder, vectors, manifest, _data_dir = env
    state = IndexState.load(manifest)
    state.signature = {**state.signature, "chunker_version": "0"}
    state.save(manifest)

    with pytest.raises(RuntimeError, match="全量"):
        incremental_rebuild(
            store, embedder, vectors, manifest_path=manifest, changed_only=True
        )


def test_collection_embedding_mismatch_refuses_incremental(env):
    store, embedder, vectors, manifest, _data_dir = env
    vectors.update_metadata(embedding_model="other/model")

    with pytest.raises(RuntimeError, match="全量"):
        incremental_rebuild(
            store, embedder, vectors, manifest_path=manifest, changed_only=True
        )


def test_missing_manifest_bootstraps_from_collection(env):
    store, embedder, vectors, manifest, _data_dir = env
    manifest.unlink()

    result = incremental_rebuild(
        store, embedder, vectors, manifest_path=manifest, changed_only=True
    )

    assert result["rebuilt"] == []
    assert manifest.exists()
    state = IndexState.load(manifest)
    assert state is not None
    assert set(state.documents) == set(store.list_document_hashes())
    assert state.build_id == "test_build"
