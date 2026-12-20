"""索引构建编排：全量重建与按文档增量重建。

`scripts/index.py` 只解析参数；逻辑放这里，便于用假 embedder 做单测
（不加载 BGE-M3、不联网）。事实源是 SQLite，Chroma 可随时重建。
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from cookrag.ingestion.chunker import CHUNKER_VERSION
from cookrag.storage.index_state import IndexState
from cookrag.storage.vector_store import EMBEDDING_MODEL, SCHEMA_VERSION


def current_signature() -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "embedding_model": EMBEDDING_MODEL,
        "chunker_version": CHUNKER_VERSION,
    }


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _bootstrap_state(store, vector_store) -> IndexState:
    """现有 collection 无清单时，精确比对 chunk_id 集合后接管。"""
    sqlite_ids = store.doc_chunk_ids()
    chroma_ids = vector_store.chunk_ids_by_doc()
    if sqlite_ids != chroma_ids:
        raise RuntimeError(
            "现有索引与 SQLite 不一致，无法接管增量清单；请先运行全量 scripts/index.py"
        )
    counts = store.doc_chunk_counts()
    return IndexState(
        signature=current_signature(),
        documents={
            doc_id: {"content_hash": content_hash, "chunk_count": counts.get(doc_id, 0)}
            for doc_id, content_hash in store.list_document_hashes().items()
        },
        build_id=vector_store.metadata().get("build_id", ""),
        updated_at=_now(),
    )


def full_rebuild(
    store,
    embedder,
    vector_store,
    *,
    manifest_path: Path,
    build_id: str,
    batch_size: int = 32,
    limit: int | None = None,
    progress=None,
) -> dict:
    total = store.count()
    if total == 0:
        raise RuntimeError("SQLite 中没有 chunk，请先运行 scripts/ingest.py")

    target = min(limit, total) if limit is not None else total
    vector_store.reset_collection(build_id=build_id, chunk_count=target)

    written = 0
    for batch in store.iter_batches(batch_size=batch_size):
        if written >= target:
            break
        if written + len(batch) > target:
            batch = batch[: target - written]

        vector_store.upsert(
            ids=[item["id"] for item in batch],
            texts=[item["text"] for item in batch],
            embeddings=embedder.embed_documents([item["embed_text"] for item in batch]),
            metadatas=[dict(item["metadata"], build_id=build_id) for item in batch],
        )
        written += len(batch)
        if progress:
            progress(len(batch))

    records = vector_store.count()
    if records != written:
        raise RuntimeError(f"写入数量不一致：written={written} chroma={records}")

    if limit is not None:
        # 冒烟全量只写了一部分：删除清单，避免被增量误当成完整索引
        manifest_path.unlink(missing_ok=True)
        return {"written": written, "chunk_count": records, "manifest_written": False}

    counts = store.doc_chunk_counts()
    state = IndexState(
        signature=current_signature(),
        documents={
            doc_id: {"content_hash": content_hash, "chunk_count": counts.get(doc_id, 0)}
            for doc_id, content_hash in store.list_document_hashes().items()
        },
        build_id=build_id,
        updated_at=_now(),
    )
    state.save(manifest_path)
    return {"written": written, "chunk_count": records, "manifest_written": True}


def incremental_rebuild(
    store,
    embedder,
    vector_store,
    *,
    manifest_path: Path,
    batch_size: int = 32,
    doc_ids: list[str] | None = None,
    changed_only: bool = False,
) -> dict:
    signature = current_signature()
    meta = vector_store.metadata()
    if (
        meta.get("schema_version") != signature["schema_version"]
        or meta.get("embedding_model") != signature["embedding_model"]
    ):
        raise RuntimeError("collection 的 schema/embedding 签名与代码不一致，请全量重建")

    state = IndexState.load(manifest_path)
    if state is None:
        state = _bootstrap_state(store, vector_store)
        state.save(manifest_path)
        print(f"[bootstrap] 从现有索引接管清单：{len(state.documents)} 个文档")
    elif not state.signature_matches(signature):
        raise RuntimeError("索引清单签名（chunker/schema/embedding）已变化，请全量重建")

    current_hashes = store.list_document_hashes()

    target: list[str] = []
    if changed_only:
        target.extend(state.docs_to_rebuild(current_hashes))
    if doc_ids:
        unknown = sorted(set(doc_ids) - set(current_hashes))
        if unknown:
            raise RuntimeError(f"未知 doc_id：{unknown}")
        target.extend(doc_id for doc_id in doc_ids if doc_id not in target)
    target = list(dict.fromkeys(target))

    removed = state.docs_removed(current_hashes)
    if not target and not removed:
        print("[incremental] 没有需要重建的文档（no-op）")
        return {"rebuilt": [], "deleted": [], "chunk_count": vector_store.count()}

    for doc_id in removed:
        vector_store.delete_by_doc_id(doc_id)
        state.documents.pop(doc_id, None)
        state.save(manifest_path)

    for doc_id in target:
        # 先摘除清单再删向量：中途失败时下次 --changed-only 会自动重试
        state.documents.pop(doc_id, None)
        state.save(manifest_path)
        vector_store.delete_by_doc_id(doc_id)

        records = [
            item
            for batch in store.iter_batches(batch_size=batch_size, doc_id=doc_id)
            for item in batch
        ]
        if records:
            vector_store.upsert(
                ids=[item["id"] for item in records],
                texts=[item["text"] for item in records],
                embeddings=embedder.embed_documents([item["embed_text"] for item in records]),
                metadatas=[dict(item["metadata"], build_id=state.build_id) for item in records],
            )
        state.documents[doc_id] = {
            "content_hash": current_hashes[doc_id],
            "chunk_count": len(records),
        }
        state.save(manifest_path)
        print(f"[incremental] {doc_id}: {len(records)} chunks")

    total = vector_store.count()
    expected = store.count()
    if total != expected:
        raise RuntimeError(f"增量后数量不一致：chroma={total} sqlite={expected}")

    now = _now()
    state.updated_at = now
    state.save(manifest_path)
    vector_store.update_metadata(chunk_count=total, updated_at=now, incremental=True)
    return {"rebuilt": target, "deleted": removed, "chunk_count": total}
