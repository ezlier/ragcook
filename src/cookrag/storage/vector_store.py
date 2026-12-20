from collections import defaultdict
from pathlib import Path

import chromadb

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CHROMA_DIR = PROJECT_ROOT / "data" / "chroma"
EMBEDDING_MODEL = "BAAI/bge-m3"
SCHEMA_VERSION = "2"


class VectorStore:
    """ChromaDB 向量存储服务。"""

    def __init__(
            self,
            persist_dir: str | Path = DEFAULT_CHROMA_DIR,
            collection_name: str = "howtocook_recipes",

    ):
        self.client = chromadb.PersistentClient(path=str(persist_dir))

        self.collection_name = collection_name

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={
                "hnsw:space": "cosine",
                "embedding_model": EMBEDDING_MODEL,
                "schema_version": SCHEMA_VERSION,
            },
        )

        space = self._space()
        if space != "cosine":
            raise ValueError(f"collection space={space}, expected cosine")

    def _space(self) -> str | None:
        """距离函数以 configuration 为准；modify 之后 metadata 不再保留 hnsw:space。"""
        config = getattr(self.collection, "configuration", None) or {}
        hnsw = config.get("hnsw") if isinstance(config, dict) else None
        if isinstance(hnsw, dict) and hnsw.get("space"):
            return str(hnsw["space"])
        return (self.collection.metadata or {}).get("hnsw:space")

    def upsert(
            self,
            ids: list[str],
            texts: list[str],
            embeddings: list[list[float]],
            metadatas: list[dict],
    ):
        """新增或更新向量记录。"""

        if not ids:
            return

        self.collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )

    def search(
            self,
            query_embedding: list[float],
            n_results: int = 5,
            top_k: int | None = None,
            where=None
    ) -> list[dict]:

        if top_k is not None:
            n_results = top_k

        total = self.collection.count()
        if total == 0:
            return []

        n_results = min(n_results, total)

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where,
            include=["documents", "metadatas", "distances", ],
        )

        records = []

        for i, cid in enumerate(results["ids"][0]):
            distance = results["distances"][0][i]
            records.append({
                "id": cid,
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": distance,
                "similarity": 1.0 - distance,
            })

        return records

    def count(self) -> int:
        return self.collection.count()

    def list_recipe_metadata(self):
        data = self.collection.get(include=["metadatas"])
        seen = {}
        for m in data.get("metadatas") or []:
            if not isinstance(m, dict):
                continue
            rid = m.get("recipe_id")
            if isinstance(rid, str) and rid:
                seen[rid] = m
        return list(seen.values())

    def reset_collection(
            self,
            build_id: str | None = None,
            chunk_count: int | None = None,
            schema_version: str = "2",
    ):
        """删除旧 Collection 并重新创建。

        `build_id` 与 `chunk_count` 写入 collection metadata，
        用于判断一批向量是否来自旧的切分策略。
        """

        existing_names = {
            item.name if hasattr(item, "name") else str(item)
            for item in self.client.list_collections()
        }

        if self.collection_name in existing_names:
            self.client.delete_collection(name=self.collection_name)

        metadata = {
            "hnsw:space": "cosine",
            "embedding_model": EMBEDDING_MODEL,
            "schema_version": schema_version,
        }
        if build_id:
            metadata["build_id"] = build_id
        if chunk_count is not None:
            metadata["chunk_count"] = chunk_count

        self.collection = self.client.create_collection(
            name=self.collection_name,
            metadata=metadata,
        )

    def delete_by_doc_id(self, doc_id: str) -> int:
        """按文档粒度删除向量。增量重建依赖这个方法。"""

        existing = self.collection.get(where={"doc_id": doc_id}, include=[])
        ids = list(existing.get("ids") or [])
        if not ids:
            return 0
        self.collection.delete(ids=ids)
        return len(ids)

    def chunk_ids_by_doc(self) -> dict[str, set[str]]:
        data = self.collection.get(include=["metadatas"])
        grouped: dict[str, set[str]] = defaultdict(set)
        for chunk_id, metadatas in zip(
            data.get("ids") or [], data.get("metadatas") or [], strict=True
        ):
            doc_id = (metadatas or {}).get("doc_id")
            if doc_id:
                grouped[doc_id].add(chunk_id)
        return dict(grouped)

    def update_metadata(self, **updates) -> dict:
        """增量更新 collection metadata；modify 不允许出现 hnsw:* 键。"""
        metadata = {
            key: value
            for key, value in (self.collection.metadata or {}).items()
            if not key.startswith("hnsw:")
        }
        metadata.update(updates)
        self.collection.modify(
            metadata=metadata
        )
        return dict(self.collection.metadata or {})

    def metadata(self) -> dict:
        return dict(self.collection.metadata or {})
