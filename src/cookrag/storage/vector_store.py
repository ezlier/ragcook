import chromadb
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]   # .../rag_dish
DEFAULT_CHROMA_DIR = PROJECT_ROOT / "data" / "chroma"


class VectorStore:
    """ChromaDB 向量存储服务。"""

    def __init__(
            self,
            persist_dir: str | Path = DEFAULT_CHROMA_DIR,
            collection_name: str = "howtocook_recipes",

    ):
        self.client = chromadb.PersistentClient(path=str(persist_dir))

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={
                "hnsw:space": "cosine",
                "embedding_model": "BAAI/bge-m3",
                "schema_version": "1",
            },
        )

        space = (self.collection.metadata or {}).get("hnsw:space")
        if space != "cosine":
            raise ValueError(f"collection space={space}, expected cosine")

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


