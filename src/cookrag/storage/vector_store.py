import chromadb
from pathlib import Path


class VectorStore:
    """ChromaDB 向量存储服务。"""

    def __init__(
            self,
            persist_dir: str = "../data/chroma",
            collection_name: str = "howtocook_recipes",
    ):
        self.client = chromadb.PersistentClient(path=persist_dir)

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={
                "hnsw:space": "cosine",
                "embedding_model": "BAAI/bge-m3",
                "schema_version": "1",
            },
        )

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
            top_k: int = 5,
    ) -> list[dict]:
        """执行向量检索。"""

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=[
                "documents",
                "metadatas",
                "distances",
            ],
        )

        records = []

        for i in range(len(results["ids"][0])):
            records.append({
                "id": results["ids"][0][i],
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i],
            })

        return records

    def count(self) -> int:
        return self.collection.count()
