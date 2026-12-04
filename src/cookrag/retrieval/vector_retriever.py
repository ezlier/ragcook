from typing import Protocol

from cookrag.schemas.retrieval import ChunkHit


class Embedder(Protocol):
    def embed_query(self, text: str) -> list[float]: ...

class VectorRetriever:
    def __init__(self, embedder: Embedder, store):
        self.embedder, self.store = embedder, store

    def retrieve(self, query: str, n_results: int) -> list[ChunkHit]:
        rows = self.store.search(self.embedder.embed_query(query), n_results=n_results)
        return [ChunkHit(
            chunk_id=r["id"], recipe_id=r["metadata"]["recipe_id"],
            recipe_name=r["metadata"]["recipe_name"],
            category=r["metadata"].get("category", ""),
            section=r["metadata"].get("section", ""),
            section_title=r["metadata"].get("section_title", ""),
            source_path=r["metadata"].get("source_path", ""),
            text=r["text"], distance=r["distance"], similarity=r["similarity"],
        ) for r in rows]
