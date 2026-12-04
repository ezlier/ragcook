from typing import List

from pydantic import BaseModel, Field


class RetrievalConfig(BaseModel):
    top_k: int = 5
    candidate_k: int = 40
    min_similarity: float = 0.55
    name_boost: float = 0.1
    max_chunks_per_recipe: int = 2

class ChunkHit(BaseModel):
    chunk_id: str
    recipe_id: str
    recipe_name: str
    category: str
    section: str
    section_title: str
    source_path: str
    text: str
    distance: float
    similarity: float


class RecipeHit(BaseModel):
    recipe_id: str
    recipe_name: str
    category: str
    source_path: str
    score: float
    name_matched: bool = False
    matched_chunks: List[ChunkHit] = Field(default_factory=list)

class RetrievalDebug(BaseModel):
    normalized_query: str
    matched_name: str | None = None
    boosted: bool = False
    candidates: int = 0
    kept: int = 0
    threshold: float = 0.0
    latency_ms: float = 0.0
    notes: List[str] = Field(default_factory=list)


class RetrievalResult(BaseModel):
    query: str
    debug: RetrievalDebug
    recipes: List[RecipeHit]