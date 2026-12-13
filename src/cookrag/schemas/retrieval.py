
from pydantic import BaseModel, Field


class RetrievalConfig(BaseModel):
    top_k: int = 5
    candidate_k: int = 40
    min_similarity: float = 0.55
    name_boost: float = 0.1
    max_chunks_per_recipe: int = 2
    agg: str = "max"
    w_mean: float = 0.0
    w_sec: float = 0.0

    # 拒答判据（实现见 cookrag.evaluation.policy）：
    # 默认 single 表示「有菜谱穿过阈值就作答」，与历史行为逐位一致。
    abstain_policy: str = "single"
    abstain_recall_similarity: float = 0.50
    abstain_accept_similarity: float = 0.60
    abstain_name_coverage: float = 0.60
    abstain_min_ingredient_hits: int = 1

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
    matched_chunks: list[ChunkHit] = Field(default_factory=list)

class RetrievalDebug(BaseModel):
    normalized_query: str
    matched_name: str | None = None
    boosted: bool = False
    candidates: int = 0
    kept: int = 0
    threshold: float = 0.0
    latency_ms: float = 0.0
    notes: list[str] = Field(default_factory=list)
    # 判据相关：策略名与拒答原因（未拒答时为 None）
    policy: str = "single"
    abstain_reason: str | None = None


class RetrievalResult(BaseModel):
    query: str
    debug: RetrievalDebug
    recipes: list[RecipeHit]