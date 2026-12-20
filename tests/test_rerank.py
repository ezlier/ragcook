import pytest

from cookrag.evaluation.offline_rank import evaluate
from cookrag.evaluation.rerank import RecipeUnit, build_pairs, candidate_units, score_map
from cookrag.retrieval.fusion import collapse_by_recipe
from cookrag.schemas.retrieval import ChunkHit, RetrievalConfig


def chunk(recipe_id: str, similarity: float, chunk_id: str | None = None) -> ChunkHit:
    return ChunkHit(
        chunk_id=chunk_id or f"{recipe_id}:1", recipe_id=recipe_id,
        recipe_name=recipe_id, category="meat", section="steps",
        section_title="步骤", source_path=f"{recipe_id}.md",
        text=f"{recipe_id} 正文", distance=1 - similarity, similarity=similarity,
    )


def test_candidate_units_picks_best_chunk_per_recipe():
    units = candidate_units([
        {"chunk_id": "a2", "recipe_id": "A", "similarity": 0.80, "text": "低"},
        {"chunk_id": "a1", "recipe_id": "A", "similarity": 0.90, "text": "高"},
        {"chunk_id": "b1", "recipe_id": "B", "similarity": 0.70, "text": "乙"},
    ])
    assert units == [RecipeUnit("A", "高"), RecipeUnit("B", "乙")]


def test_build_pairs_and_score_map():
    units = [RecipeUnit("A", "甲"), RecipeUnit("B", "乙")]
    assert build_pairs("鸡", units) == [["鸡", "甲"], ["鸡", "乙"]]
    assert score_map(units, [0.2, 0.8]) == {"A": 0.2, "B": 0.8}
    with pytest.raises(ValueError):
        score_map(units, [0.2])


def test_rerank_reorders_but_threshold_uses_similarity():
    cfg = RetrievalConfig(min_similarity=0.55, top_k=5)
    chunks = [chunk("A", 0.90), chunk("B", 0.70), chunk("C", 0.40)]
    scores = {"A": 0.1, "B": 0.9, "C": 0.99}

    assert [r.recipe_id for r in collapse_by_recipe(chunks, cfg)] == ["A", "B"]
    ranked = collapse_by_recipe(chunks, cfg, rerank_scores=scores)
    assert [r.recipe_id for r in ranked] == ["B", "A"]   # C 过不了阈值


def test_rerank_missing_score_and_non_max_agg_raise():
    cfg = RetrievalConfig(min_similarity=0.55, top_k=5)
    with pytest.raises(KeyError):
        collapse_by_recipe([chunk("A", 0.90)], cfg, rerank_scores={})
    with pytest.raises(ValueError):
        collapse_by_recipe(
            [chunk("A", 0.90)], cfg.model_copy(update={"agg": "max_support"}),
            rerank_scores={"A": 0.5},
        )


def test_evaluate_uses_query_rerank_scores():
    cfg = RetrievalConfig(min_similarity=0.55, top_k=5)
    q = {
        "id": "q1", "type": "name", "relevant": ["B"], "name_ids": [],
        "chunks": [
            {"chunk_id": "a", "recipe_id": "A", "similarity": 0.9,
             "recipe_name": "A", "category": "meat", "section": "steps",
             "section_title": "步骤", "source_path": "A.md"},
            {"chunk_id": "b", "recipe_id": "B", "similarity": 0.7,
             "recipe_name": "B", "category": "meat", "section": "steps",
             "section_title": "步骤", "source_path": "B.md"},
        ],
    }
    assert evaluate([q], cfg)[0]["retrieved"] == ["A", "B"]
    q["rerank_scores"] = {"A": 0.1, "B": 0.9}
    assert evaluate([q], cfg)[0]["retrieved"] == ["B", "A"]
