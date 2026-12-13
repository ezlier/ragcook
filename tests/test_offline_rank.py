"""离线实验台的评估口径。

这里锁住两件事：离线评估与线上检索同口径（`agg="max"` 时一致），
以及 no_answer 用例的判定只取「是否有菜谱穿过阈值」。
"""

from cookrag.evaluation.offline_rank import config_grid, evaluate, summarize
from cookrag.schemas.retrieval import RetrievalConfig


def record(recipe_id: str, similarity: float) -> dict:
    return {
        "chunk_id": f"{recipe_id}:{similarity:.4f}",
        "recipe_id": recipe_id,
        "recipe_name": recipe_id,
        "category": "meat",
        "section": "steps",
        "section_title": "步骤",
        "source_path": f"{recipe_id}.md",
        "similarity": similarity,
        "rank": 1,
    }


def query(query_id: str, relevant: list[str], chunks: list[dict], query_type: str = "name") -> dict:
    return {
        "id": query_id,
        "type": query_type,
        "relevant": relevant,
        "name_ids": [],
        "chunks": chunks,
    }


BASE = RetrievalConfig(min_similarity=0.55, top_k=5)


def test_evaluate_ranks_by_similarity():
    rows = evaluate(
        [query("q1", ["r1"], [record("r1", 0.90), record("r2", 0.70)])],
        BASE,
    )

    assert rows[0]["retrieved"] == ["r1", "r2"]
    assert rows[0]["metrics"]["hit@k"] == 1
    assert rows[0]["metrics"]["mrr"] == 1.0


def test_no_answer_hit_requires_empty_result():
    rows = evaluate(
        [
            query("ok", [], [record("r1", 0.40)], query_type="no_answer"),
            query("leak", [], [record("r1", 0.90)], query_type="no_answer"),
        ],
        BASE,
    )

    assert rows[0]["no_answer_hit"] == 1.0
    assert rows[1]["no_answer_hit"] == 0.0
    assert summarize(rows)["no_answer_acc"] == 0.5


def test_summarize_separates_answerable_and_no_answer():
    rows = evaluate(
        [
            query("q1", ["r1"], [record("r1", 0.90)]),
            query("q2", [], [record("r1", 0.90)], query_type="no_answer"),
        ],
        BASE,
    )

    summary = summarize(rows)

    assert summary["n_answerable"] == 1
    assert summary["n_no_answer"] == 1
    assert summary["hit@k"] == 1.0


def test_config_grid_skips_redundant_max_weights():
    configs = config_grid(
        BASE,
        aggs=["max", "max_support"],
        w_means=[0.0, 0.1],
        w_secs=[0.0],
        thresholds=[0.55],
    )

    labels = sorted((cfg.agg, cfg.w_mean) for cfg in configs)

    assert labels == [("max", 0.0), ("max_support", 0.0), ("max_support", 0.1)]
