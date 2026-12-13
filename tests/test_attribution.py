"""失败归因的判定逻辑。

这些用例是后续调聚合、调阈值的「判决书」：如果归因本身判错，
所有基于归因表的优先级判断都会跟着错。
"""

from cookrag.evaluation.attribution import classify, render_report, summarize
from cookrag.schemas.retrieval import RetrievalConfig

BASE = RetrievalConfig(min_similarity=0.55, top_k=5)


def record(recipe_id: str, similarity: float, section: str = "steps") -> dict:
    return {
        "chunk_id": f"{recipe_id}:{similarity:.4f}",
        "recipe_id": recipe_id,
        "recipe_name": recipe_id,
        "category": "meat",
        "section": section,
        "section_title": section,
        "source_path": f"{recipe_id}.md",
        "similarity": similarity,
        "rank": 1,
    }


def test_recall_miss_when_recipe_absent_from_pool():
    result = classify([record("other", 0.90)], {"target"}, BASE)

    assert result["category"] == "recall_miss"
    assert result["rank"] is None
    assert result["best_relevant_similarity"] is None


def test_threshold_cut_when_present_but_below_gate():
    result = classify([record("target", 0.40), record("other", 0.90)], {"target"}, BASE)

    assert result["category"] == "threshold_cut"
    assert result["rank"] is None
    assert result["best_relevant_similarity"] == 0.40


def test_top1_is_hit():
    result = classify([record("target", 0.90), record("other", 0.60)], {"target"}, BASE)

    assert result["category"] == "hit"
    assert result["rank"] == 1


def test_rank_6_10_keeps_actual_position():
    records = [record(f"other_{i}", 0.90 - i * 0.01) for i in range(5)]
    records.append(record("target", 0.60))

    result = classify(records, {"target"}, BASE)

    assert result["category"] == "rank_6_10"
    assert result["rank"] == 6


def test_rank_beyond_ten_is_separated():
    records = [record(f"other_{i}", 0.90 - i * 0.01) for i in range(10)]
    records.append(record("target", 0.60))

    result = classify(records, {"target"}, BASE)

    assert result["category"] == "rank_gt_10"
    assert result["rank"] == 11


def test_name_boost_bypasses_gate_without_changing_category():
    result = classify([record("target", 0.50)], {"target"}, BASE, boosted_ids={"target"})

    assert result["category"] == "hit"
    assert result["rank"] == 1


def test_no_answer_ok_when_nothing_passes_gate():
    result = classify([record("a", 0.30), record("b", 0.40)], set(), BASE)

    assert result["category"] == "no_answer_ok"
    assert result["survivors"] == 0


def test_no_answer_leak_when_something_passes_gate():
    result = classify([record("a", 0.70)], set(), BASE)

    assert result["category"] == "no_answer_leak"
    assert result["survivors"] == 1


def test_gate_baseline_unchanged_but_aggregation_moves_rank():
    """agg="max" 必须复现旧排序；加上聚合分后名次要真的变，说明策略已生效。"""

    records = [
        record("two_chunks", 0.60),
        record("two_chunks", 0.60, section="overview"),
        record("single", 0.62),
    ]

    baseline = classify(records, {"two_chunks"}, BASE)
    aggregated = classify(
        records,
        {"two_chunks"},
        BASE.model_copy(update={"agg": "max_support", "w_mean": 0.1}),
    )

    assert baseline["rank"] == 2
    assert aggregated["rank"] == 1
    assert baseline["survivors"] == aggregated["survivors"] == 2
    assert baseline["category"] == aggregated["category"] == "hit"


def test_aggregation_does_not_scale_single_chunk_recipes():
    """回归：不能把单 chunk 菜谱整体乘 (1+w)，否则排序不变、实验结论失真。"""

    records = [record("strong", 0.70), record("weak", 0.60)]
    cfg = BASE.model_copy(update={"agg": "max_support", "w_mean": 0.5})

    assert classify(records, {"weak"}, cfg)["rank"] == 2


def test_render_report_lists_recall_miss_and_rank_failures():
    rows = [
        {"id": "q1", "question": "没有这道菜", "type": "semantic",
         "category": "recall_miss", "rank": None,
         "best_relevant_similarity": None, "pool_size": 40,
         "relevant_size": 1, "survivors": 6},
        {"id": "q2", "question": "排在第七", "type": "multi_condition",
         "category": "rank_6_10", "rank": 7,
         "best_relevant_similarity": 0.61, "pool_size": 40,
         "relevant_size": 1, "survivors": 6},
    ]

    text = render_report(rows, summarize(rows))

    assert "召回失败（1 条" in text
    assert "排序失败（1 条" in text
    assert "名次 7" in text
