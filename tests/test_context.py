import pytest

from cookrag.generation.context import ContextBuilder
from cookrag.schemas.retrieval import RecipeHit


class FakeStore:
    def __init__(self, data):
        self.data = data

    def list_chunks_by_doc(self, doc_id):
        return self.data.get(doc_id, [])


def chunk(text):
    return {"seq": 1, "section": "overview", "heading": "概览",
            "text": text, "optional": 0}


def hit(recipe_id, score):
    return RecipeHit(
        recipe_id=recipe_id, recipe_name=recipe_id, category="meat",
        source_path=f"{recipe_id}.md", score=score,
    )


def test_drops_tail_and_reallocates_budget():
    data = {"r1": [chunk("a" * 1630)]}
    result = ContextBuilder(FakeStore(data), budget=3000).build([
        hit("r1", 0.893), hit("r2", 0.554), hit("r3", 0.551),
    ])
    assert result.recipe_ids == ["r1"]
    assert result.truncated == []                    # 1630 < 3000，不再被截
    assert "r2" not in result.text and "r3" not in result.text
    assert result.notes == [
        "dropped_tail:r2:0.554", "dropped_tail:r3:0.551",
    ]


def test_keeps_similar_scores():
    data = {rid: [chunk(rid * 20)] for rid in ("r1", "r2", "r3")}
    result = ContextBuilder(FakeStore(data), budget=3000).build([
        hit("r1", 0.70), hit("r2", 0.65), hit("r3", 0.63),
    ])
    assert result.recipe_ids == ["r1", "r2", "r3"]
    assert result.notes == []


def test_boundary_score_is_kept():
    data = {"r1": [chunk("a" * 20)], "r2": [chunk("b" * 20)]}
    result = ContextBuilder(FakeStore(data), budget=3000).build([
        hit("r1", 0.70), hit("r2", 0.60),
    ])
    assert result.recipe_ids == ["r1", "r2"]         # 0.60 == cutoff，保留


def test_negative_margin_rejected():
    with pytest.raises(ValueError, match="不能为负数"):
        ContextBuilder(FakeStore({}), score_margin=-0.1)


def test_optional_ingredients_and_step_variants_labeled():
    def raw(seq, section, heading, text, optional=0):
        return {"seq": seq, "section": section, "heading": heading,
                "text": text, "optional": optional}

    data = {"r1": [
        raw(1, "ingredients", "必备原料和工具", "- 鸡腿"),
        raw(2, "ingredients", "必备原料和工具 / 可选原料", "- 莴笋", optional=1),
        raw(3, "steps", "操作 / 简易版本", "1. 切丁"),
        raw(4, "steps", "操作 / 复杂版本", "2. 下锅"),
    ]}
    text = ContextBuilder(FakeStore(data), budget=3000).build([hit("r1", 0.8)]).text

    assert "## 原料（可选）" in text
    assert "## 步骤：简易版本" in text
    assert "## 步骤：复杂版本" in text
