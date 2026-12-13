"""线上检索与拒答判据的接线。

关键断言：默认 `single` 的行为与历史一致（门槛 0.55、有候选即作答），
而 `name_guard` 只在「纯菜名且库中不存在」时才清空结果。
"""

from cookrag.evaluation.policy import Knowledge
from cookrag.retrieval.service import RetrievalService
from cookrag.schemas.retrieval import ChunkHit, RetrievalConfig


class StubRetriever:
    def __init__(self, chunks):
        self.chunks = chunks

    def retrieve(self, query, n_results):
        return self.chunks[:n_results]


class StubStore:
    def __init__(self, metadatas):
        self.metadatas = metadatas

    def list_recipe_metadata(self):
        return self.metadatas


def chunk(recipe_id: str, name: str, similarity: float) -> ChunkHit:
    return ChunkHit(
        chunk_id=f"{recipe_id}:{similarity}",
        recipe_id=recipe_id,
        recipe_name=name,
        category="meat",
        section="steps",
        section_title="步骤",
        source_path=f"{recipe_id}.md",
        text="…",
        distance=1.0 - similarity,
        similarity=similarity,
    )


METADATA = [
    {"recipe_id": "r_gongbao", "recipe_name": "宫保鸡丁", "source_path": "a.md"},
    {"recipe_id": "r_pijiu", "recipe_name": "啤酒鸭", "source_path": "b.md"},
]
KNOWLEDGE = Knowledge(
    names=frozenset({"宫保鸡丁", "啤酒鸭"}),
    ingredients={"r_tomato": ["鸡蛋", "西红柿"]},
)


def service(chunks, config, knowledge=KNOWLEDGE):
    return RetrievalService(StubRetriever(chunks), StubStore(METADATA), config, knowledge)


def test_default_single_keeps_previous_behaviour():
    result = service(
        [chunk("r_gongbao", "宫保鸡丁", 0.72)],
        RetrievalConfig(),
    ).search("宫保鸡丁怎么做？")

    assert [hit.recipe_id for hit in result.recipes] == ["r_gongbao"]
    assert result.debug.notes == []
    assert result.debug.policy == "single"
    assert result.debug.threshold == 0.55


def test_name_guard_abstains_on_unknown_dish():
    result = service(
        [chunk("r_pijiu", "啤酒鸭", 0.661)],
        RetrievalConfig(abstain_policy="name_guard"),
    ).search("北京烤鸭怎么做？")

    assert result.recipes == []
    assert result.debug.notes == ["abstained:name_not_in_corpus"]
    assert result.debug.abstain_reason == "name_not_in_corpus"
    assert result.debug.kept == 0
    assert result.debug.candidates == 1


def test_name_guard_keeps_dish_in_corpus():
    result = service(
        [chunk("r_gongbao", "宫保鸡丁", 0.72)],
        RetrievalConfig(abstain_policy="name_guard"),
    ).search("宫保鸡丁怎么做？")

    assert [hit.recipe_id for hit in result.recipes] == ["r_gongbao"]
    assert result.debug.abstain_reason is None


def test_name_guard_does_not_touch_non_name_queries():
    result = service(
        [chunk("r_pijiu", "啤酒鸭", 0.66)],
        RetrievalConfig(abstain_policy="name_guard"),
    ).search("有什么下饭的菜？")

    assert [hit.recipe_id for hit in result.recipes] == ["r_pijiu"]


def test_single_drops_below_threshold():
    result = service(
        [chunk("r_tomato", "西红柿炒鸡蛋", 0.52)],
        RetrievalConfig(),
    ).search("我有鸡蛋和西红柿，可以做什么？")

    assert result.recipes == []
    assert result.debug.notes == ["below_threshold"]


def test_dual_lowers_gate_and_accepts_with_evidence():
    result = service(
        [chunk("r_tomato", "西红柿炒鸡蛋", 0.52)],
        RetrievalConfig(abstain_policy="dual"),
    ).search("我有鸡蛋和西红柿，可以做什么？")

    assert [hit.recipe_id for hit in result.recipes] == ["r_tomato"]
    assert result.debug.threshold == 0.50
    assert result.debug.abstain_reason is None
