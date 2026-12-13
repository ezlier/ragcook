"""拒答判据的行为。

核心断言只有两条：
1. `name_guard` 能拒掉「库里没有的菜名」，且不碰其他类型的问题；
2. `dual` / `evidence` 的证据段是「加分项」而不是「唯一通道」，
   语义类问题没有字面重叠，所以证据判据必须有高分区兜底，否则会误杀正确回答。
"""

from types import SimpleNamespace

from cookrag.evaluation.policy import (
    AbstainPolicy,
    Knowledge,
    decide,
    ingredient_hits,
    looks_like_name_query,
    name_coverage,
)

NAMES = frozenset({"宫保鸡丁", "红烧肉", "啤酒鸭", "西红柿炒鸡蛋"})
KNOWLEDGE = Knowledge(
    names=NAMES,
    ingredients={
        "r_pijiuya": ["鸭肉", "啤酒", "姜"],
        "r_gongbao": ["鸡胸肉", "花生米", "黄瓜"],
        "r_tomato": ["鸡蛋", "西红柿"],
    },
)
BASE = AbstainPolicy(kind="single", recall_similarity=0.50, accept_similarity=0.60)


def recipe(recipe_id: str, name: str, score: float):
    return SimpleNamespace(recipe_id=recipe_id, recipe_name=name, score=score)


def query(normalized: str):
    return {"id": "q", "type": "name", "normalized": normalized, "relevant": []}


def test_name_like_detection():
    for text in ("宫保鸡丁", "北京烤鸭", "卤菜", "空气炸锅羊排"):
        assert looks_like_name_query(text)

    for text in (
        "想喝奶香浓郁的汤",
        "清蒸鲈鱼要蒸几分钟",
        "糖醋排骨的糖醋汁怎么调",
        "有哪些酸甜口味的家常菜",
        "适合两个人的简单汤",
        "一份糖醋排骨需要多少排骨",
    ):
        assert not looks_like_name_query(text)


def test_name_coverage_separates_similar_dish_names():
    assert name_coverage("宫保鸡丁", "宫保鸡丁") == 1.0
    assert name_coverage("北京烤鸭", "啤酒鸭") == 0.25
    assert name_coverage("兰州拉面", "酱拌荞麦面") == 0.25


def test_ingredient_hits_requires_full_ingredient_name():
    assert ingredient_hits("我有鸡蛋和西红柿可以做什么", ["鸡蛋", "西红柿", "盐"]) == 2
    # 「鸭」不是一个完整食材名，不能算命中「鸭肉」
    assert ingredient_hits("北京烤鸭", ["鸭肉", "啤酒"]) == 0


def test_single_answers_whenever_recipes_exist():
    decision = decide(query("宫保鸡丁"), [recipe("r_gongbao", "宫保鸡丁", 0.9)], BASE, KNOWLEDGE)

    assert decision.answered
    assert decision.reason == "ok"


def test_name_guard_rejects_missing_dish_name():
    decision = decide(
        query("北京烤鸭"),
        [recipe("r_pijiuya", "啤酒鸭", 0.661)],
        BASE.tuned(kind="name_guard"),
        KNOWLEDGE,
    )

    assert not decision.answered
    assert decision.reason == "name_not_in_corpus"


def test_name_guard_keeps_existing_dish():
    decision = decide(
        query("宫保鸡丁"),
        [recipe("r_gongbao", "宫保鸡丁", 0.71)],
        BASE.tuned(kind="name_guard"),
        KNOWLEDGE,
    )

    assert decision.answered


def test_name_guard_does_not_touch_non_name_queries():
    decision = decide(
        query("想喝奶香浓郁的汤"),
        [recipe("r_gongbao", "奶油蘑菇汤", 0.62)],
        BASE.tuned(kind="name_guard"),
        KNOWLEDGE,
    )

    assert decision.answered
    assert decision.reason == "ok"


def test_dual_accepts_high_score_without_evidence():
    decision = decide(
        query("想喝奶香浓郁的汤"),
        [recipe("r_gongbao", "奶油蘑菇汤", 0.66)],
        BASE.tuned(kind="dual"),
        KNOWLEDGE,
    )

    assert decision.answered
    assert decision.reason == "high_confidence"


def test_dual_requires_evidence_in_band():
    weak = decide(
        query("想喝奶香浓郁的汤"),
        [recipe("r_gongbao", "奶油蘑菇汤", 0.57)],
        BASE.tuned(kind="dual"),
        KNOWLEDGE,
    )
    strong = decide(
        query("我有鸡蛋和西红柿可以做什么"),
        [recipe("r_tomato", "西红柿炒鸡蛋", 0.57)],
        BASE.tuned(kind="dual"),
        KNOWLEDGE,
    )

    assert not weak.answered
    assert weak.reason == "weak_evidence"
    assert strong.answered
    assert strong.reason == "evidence"


def test_evidence_policy_rejects_semantic_answer_without_literal_overlap():
    decision = decide(
        query("适合带饭的家常菜"),
        [recipe("r_gongbao", "宫保鸡丁", 0.70)],
        BASE.tuned(kind="evidence"),
        KNOWLEDGE,
    )

    assert not decision.answered


def test_gate_follows_policy_kind():
    assert BASE.gate(0.55) == 0.55
    assert BASE.tuned(kind="name_guard").gate(0.55) == 0.55
    assert BASE.tuned(kind="dual").gate(0.55) == 0.50
    assert BASE.tuned(kind="hybrid").gate(0.55) == 0.50
