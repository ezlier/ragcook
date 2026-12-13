"""拒答判据（abstain policy）。

检索与拒答是两件事，但现状是同一个 `min_similarity` 同时决定两者：
门槛调高会掉 Hit，调低会泄漏。本模块把「召回到候选」与「是否作答」拆开，
每个策略都是 `(query, 候选菜谱, 知识库) -> 答/不答` 的纯函数，便于离线对比。

策略一览：

- `single`：现状。有菜谱穿过阈值就作答。
- `dual`：高分区直接作答；低分区要求文本证据；低于召回阈值直接拒答。
- `evidence`：任何分数都要求文本证据（用于验证「纯字面证据够不够」）。
- `name_guard`：问句是「纯菜名」且库里没有这道菜 → 拒答；其余沿用单阈值。
- `hybrid`：`name_guard` + `dual`。

`looks_like_name_query` 是 QueryAnalyzer 的 v0，靠规则识别「纯菜名问句」。
它的已知边界写在 docstring 里：宁可漏判（退化为单阈值），也不要误判
（误判会把正常问题整条拒掉，代价比漏一条泄漏大）。
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

# 出现这些词就不是「纯问菜名」：问的是做法、用量、条件或推荐
NAME_LIKE_BLOCKLIST = (
    "怎么", "如何", "什么", "哪些", "多少", "几", "多久", "推荐", "适合",
    "可以", "能", "想", "要", "吃", "喝", "找", "做", "有", "我",
    "一份", "早餐", "午餐", "晚餐",
)

MAX_NAME_QUERY_LEN = 8


@dataclass(frozen=True)
class Knowledge:
    """拒答判据需要的离线知识：菜名集合与菜谱原料。"""

    names: frozenset[str] = frozenset()
    ingredients: dict[str, list[str]] = field(default_factory=dict)


@dataclass(frozen=True)
class AbstainPolicy:
    kind: str = "single"
    recall_similarity: float = 0.50
    accept_similarity: float = 0.60
    name_coverage: float = 0.60
    min_ingredient_hits: int = 1

    @property
    def needs_knowledge(self) -> bool:
        return self.kind in {"dual", "evidence", "name_guard", "hybrid"}

    def gate(self, base_min_similarity: float) -> float:
        """召回门槛：需要看低分区的策略把门槛放低，再由 `decide` 收紧。"""

        if self.kind in {"dual", "evidence", "hybrid"}:
            return self.recall_similarity

        return base_min_similarity

    def tuned(self, **kwargs) -> AbstainPolicy:
        return replace(self, **kwargs)


@dataclass(frozen=True)
class Decision:
    answered: bool
    reason: str
    top_score: float | None = None


def looks_like_name_query(normalized_query: str) -> bool:
    """是否为「纯菜名」问句（如「宫保鸡丁」）。

    规则：短、且不含做法/用量/推荐类功能词。
    已知边界：菜名本身含「吃 / 喝 / 做」等字（如「炒酸奶」）会被漏判 —— 漏判
    只会退化为单阈值，不会误拒，这是刻意选择的保守方向。
    """

    query = normalized_query.strip()

    if not query or len(query) > MAX_NAME_QUERY_LEN:
        return False

    return not any(word in query for word in NAME_LIKE_BLOCKLIST)


def name_coverage(query: str, name: str) -> float:
    """query 的字符被菜名覆盖的比例，用于降低「近似菜品」的接受概率。

    「北京烤鸭」 vs 「啤酒鸭」= 1/4 = 0.25；「宫保鸡丁」 vs 「宫保鸡丁」= 1.0。
    """

    query_chars = set(query)
    if not query_chars:
        return 0.0

    return len(query_chars & set(name)) / len(query_chars)


def ingredient_hits(query: str, ingredients: list[str]) -> int:
    return sum(
        1
        for ingredient in ingredients
        if len(ingredient) >= 2 and ingredient in query
    )


def _evidence(
    normalized_query: str,
    recipe_name: str,
    recipe_id: str,
    knowledge: Knowledge,
    policy: AbstainPolicy,
) -> tuple[bool, dict]:
    coverage = name_coverage(normalized_query, recipe_name)
    hits = ingredient_hits(normalized_query, knowledge.ingredients.get(recipe_id, []))

    return (
        coverage >= policy.name_coverage or hits >= policy.min_ingredient_hits,
        {"name_coverage": coverage, "ingredient_hits": hits},
    )


def decide(
    query: dict,
    recipes: list,
    policy: AbstainPolicy,
    knowledge: Knowledge | None = None,
) -> Decision:
    """是否作答，以及原因。

    `recipes` 必须已经过策略对应的召回门槛（见 `AbstainPolicy.gate`）。
    """

    knowledge = knowledge or Knowledge()
    normalized = query.get("normalized") or ""

    if not recipes:
        return Decision(False, "no_candidate", None)

    top = recipes[0]
    score = float(top.score)

    if policy.kind == "single":
        return Decision(True, "ok", score)

    if policy.kind in {"name_guard", "hybrid"}:
        if looks_like_name_query(normalized) and normalized not in knowledge.names:
            return Decision(False, "name_not_in_corpus", score)
        if policy.kind == "name_guard":
            return Decision(True, "ok", score)

    if policy.kind in {"dual", "hybrid"} and score >= policy.accept_similarity:
        return Decision(True, "high_confidence", score)

    ok, _ = _evidence(normalized, top.recipe_name, top.recipe_id, knowledge, policy)

    if ok:
        return Decision(True, "evidence", score)

    return Decision(
        False,
        "weak_evidence" if score >= policy.recall_similarity else "low_confidence",
        score,
    )
