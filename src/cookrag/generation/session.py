from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

from cookrag.generation.answer import Answer, Source
from cookrag.retrieval.query import normalize_query

ANAPHORA = (
    "这道菜", "这个菜", "那道菜", "那个菜", "这道", "那道", "该菜", "它", "上面", "刚才",
)
CONTINUATION = (
    "还有", "然后", "另外", "接着",
    "步骤", "用量", "多少", "多久", "几分钟", "火候", "温度", "呢",
)
NEW_TOPIC_CUES = (
    "怎么做", "如何做", "的做法", "怎么烧", "怎么煮", "怎么炒", "怎么蒸", "怎么烤",
)
MAX_REWRITE_QUERY_CHARS = 10


def rewrite_followup(
        question: str,
        *,
        last_recipe_name: str | None,
        known_recipe_names: Iterable[str] = (),
        last_ingredients: Iterable[str] = (),
) -> tuple[str, bool]:
    """规则式追问改写，返回 (search_query, rewritten)。

    不触发的情况：没有上一道菜；问句含任一库内菜名；
    或含「怎么做/做法」等新话题句式且既无指代也未提上一道菜原料。
    """

    text = question.strip()
    if not last_recipe_name or not text:
        return question, False

    normalized = normalize_query(text)
    if not normalized:
        return question, False

    if any(name and name in normalized for name in known_recipe_names):
        return question, False

    anaphora = next((word for word in ANAPHORA if word in text), None)
    mentions_ingredient = any(len(item) >= 2 and item in normalized for item in last_ingredients)
    has_continuation = any(word in text for word in CONTINUATION)

    if not anaphora and not mentions_ingredient:
        if any(cue in text for cue in NEW_TOPIC_CUES):
            return question, False
        if not (has_continuation and len(normalized) <= MAX_REWRITE_QUERY_CHARS):
            return question, False

    rewritten = text
    if anaphora:
        rewritten = rewritten.replace(anaphora, last_recipe_name, 1)
    if last_recipe_name not in rewritten:
        rewritten = f"{last_recipe_name}{rewritten}"
    return rewritten, rewritten != text


@dataclass(frozen=True)
class PreparedQuery:
    question: str
    search_query: str
    rewritten: bool


@dataclass
class Turn:
    question: str
    search_query: str
    rewritten: bool
    answer: Answer


class ChatSession:
    """对话会话，包含多轮问答。"""

    def __init__(
            self,
            *,
            answer_fn: Callable[[str], Answer],
            recipe_names: Iterable[str] = (),
            ingredients_by_recipe: dict[str, list[str]] | None = None,
            max_history: int = 20,
    ):
        self._answer_fn = answer_fn
        self._recipe_names = tuple(
            sorted({normalize_query(name) for name in recipe_names if name})
        )
        self._ingredients = ingredients_by_recipe or {}
        self._max_history = max(1, max_history)
        self._turns: list[Turn] = []

    @property
    def history(self) -> list[Turn]:
        return list(self._turns)

    def prepare(self, question: str) -> PreparedQuery:
        context = self._followup_context()
        if context is None:
            return PreparedQuery(question=question, search_query=question, rewritten=False)
        last_name, last_ingredients = context
        search_query, rewritten = rewrite_followup(
            question,
            last_recipe_name=last_name,
            known_recipe_names=self._recipe_names,
            last_ingredients=last_ingredients
        )
        return PreparedQuery(question=question, search_query=search_query, rewritten=rewritten)

    def record(self, prepared: PreparedQuery, answer: Answer) -> Turn:
        turn = Turn(
            question=prepared.question,
            search_query=prepared.search_query,
            rewritten=prepared.rewritten,
            answer=answer
        )
        self._turns.append(turn)
        if len(self._turns) > self._max_history:
            self._turns = self._turns[-self._max_history:]
        return turn

    def submit(self, question: str) -> Turn:
        """便利方法：prepare → answer_fn → record（脚本/测试用）。"""
        prepared = self.prepare(question)
        return self.record(prepared, self._answer_fn(prepared.search_query))

    def clear(self) -> None:
        self._turns.clear()

    def last_sources(self) -> list[Source]:
        """返回最近一次回答的来源列表。"""
        if not self._turns:
            return []
        return self._turns[-1].answer.sources

    def _followup_context(self) -> tuple[str, list[str]] | None:
        """返回 (上一道菜名, 上一道菜原料列表) 或 None。"""
        if not self._turns:
            return None
        last = self._turns[-1].answer
        if not last.answered or not last.sources:
            return None
        source = last.sources[0]
        return source.recipe_name, list(self._ingredients.get(source.recipe_id, ()))


def format_sources(sources: list[Source]) -> str:
    """格式化来源列表为字符串。"""
    if not sources:
        return "还没有可显示的来源"

    return "\n".join(
        f"  {index}. {s.recipe_name}  {s.score:.3f}  {s.source_path}"
        for index, s in enumerate(sources, 1)
    )


def format_history(turns: list[Turn]) -> str:
    if not turns:
        return "暂无历史"
    lines = []
    for index, turn in enumerate(turns, 1):
        status = "答" if turn.answer.answered else "拒"
        rewritten = f"（改写→{turn.search_query}）" if turn.rewritten else ""
        preview = " ".join(turn.answer.text.split())[:50]
        lines.append(f"  {index:>2}. [{status}] {turn.question}{rewritten} -> {preview}")
    return "\n".join(lines)


def format_debug(turn: Turn) -> str:
    answer = turn.answer
    return (
        f"question={turn.question} search_query={turn.search_query} "
        f"rewritten={turn.rewritten} answered={answer.answered} "
        f"policy={answer.policy} abstain={answer.abstain_reason} "
        f"ctx_chars={answer.context_chars} latency_ms={answer.latency_ms:.0f} "
        f"notes={answer.notes}"
    )