"""多轮会话：追问改写、来源记录与命令展示数据。"""

import pytest

from cookrag.generation.answer import ABSTAIN_TEXT, Answer, Source, answer_query
from cookrag.generation.context import BuiltContext
from cookrag.generation.session import (
    ChatSession,
    Turn,
    format_debug,
    format_history,
    format_sources,
    rewrite_followup,
)
from cookrag.schemas.retrieval import RecipeHit, RetrievalDebug, RetrievalResult

NAMES = ("宫保鸡丁", "鱼香肉丝", "奶油蘑菇汤")
INGREDIENTS = {
    "r_gongbao": ["鸡腿肉", "花生", "干辣椒"],
    "r_cream": ["白蘑菇", "淡奶油", "牛奶"],
}


def test_rewrite_anaphora_followup():
    query, rewritten = rewrite_followup(
        "那它的步骤呢？", last_recipe_name="宫保鸡丁",
        known_recipe_names=NAMES, last_ingredients=INGREDIENTS["r_gongbao"],
    )
    assert (query, rewritten) == ("那宫保鸡丁的步骤呢？", True)


def test_rewrite_ingredient_followup():
    query, rewritten = rewrite_followup(
        "淡奶油放多少？", last_recipe_name="奶油蘑菇汤",
        known_recipe_names=NAMES, last_ingredients=INGREDIENTS["r_cream"],
    )
    assert (query, rewritten) == ("奶油蘑菇汤淡奶油放多少？", True)


def test_rewrite_short_quantity_followup():
    query, rewritten = rewrite_followup(
        "需要多少鸡肉？", last_recipe_name="宫保鸡丁",
        known_recipe_names=NAMES, last_ingredients=INGREDIENTS["r_gongbao"],
    )
    assert (query, rewritten) == ("宫保鸡丁需要多少鸡肉？", True)


@pytest.mark.parametrize("question", [
    "北京烤鸭怎么做？",        # 库外新菜名：不能被注入上一道菜（否则 name_guard 失效）
    "宫保鸡丁怎么做？",        # 已含菜名
    "鱼香肉丝需要多少肉？",    # 已含另一道菜名
    "推荐几道适合带饭的家常菜",  # 新问题、无续接线索
])
def test_rewrite_leaves_non_followup_untouched(question):
    assert rewrite_followup(
        question, last_recipe_name="宫保鸡丁",
        known_recipe_names=NAMES, last_ingredients=INGREDIENTS["r_gongbao"],
    ) == (question, False)


def test_no_last_recipe_no_rewrite():
    assert rewrite_followup(
        "需要多少鸡肉？", last_recipe_name=None, known_recipe_names=NAMES,
    ) == ("需要多少鸡肉？", False)


class StubService:
    def __init__(self):
        self.queries: list[str] = []

    def search(self, query, top_k=None):
        self.queries.append(query)
        if "佛跳墙" in query:
            recipes, reason = [], "name_not_in_corpus"
        else:
            recipes, reason = [RecipeHit(
                recipe_id="r_gongbao", recipe_name="宫保鸡丁",
                category="meat", source_path="a.md", score=0.9,
            )], None
        return RetrievalResult(
            query=query, recipes=recipes,
            debug=RetrievalDebug(
                normalized_query=query, kept=len(recipes), policy="name_guard",
                abstain_reason=reason,
                notes=[] if recipes else [f"abstained:{reason}"],
            ),
        )


class StubBuilder:
    def build(self, recipes):
        return BuiltContext(
            text="【宫保鸡丁】...",
            recipe_ids=[hit.recipe_id for hit in recipes],
            used_chars=12,
        )


def test_three_turn_scripted_session():
    service = StubService()
    llm_calls: list[list[dict]] = []

    def fake_chat(messages):
        llm_calls.append(messages)
        return "宫保鸡丁的答案"

    session = ChatSession(
        answer_fn=lambda query: answer_query(
            query, service=service, builder=StubBuilder(), chat_fn=fake_chat,
        ),
        recipe_names=NAMES,
        ingredients_by_recipe=INGREDIENTS,
    )

    turn1 = session.submit("宫保鸡丁怎么做？")
    assert turn1.rewritten is False
    assert turn1.answer.answered is True
    assert turn1.answer.sources[0].recipe_name == "宫保鸡丁"

    turn2 = session.submit("需要多少鸡肉？")
    assert turn2.rewritten is True
    assert turn2.search_query == "宫保鸡丁需要多少鸡肉？"
    assert service.queries[-1] == "宫保鸡丁需要多少鸡肉？"
    assert turn2.answer.answered is True
    assert turn2.answer.sources[0].recipe_name == "宫保鸡丁"
    assert len(llm_calls) == 2

    turn3 = session.submit("佛跳墙怎么做？")
    assert turn3.rewritten is False
    assert turn3.answer.answered is False
    assert turn3.answer.text == ABSTAIN_TEXT
    assert [s.recipe_name for s in turn3.answer.sources] == []
    assert len(llm_calls) == 2          # 拒答轮没有调用 LLM
    assert len(session.history) == 3


def _echo_session(max_history: int = 20) -> ChatSession:
    return ChatSession(
        answer_fn=lambda query: Answer(
            answered=True, text="ok",
            sources=[Source("宫保鸡丁", "a.md", 0.9, "r_gongbao")],
        ),
        recipe_names=NAMES,
        ingredients_by_recipe=INGREDIENTS,
        max_history=max_history,
    )


def test_clear_resets_followup_context():
    session = _echo_session()
    session.submit("宫保鸡丁怎么做？")
    assert session.prepare("需要多少鸡肉？").rewritten is True

    session.clear()

    assert session.history == []
    assert session.prepare("需要多少鸡肉？").rewritten is False


def test_history_is_trimmed():
    session = _echo_session(max_history=2)
    for question in ("宫保鸡丁怎么做？", "需要多少鸡肉？", "鱼香肉丝怎么做？"):
        session.submit(question)

    assert len(session.history) == 2
    assert session.history[0].question == "需要多少鸡肉？"


def test_renderers_for_commands():
    turn = Turn(
        question="需要多少鸡肉？", search_query="宫保鸡丁需要多少鸡肉？", rewritten=True,
        answer=Answer(
            answered=True, text="答案", policy="name_guard", latency_ms=5.0,
            sources=[Source("宫保鸡丁", "a.md", 0.9, "r_gongbao")],
        ),
    )

    sources = format_sources(turn.answer.sources)
    assert "宫保鸡丁" in sources and "0.900" in sources and "a.md" in sources

    history = format_history([turn])
    assert "改写→宫保鸡丁需要多少鸡肉？" in history and "[答]" in history

    debug = format_debug(turn)
    assert "rewritten=True" in debug and "answered=True" in debug
    assert format_sources([]) == "还没有可显示的来源"
    assert format_history([]) == "暂无历史"
