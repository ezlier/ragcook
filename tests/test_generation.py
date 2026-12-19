"""ask 编排的三条边界：拒答短路、来源顺序、上下文注入。

三条断言各自对应一类真实事故：
- 拒答时仍调用 LLM：白烧钱，且模型在没有资料时会自由发挥；
- 排序改了但 sources 没跟上：用户核对时被指向另一道菜；
- 上下文拼好了却没塞进 prompt：模型答得通顺，但完全没看资料。

全部使用 Stub + 假 chat_fn，不加载 bge-m3、不联网、不读 .env。
"""

import pytest

from cookrag.generation.answer import ABSTAIN_TEXT, answer_query
from cookrag.generation.context import BuiltContext
from cookrag.schemas.retrieval import RecipeHit, RetrievalDebug, RetrievalResult

CONTEXT = "【宫保鸡丁】(meat, 相关度 0.710)\n## 原料\n鸡腿肉 300g"


class StubService:
    """只实现 answer_query 用到的 search，返回可控的 RetrievalResult。"""

    def __init__(self, recipes, reason=None):
        self.recipes, self.reason = recipes, reason

    def search(self, query, top_k=None):
        return RetrievalResult(
            query=query,
            recipes=self.recipes,
            debug=RetrievalDebug(
                normalized_query=query,
                kept=len(self.recipes),
                policy="name_guard",
                abstain_reason=self.reason,
                notes=[] if self.recipes else [f"abstained:{self.reason}"],
            ),
        )


class StubBuilder:
    def __init__(self, text=CONTEXT):
        self.text = text
        self.calls = 0

    def build(self, recipes):
        self.calls += 1
        return BuiltContext(
            text=self.text,
            recipe_ids=[hit.recipe_id for hit in recipes],
            used_chars=len(self.text),
        )


def hit(recipe_id="r_gongbao", name="宫保鸡丁", score=0.71, source_path="a.md"):
    return RecipeHit(
        recipe_id=recipe_id,
        recipe_name=name,
        category="meat",
        source_path=source_path,
        score=score,
    )


def explode(messages):
    raise AssertionError("拒答路径不应调用 LLM")


def test_abstain_never_calls_llm():
    builder = StubBuilder()
    result = answer_query(
        "佛跳墙怎么做？",
        service=StubService([], reason="name_not_in_corpus"),
        builder=builder,
        chat_fn=explode,  # 只要被调用就失败
    )

    assert result.answered is False
    assert result.text == ABSTAIN_TEXT
    assert result.sources == []
    assert result.context == ""
    assert result.abstain_reason == "name_not_in_corpus"
    assert result.notes == ["abstained:name_not_in_corpus"]
    assert builder.calls == 0  # 拒答时连上下文都不该拼


def test_answered_builds_sources_in_rank_order():
    def fake_chat(messages):
        return "鸡腿肉 300g，切丁。"

    result = answer_query(
        "宫保鸡丁怎么做？",
        service=StubService([
            hit(score=0.71),
            hit("r_yuxiang", "鱼香肉丝", 0.62, "b.md"),
        ]),
        builder=StubBuilder(),
        chat_fn=fake_chat,
    )

    assert result.answered is True
    assert result.text == "鸡腿肉 300g，切丁。"
    assert [source.recipe_name for source in result.sources] == ["宫保鸡丁", "鱼香肉丝"]
    assert [source.score for source in result.sources] == pytest.approx([0.71, 0.62])
    assert [source.source_path for source in result.sources] == ["a.md", "b.md"]
    assert result.context_chars == len(CONTEXT)
    assert [s.recipe_id for s in result.sources] == ["r_gongbao", "r_yuxiang"]


def test_context_and_question_reach_the_prompt():
    captured = {}

    def fake_chat(messages):
        captured["messages"] = messages
        return "ok"

    answer_query(
        "宫保鸡丁怎么做？",
        service=StubService([hit()]),
        builder=StubBuilder(),
        chat_fn=fake_chat,
    )

    system, user = captured["messages"]
    assert system["role"] == "system"
    assert "不得" in system["content"]  # 硬约束仍在
    assert user["role"] == "user"
    assert "鸡腿肉 300g" in user["content"]  # 上下文注入
    assert "宫保鸡丁怎么做？" in user["content"]  # 问题注入
    assert captured["messages"][0]["content"] != user["content"]
