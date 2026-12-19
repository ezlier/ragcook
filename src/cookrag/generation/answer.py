"""检索 → 上下文 → LLM 的编排。纯逻辑，不含 IO 与打印，便于测试。"""

from __future__ import annotations

from dataclasses import dataclass, field

from cookrag.generation.context import ContextBuilder
from cookrag.generation.llm import chat
from cookrag.generation.prompt import build_messages

ABSTAIN_TEXT = "知识库里没有找到可靠的菜谱，无法回答这个问题。"


@dataclass
class Source:
    recipe_name: str
    source_path: str
    score: float
    recipe_id: str = ""


@dataclass
class Answer:
    answered: bool
    text: str
    sources: list[Source] = field(default_factory=list)
    context: str = ""
    abstain_reason: str | None = None
    context_chars: int = 0
    latency_ms: float = 0.0
    policy: str = "single"
    notes: list[str] = field(default_factory=list)


def answer_query(question, *, service, builder: ContextBuilder, chat_fn=chat) -> Answer:
    result = service.search(question)
    latency = result.debug.latency_ms

    if not result.recipes:  # 拒答：绝不进 LLM
        return Answer(
            answered=False, text=ABSTAIN_TEXT,
            abstain_reason=result.debug.abstain_reason,
            latency_ms=latency, policy=result.debug.policy,
            notes=list(result.debug.notes),
        )

    ctx = builder.build(result.recipes)

    kept_ids = set(ctx.recipe_ids)
    sources = [Source(
            recipe_name=hit.recipe_name,
            source_path=hit.source_path,
            score=hit.score,
            recipe_id=hit.recipe_id
        )
        for hit in result.recipes
        if hit.recipe_id in kept_ids
    ]

    text = chat_fn(build_messages(ctx.text, question))

    return Answer(
        answered=True,
        text=text,
        context=ctx.text,
        sources=sources,
        context_chars=ctx.used_chars,
        latency_ms=latency,
        policy=result.debug.policy,
        notes=list(result.debug.notes) + ctx.notes,
    )
