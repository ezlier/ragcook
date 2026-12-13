"""把检索命中的菜谱拼成 LLM 上下文。

两层分工：
- `render_recipe` / `group_by_section`：纯函数，只吃 list[dict]，可单测；
- `ContextBuilder`：唯一碰 SQLite 的地方，负责取 chunk 与分配预算。
"""

from __future__ import annotations

from dataclasses import dataclass, field

SECTION_ORDER = ("overview", "ingredients", "calculation", "steps", "tips")
SECTION_TITLE = {
    "overview": "概览",
    "ingredients": "原料",
    "calculation": "份量与难度",  # 这个 chunk 里是"预估烹饪难度/时间"
    "steps": "步骤",
    "tips": "技巧",
}
DEFAULT_BUDGET = 3000
MIN_RECIPE_BUDGET = 600


@dataclass
class BuiltContext:
    text: str
    recipe_ids: list[str] = field(default_factory=list)
    used_chars: int = 0
    truncated: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def group_by_section(chunks: list[dict]
                     ) -> dict[str, list[tuple[str, list[str]]]]:

    groups: dict[str, list[tuple[str, list[str]]]] = {}

    for c in chunks:
        entries = groups.setdefault(c["section"], [])
        heading = c["heading"]
        if entries and entries[-1][0] == heading:
            entries[-1][1].append(c["text"])
        else:
            entries.append((heading, [c["text"]]))

    return groups


def render_recipe(name, meta, chunks, budget, sections=SECTION_ORDER):
    groups = group_by_section(chunks)
    parts = [f"【{name}】{meta}"]

    for section in sections:
        for heading, texts in groups.get(section, []):
            title = SECTION_TITLE.get(section, heading)
            parts.append(f"## {title}\n" + "\n".join(texts))

    text = "\n\n".join(parts)
    if len(text) < budget:
        return text, False

    cut = text[:budget].rsplit("\n", 1)[0]

    return (cut or text[:budget]), True


class ContextBuilder:
    def __init__(self, store, budget: int = DEFAULT_BUDGET, sections=SECTION_ORDER):
        self.store, self.budget, self.sections = store, budget, sections

    def build(self, recipes) -> BuiltContext:
        if not recipes:
            return BuiltContext(text="", notes=["empty_recipes"])

        per = max(MIN_RECIPE_BUDGET, self.budget // len(recipes))
        blocks, truncated, notes = [], [], []

        for hit in recipes:
            chunks = self.store.list_chunks_by_doc(hit.recipe_id)
            if not chunks:
                notes.append(f"no_chunk:{hit.recipe_id}")
                continue
            meta = f"({hit.category}, 相关度 {hit.score: 3f})"
            text, cut = render_recipe(hit.recipe_name, meta, chunks, per, self.sections)
            blocks.append(text)
            if cut:
                truncated.append(hit.recipe_name)

        body = "\n\n---\n\n".join(blocks)
        if truncated:
            body += (
                f"\n\n【注意】以下菜谱内容因长度限制被截断：{'、'.join(truncated)}。"
                "若用户所需信息可能落在截断部分，请明确说明资料不完整。"
            )

        return BuiltContext(
            text=body,
            recipe_ids=[hit.recipe_id for hit in recipes],
            used_chars=len(body),
            truncated=truncated,
            notes=notes,
        )