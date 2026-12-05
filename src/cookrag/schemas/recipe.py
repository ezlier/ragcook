"""菜谱领域模型。

这一层是「数据事实层」的契约：解析器产出 `ParsedDocument`，
SQLite 按这些字段落库，Chroma 只消费 `Chunk`。

设计约束：
- 原文永远保留（`raw_markdown` / `amount_raw` / `servings_raw`），不做单位换算，
  避免在数据层引入不可逆的猜测。
- `doc_id` 由 `source_path` 派生，与旧版本的 `recipe_id` 算法一致，
  保证评测集里的 `source_path` 依然能映射回同一道菜。
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class DocType(StrEnum):
    """文档类型。菜谱与技巧共用同一套解析流程。"""

    RECIPE = "recipe"
    TIP = "tip"


class SectionType(StrEnum):
    """标准章节类型。别名映射见 `ingestion.markdown_parser.SECTION_ALIASES`。"""

    OVERVIEW = "overview"
    INGREDIENTS = "ingredients"
    TOOLS = "tools"
    CALCULATION = "calculation"
    STEPS = "steps"
    TIPS = "tips"
    OTHER = "other"


class DocStatus(StrEnum):
    OK = "ok"
    WARNING = "warning"
    FAILED = "failed"


class ParseWarning(BaseModel):
    """解析告警。宁可留下一条警告，也不要静默丢内容。"""

    code: str
    message: str
    line: int | None = None


class Ingredient(BaseModel):
    name: str
    amount_raw: str = ""
    group: str = "必需"  # 必需 / 进阶 / 可选
    optional: bool = False
    order: int = 0


class RecipeStep(BaseModel):
    index: int
    text: str
    subsection: str | None = None
    section_order: int = 0


class ParsedSection(BaseModel):
    """一个章节切片。三级标题记录父标题，`section` 由父标题与子标题共同判定。"""

    section: SectionType
    heading: str
    subsection: str | None = None
    optional: bool = False
    order: int = 0
    text: str = ""  # 清理后的纯文本，用于写 chunk 与喂 LLM
    raw: str = ""  # 原始 Markdown，便于追溯

    @property
    def display_heading(self) -> str:
        if self.subsection and self.subsection != self.heading:
            return f"{self.heading} / {self.subsection}"
        return self.heading


class Recipe(BaseModel):
    recipe_id: str
    doc_id: str
    name: str
    category: str
    category_label: str
    difficulty: int | None = None
    servings_raw: str | None = None
    description: str | None = None
    ingredients: list[Ingredient] = Field(default_factory=list)
    steps: list[RecipeStep] = Field(default_factory=list)


class ParsedDocument(BaseModel):
    doc_id: str
    doc_type: DocType
    source_path: str
    title: str
    content_hash: str
    raw_markdown: str
    sections: list[ParsedSection] = Field(default_factory=list)
    recipe: Recipe | None = None
    warnings: list[ParseWarning] = Field(default_factory=list)
    status: DocStatus = DocStatus.OK
    imported_at: datetime = Field(default_factory=datetime.now)

    @property
    def warning_codes(self) -> list[str]:
        return [warning.code for warning in self.warnings]


class Chunk(BaseModel):
    """向量检索的最小单位。`text` 与 `embed_text` 必须分离。

    `text` 是干净正文，会原样写进 Chroma 的 documents 并最终进入 LLM 上下文；
    `embed_text` 才额外拼上菜名与章节标题，只为提升召回。
    """

    chunk_id: str
    doc_id: str
    seq: int
    section: SectionType
    subsection: str | None = None
    heading: str
    text: str
    embed_text: str
    content_hash: str
    char_count: int
    recipe_name: str
    category: str
    category_label: str
    difficulty: int | None = None
    source_path: str
    doc_type: DocType = DocType.RECIPE
    optional: bool = False

    def chroma_metadata(self) -> dict[str, Any]:
        """Chroma 只接受标量，None 与空串会被丢弃。"""

        data: dict[str, Any] = {
            "doc_id": self.doc_id,
            "recipe_id": self.doc_id,
            "doc_type": self.doc_type.value,
            "recipe_name": self.recipe_name,
            "category": self.category,
            "category_label": self.category_label,
            "difficulty": self.difficulty,
            "section": self.section.value,
            "section_title": self.heading,
            "sub_section": self.subsection,
            "chunk_index": self.seq,
            "source_path": self.source_path,
            "is_optional": self.optional,
            "content_hash": self.content_hash,
        }
        return {key: value for key, value in data.items() if value is not None and value != ""}
