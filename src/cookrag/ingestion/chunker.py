"""章节级切分。

两条硬约束：

- `text` 是干净正文，原样写入 Chroma 的 documents，最终进入 LLM 上下文；
- `embed_text` 才附加菜名与章节标题，只用于向量化。
  旧版把「菜谱名称/菜谱分类/内容章节」拼进正文，既污染上下文，
  也把同菜不同章节的相似度整体抬高。

步骤按 4 条一组打包，保留全局步骤编号，避免同一道菜的操作被切碎后失去顺序。
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from cookrag.ingestion.markdown_parser import parse_document
from cookrag.schemas.recipe import (
    Chunk,
    DocType,
    ParsedDocument,
    RecipeStep,
    SectionType,
)

MAX_CHARS = 800
STEPS_PER_CHUNK = 4

CHUNKER_VERSION = "2"

_SENTENCE_END = re.compile(r"(?<=[。！？；!?;])")


def _hard_split(text: str, max_chars: int) -> list[str]:
    """超长单段按句末符号切，实在切不动才按字符数硬切。"""

    if len(text) <= max_chars:
        return [text]

    sentences = [item for item in _SENTENCE_END.split(text) if item]
    if len(sentences) <= 1:
        return [
            text[start:start + max_chars].strip()
            for start in range(0, len(text), max_chars)
            if text[start:start + max_chars].strip()
        ]

    pieces: list[str] = []
    buffer: list[str] = []
    size = 0

    for sentence in sentences:
        if buffer and size + len(sentence) > max_chars:
            pieces.append("".join(buffer).strip())
            buffer, size = [], 0
        buffer.append(sentence)
        size += len(sentence)

    if buffer:
        pieces.append("".join(buffer).strip())

    return [piece for piece in pieces if piece]


def _pack_paragraphs(text: str, max_chars: int = MAX_CHARS) -> list[str]:
    """按空行分段后贪心打包，尽量不切断语义块。"""

    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    paragraphs = [item.strip() for item in re.split(r"\n\s*\n", text) if item.strip()]
    if len(paragraphs) <= 1:
        return _hard_split(text, max_chars)

    pieces: list[str] = []
    buffer: list[str] = []
    size = 0

    for paragraph in paragraphs:
        if buffer and size + len(paragraph) + 1 > max_chars:
            pieces.append("\n".join(buffer))
            buffer, size = [], 0
        buffer.append(paragraph)
        size += len(paragraph) + 1

    if buffer:
        pieces.append("\n".join(buffer))

    result: list[str] = []
    for piece in pieces:
        result.extend(_hard_split(piece, max_chars))
    return result


def _pack_steps(
    steps: list[RecipeStep],
    max_chars: int = MAX_CHARS,
    per_chunk: int = STEPS_PER_CHUNK,
) -> list[str]:
    """每 `per_chunk` 条步骤一组，保留全局编号。"""

    pieces: list[str] = []
    buffer: list[str] = []
    size = 0

    for step in steps:
        line = f"{step.index}. {step.text}"
        if buffer and (len(buffer) >= per_chunk or size + len(line) > max_chars):
            pieces.append("\n".join(buffer))
            buffer, size = [], 0
        buffer.append(line)
        size += len(line) + 1

    if buffer:
        pieces.append("\n".join(buffer))

    return pieces


def _embed_context(document: ParsedDocument, section) -> str:
    """向量化用的上下文：菜名 + 子章节（或章节）标题。"""

    parts = [document.title]
    if section.subsection:
        parts.append(section.subsection)
    elif section.section is not SectionType.OVERVIEW:
        parts.append(section.heading)
    return " / ".join(part for part in parts if part)


def build_chunks(
    document: ParsedDocument,
    *,
    max_chars: int = MAX_CHARS,
    steps_per_chunk: int = STEPS_PER_CHUNK,
) -> list[Chunk]:
    """把一份已解析文档切成 Chunk 列表。"""

    recipe = document.recipe
    chunks: list[Chunk] = []
    seq = 0

    for section in document.sections:
        if section.section is SectionType.STEPS and recipe is not None:
            steps = [step for step in recipe.steps if step.section_order == section.order]
            pieces = (
                _pack_steps(steps, max_chars, steps_per_chunk)
                if steps
                else _pack_paragraphs(section.text, max_chars)
            )
        else:
            pieces = _pack_paragraphs(section.text, max_chars)

        context = _embed_context(document, section)

        for piece in pieces:
            seq += 1
            content_hash = hashlib.sha256(piece.encode()).hexdigest()[:12]
            chunk_id = hashlib.sha256(
                (
                    f"{document.doc_id}|{section.section.value}|"
                    f"{section.subsection or '-'}|{seq}|{content_hash}"
                ).encode()
            ).hexdigest()[:32]

            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    doc_id=document.doc_id,
                    seq=seq,
                    section=section.section,
                    subsection=section.subsection,
                    heading=section.display_heading,
                    text=piece,
                    embed_text=f"{context}\n{piece}" if context else piece,
                    content_hash=content_hash,
                    char_count=len(piece),
                    recipe_name=recipe.name if recipe else document.title,
                    category=recipe.category if recipe else "tips",
                    category_label=recipe.category_label if recipe else "技巧",
                    difficulty=recipe.difficulty if recipe else None,
                    source_path=document.source_path,
                    doc_type=document.doc_type,
                    optional=section.optional,
                )
            )

    return chunks


def chunk_recipe(file_path: Path, root_dir: Path) -> list[Chunk]:
    """兼容旧调用：直接从文件切出 Chunk。新代码请走 `pipeline.ingest_file`。"""

    root = Path(root_dir)
    source_path = Path(file_path).relative_to(root).as_posix()
    document = parse_document(
        Path(file_path).read_text(encoding="utf-8-sig"),
        source_path=source_path,
        doc_type=DocType.RECIPE,
        fallback_title=Path(file_path).stem,
    )
    return build_chunks(document)
