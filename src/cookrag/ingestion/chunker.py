from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class DocumentChunk:
    """一个待向量化的文本片段。"""

    id: str
    text: str
    metadata: dict


def classify_heading(heading: str) -> str:
    """将 Markdown 标题归类为标准章节。"""

    heading = heading.strip()

    if any(x in heading for x in ("原料", "食材", "材料")):
        return "ingredients"

    if "计算" in heading or "用量" in heading:
        return "calculation"

    if any(x in heading for x in ("操作", "步骤", "做法")):
        return "steps"

    if any(x in heading for x in ("附加", "提示", "注意", "小贴士")):
        return "tips"

    return "other"


def parse_markdown(
        file_path: Path,
        root_dir: Path,
) -> tuple[str, str, list[tuple[str, str, str]]]:
    """
    解析菜谱 Markdown。

    返回：
        recipe_name: 菜品名称
        category: 菜谱分类
        sections: [(section_type, heading, content), ...]
    """

    content = file_path.read_text(encoding="utf-8-sig")

    relative_path = file_path.relative_to(root_dir)
    category = relative_path.parts[0] if len(relative_path.parts) > 1 else "unknown"

    title_match = re.search(r"^#\s+(.+)$", content, re.MULTILINE)

    recipe_name = (
        title_match.group(1).strip()
        if title_match
        else file_path.stem
    )

    recipe_name = re.sub(r"的做法$", "", recipe_name).strip()

    sections = []
    current_type = "overview"
    current_heading = "菜品介绍"
    current_lines = []

    def save_section():
        body = "\n".join(current_lines).strip()

        if body:
            sections.append(
                (current_type, current_heading, body)
            )

    for line in content.splitlines():

        # 忽略一级标题，菜名已经单独提取
        if re.match(r"^#\s+", line):
            continue

        # 只将二级标题作为章节边界
        match = re.match(r"^##\s+(.+)$", line)

        if match:
            save_section()

            current_heading = match.group(1).strip()
            current_type = classify_heading(current_heading)
            current_lines = []

        else:
            current_lines.append(line)

    save_section()

    return recipe_name, category, sections


def split_list_blocks(text: str) -> list[str]:
    """
    按照 Markdown 列表项拆分内容。
    保留列表项内部的换行和补充说明。
    """

    blocks = []
    current = []

    pattern = re.compile(r"^\s{0,3}(?:\d+[.、)．）]|[-*+])\s+")

    for line in text.splitlines():

        is_new_item = bool(pattern.match(line))

        if is_new_item and current:
            blocks.append("\n".join(current).strip())
            current = []

        current.append(line)

    if current:
        blocks.append("\n".join(current).strip())

    return [block for block in blocks if block]


def pack_blocks(
        blocks: list[str],
        max_chars: int = 1000,
        max_items: int = 4,
) -> list[str]:
    """将多个语义块组合成 Chunk。"""

    result = []
    current = []

    for block in blocks:

        current_length = sum(len(x) for x in current)
        exceed_length = (
                current and current_length + len(block) > max_chars
        )
        exceed_items = len(current) >= max_items

        if exceed_length or exceed_items:
            result.append("\n".join(current))
            current = []

        current.append(block)

    if current:
        result.append("\n".join(current))

    return result


def split_section(
        section_type: str,
        content: str,
        max_chars: int = 1000,
) -> list[str]:
    """根据章节类型选择切分策略。"""

    content = content.strip()

    if not content:
        return []

    # 短章节整体保留
    if len(content) <= max_chars:
        return [content]

    # 操作步骤按列表项切分
    if section_type == "steps":
        blocks = split_list_blocks(content)

        if len(blocks) <= 1:
            blocks = [
                p.strip()
                for p in re.split(r"\n\s*\n", content)
                if p.strip()
            ]

        return pack_blocks(
            blocks,
            max_chars=max_chars,
            max_items=4,
        )

    # 其他章节尽量整体保留。
    # 超长时才按照段落或列表项拆分。
    blocks = [
        p.strip()
        for p in re.split(r"\n\s*\n", content)
        if p.strip()
    ]

    if len(blocks) <= 1:
        blocks = split_list_blocks(content)

    return pack_blocks(
        blocks,
        max_chars=max_chars,
        max_items=12,
    )


def chunk_recipe(
        file_path: Path,
        root_dir: Path,
) -> list[DocumentChunk]:
    """将一份菜谱转换成多个 DocumentChunk。"""

    recipe_name, category, sections = parse_markdown(file_path, root_dir,)

    relative_path = file_path.relative_to(root_dir).as_posix()

    recipe_id = hashlib.sha256(relative_path.encode("utf-8")).hexdigest()[:16]

    chunks = []
    section_counts = {}

    for section_type, heading, content in sections:

        sub_chunks = split_section(
            section_type,
            content,
        )

        for sub_chunk in sub_chunks:
            index = section_counts.get(section_type, 0)
            section_counts[section_type] = index + 1

            # 将菜名、分类和章节信息放入正文
            # 让独立步骤也具有足够的语义上下文
            document = (
                f"菜谱名称：{recipe_name}\n"
                f"菜谱分类：{category}\n"
                f"内容章节：{heading}\n\n"
                f"{sub_chunk}"
            )

            chunk_id = hashlib.sha256(
                f"{recipe_id}:{section_type}:{index}".encode(
                    "utf-8"
                )
            ).hexdigest()

            metadata = {
                "recipe_id": recipe_id,
                "recipe_name": recipe_name,
                "category": category,
                "section": section_type,
                "section_title": heading,
                "chunk_index": index,
                "source_path": relative_path,
            }

            chunks.append(DocumentChunk(
                id=chunk_id,
                text=document,
                metadata=metadata,
            ))

    return chunks
