"""Markdown 菜谱解析器。

相比旧版正则扫描，这里用 `markdown-it-py` 的词法结果定位标题边界，解决四个
具体问题：

1. `###` 也是章节边界：`### 可选原料`、`### 简易版本` 不再被父章节吞掉；
2. 以表格书写的原料（如 `虎皮肘子.md`）也能抽取；
3. 图片、水平线、HTML 注释、Mermaid 围栏不会进入正文；
4. 解析告警显式返回，而不是静默丢弃。

`parse_document` 是纯函数：只接收文本与身份信息，不碰文件系统，便于单测。
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from markdown_it import MarkdownIt

from cookrag.schemas.recipe import (
    DocStatus,
    DocType,
    Ingredient,
    ParsedDocument,
    ParsedSection,
    ParseWarning,
    Recipe,
    RecipeStep,
    SectionType,
)

# 章节别名。命中顺序即优先级：先原料，再计算，再操作，最后提示。
SECTION_ALIASES: dict[SectionType, tuple[str, ...]] = {
    SectionType.INGREDIENTS: (
        "原料", "食材", "材料", "主料", "辅料", "香料", "配料", "所需",
    ),
    SectionType.CALCULATION: ("计算", "用量", "配比", "比例"),
    SectionType.STEPS: (
        "操作", "步骤", "做法", "制作", "烹饪", "准备", "备菜", "备料",
        "预处理", "前期", "打发", "烘烤", "冷却", "腌制", "调味", "版本",
    ),
    SectionType.TIPS: ("附加", "提示", "注意", "小贴士", "说明", "备注", "参考"),
    SectionType.TOOLS: ("工具",),
}

CATEGORY_LABELS: dict[str, str] = {
    "aquatic": "水产",
    "breakfast": "早餐",
    "condiment": "调料",
    "dessert": "甜点",
    "drink": "饮品",
    "meat_dish": "荤菜",
    "semi-finished": "半成品",
    "soup": "汤羹",
    "staple": "主食",
    "vegetable_dish": "素菜",
    "template": "模板",
    "tips": "技巧",
    "unknown": "未分类",
}

_OPTIONAL_WORDS = ("可选", "选加", "非必需", "非必须")
_GROUP_WORDS = ("进阶", "额外", "升级", "选用")

_MD = MarkdownIt("commonmark").enable("table")

_BULLET = re.compile(r"^(?P<indent>[ \t]*)(?:\d+[.、)．）]|[-*+])\s+(?P<body>.+)$")
_TABLE_SEP = re.compile(r"^:?-{2,}:?$")
_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_IMAGE_LINE = re.compile(r"^!\[[^\]]*\]\([^)]*\)$")
_HR_LINE = re.compile(r"^(?:-{3,}|\*{3,}|_{3,})$")
_HTML_TAG_LINE = re.compile(r"^</?[A-Za-z][^>]*>$")
_DIFFICULTY_LINE = re.compile(r"^预估?烹饪难度\s*[:：]\s*[★☆]+$")
_INLINE_IMAGE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_INLINE_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_BOLD = re.compile(r"\*\*(.+?)\*\*|__(.+?)__")
_ITALIC = re.compile(r"(?<![*\w])\*([^*\n]+)\*(?![*\w])")


def classify_heading(heading: str) -> SectionType:
    """把任意标题映射到标准章节；无法识别时返回 `OTHER`。"""

    text = heading.strip()
    if not text:
        return SectionType.OTHER

    # "必备原料和工具" 同时含「原料」「工具」，应归为原料而非工具
    ingredient_aliases = SECTION_ALIASES[SectionType.INGREDIENTS]
    if "工具" in text and not any(alias in text for alias in ingredient_aliases):
        return SectionType.TOOLS

    for section, aliases in SECTION_ALIASES.items():
        if section is SectionType.TOOLS:
            continue
        if any(alias in text for alias in aliases):
            return section

    return SectionType.OTHER


def is_optional_heading(heading: str) -> bool:
    return any(word in heading for word in _OPTIONAL_WORDS)


def clean_markdown(raw: str) -> str:
    """把 Markdown 片段压成可直接喂给 LLM 的纯文本。

    保留列表符号与原始措辞（"适量"、"少许" 不做单位换算），只去掉渲染噪声。
    """

    text = _HTML_COMMENT.sub("", raw)
    text = text.replace("\u00a0", " ").replace("\u200b", "")

    lines: list[str] = []
    in_fence = False
    drop_fence_body = False

    for line in text.splitlines():
        fence = re.match(r"^\s*```+\s*([A-Za-z0-9_-]*)", line)
        if fence:
            if not in_fence:
                in_fence = True
                drop_fence_body = fence.group(1).lower() in {"mermaid", "math"}
            else:
                in_fence = False
                drop_fence_body = False
            continue

        if in_fence and drop_fence_body:
            continue

        stripped = line.strip()
        if not stripped:
            lines.append("")
            continue
        if _IMAGE_LINE.match(stripped) or _HR_LINE.match(stripped):
            continue
        if _HTML_TAG_LINE.match(stripped):
            continue
        # 难度星级已在 metadata 中，正文不再重复，避免抬高同菜概览的相似度
        if _DIFFICULTY_LINE.match(stripped):
            continue

        # 四级及以下标题不参与切分，只保留标题文字
        stripped = re.sub(r"^#{4,6}\s+", "", stripped)
        stripped = _INLINE_IMAGE.sub(r"\1", stripped)
        stripped = _INLINE_LINK.sub(r"\1", stripped)
        stripped = _BOLD.sub(lambda match: match.group(1) or match.group(2), stripped)
        stripped = _ITALIC.sub(r"\1", stripped)
        lines.append(stripped.rstrip())

    collapsed: list[str] = []
    for line in lines:
        if line == "" and collapsed and collapsed[-1] == "":
            continue
        collapsed.append(line)

    return "\n".join(collapsed).strip()


def _headings(text: str) -> list[tuple[int, str, int, int]]:
    """返回 [(level, text, start_line, end_line)]，`end_line` 已是标题之后一行。"""

    tokens = _MD.parse(text)
    result: list[tuple[int, str, int, int]] = []

    for index, token in enumerate(tokens):
        if token.type != "heading_open" or not token.map:
            continue
        level = int(token.tag[1:])
        inline = tokens[index + 1] if index + 1 < len(tokens) else None
        content = inline.content.strip() if inline is not None else ""
        start, end = token.map
        result.append((level, content, start, end))

    return result


def _clean_title(title: str, fallback: str) -> str:
    name = title.strip() or fallback
    name = re.sub(r"的做法$", "", name).strip()
    return name or fallback


def _split_sections(
    text: str,
    warnings: list[ParseWarning],
) -> tuple[str, list[ParsedSection], str]:
    """按 `##` / `###` 切分，返回 (标题, 章节列表, 概览文本)。"""

    lines = text.splitlines()
    headings = _headings(text)
    subs = [item for item in headings if 2 <= item[0] <= 3]

    title = ""
    title_line: int | None = None
    for level, content, start, _ in headings:
        if level == 1:
            title, title_line = content, start
            break

    overview_end = subs[0][2] if subs else len(lines)
    overview_lines = [
        line for index, line in enumerate(lines[:overview_end]) if index != title_line
    ]
    overview_text = clean_markdown("\n".join(overview_lines))

    sections: list[ParsedSection] = []
    order = 0

    if overview_text:
        sections.append(
            ParsedSection(
                section=SectionType.OVERVIEW,
                heading="菜品介绍",
                order=order,
                text=overview_text,
                raw="\n".join(overview_lines).strip(),
            )
        )
        order += 1

    parent_heading: str | None = None

    for index, (level, heading_text, _, body_start) in enumerate(subs):
        body_end = subs[index + 1][2] if index + 1 < len(subs) else len(lines)
        raw = "\n".join(lines[body_start:body_end])

        if level == 2:
            parent_heading = heading_text
            section_heading = heading_text
            subsection = None
        else:
            section_heading = parent_heading or heading_text
            subsection = None if heading_text == section_heading else heading_text

        section_type = classify_heading(heading_text)
        if section_type is SectionType.OTHER and subsection is not None:
            # 三级标题（简易版本 / 打发蛋白…）继承父章节类型
            parent_type = classify_heading(section_heading)
            if parent_type is not SectionType.OTHER:
                section_type = parent_type

        cleaned = clean_markdown(raw)
        if not cleaned:
            continue

        sections.append(
            ParsedSection(
                section=section_type,
                heading=section_heading,
                subsection=subsection,
                optional=is_optional_heading(heading_text),
                order=order,
                text=cleaned,
                raw=raw.strip(),
            )
        )
        order += 1

    unknown = {
        section.display_heading
        for section in sections
        if section.section is SectionType.OTHER
    }
    if unknown:
        warnings.append(
            ParseWarning(
                code="unknown_section",
                message="未识别章节：" + "、".join(sorted(unknown)),
            )
        )

    duplicates: list[str] = []
    for previous, current in zip(sections, sections[1:], strict=False):
        if previous.heading == current.heading and previous.subsection == current.subsection:
            duplicates.append(current.display_heading)
    if duplicates:
        warnings.append(
            ParseWarning(
                code="duplicate_section",
                message="重复章节：" + "、".join(duplicates),
            )
        )

    return title, sections, overview_text


def _table_cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _is_group_header(body: str) -> bool:
    text = body.strip().strip("：:")
    if len(text) > 12:
        return False
    return text.endswith(("配料", "材料", "原料", "食材"))


def _group_of(body: str, default: str) -> str:
    if any(word in body for word in _OPTIONAL_WORDS):
        return "可选"
    if any(word in body for word in _GROUP_WORDS):
        return "进阶"
    return default


def _split_amount(body: str) -> tuple[str, str, bool]:
    """把 "手枪腿（或者鸡胸脯肉） = 1 支（约 350g）" 拆成名称与原始用量。"""

    text = body.strip().strip("*").strip()
    optional = any(word in text for word in _OPTIONAL_WORDS)

    # 去掉结尾的"（可选）"标记，保留名称中的其他括号说明
    text = re.sub(r"[（(]\s*(?:可选|选加|非必须|非必需)\s*[)）]\s*$", "", text).strip()

    for separator in ("=", "＝", "：", ":"):
        if separator in text:
            name, _, amount = text.partition(separator)
            if name.strip():
                return name.strip(), amount.strip(), optional

    match = re.match(r"^(.+?)\s+([\d０-９].*)$", text)
    if match:
        return match.group(1).strip(), match.group(2).strip(), optional

    return text, "", optional


def _parse_ingredients(sections: list[ParsedSection]) -> list[Ingredient]:
    ingredients: list[Ingredient] = []
    order = 0

    def add(name: str, amount: str, group: str, optional: bool) -> None:
        nonlocal order
        name = name.strip(" 　,，;；。")
        if not name:
            return
        order += 1
        ingredients.append(
            Ingredient(
                name=name,
                amount_raw=amount.strip(),
                group=group,
                optional=optional or group == "可选",
                order=order,
            )
        )

    for section in sections:
        if section.section is not SectionType.INGREDIENTS:
            continue

        base_group = "可选" if section.optional else "必需"
        group = base_group
        lines = section.text.splitlines()
        index = 0

        while index < len(lines):
            line = lines[index]
            if not line.strip():
                index += 1
                continue

            # 表格形式书写的原料：虎皮肘子、部分西点
            if line.lstrip().startswith("|"):
                block: list[str] = []
                while index < len(lines) and lines[index].lstrip().startswith("|"):
                    block.append(lines[index])
                    index += 1

                rows = [_table_cells(item) for item in block]
                rows = [
                    row
                    for row in rows
                    if row and not all(_TABLE_SEP.match(cell) for cell in row)
                ]
                if len(rows) >= 2 and any(
                    word in rows[0][0] for word in ("原料", "材料", "主料", "食材")
                ):
                    for row in rows[1:]:
                        if not row:
                            continue
                        amount = "".join(cell for cell in row[1:] if cell)
                        add(row[0], amount, group, base_group == "可选")
                continue

            match = _BULLET.match(line)
            if not match:
                index += 1
                continue

            indent = len(match.group("indent").replace("\t", "    "))
            body = match.group("body").strip()

            if indent == 0 and _is_group_header(body):
                group = _group_of(body, base_group)
                index += 1
                continue

            name, amount, optional = _split_amount(body)
            add(name, amount, group, optional or base_group == "可选")
            index += 1

    return ingredients


def _parse_steps(sections: list[ParsedSection]) -> list[RecipeStep]:
    steps: list[RecipeStep] = []
    index = 0

    def add(text: str, subsection: str | None, section_order: int) -> None:
        nonlocal index
        cleaned = re.sub(r"^\d+[.、)．）]\s*", "", text.strip())
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if not cleaned:
            return
        index += 1
        steps.append(
            RecipeStep(
                index=index,
                text=cleaned,
                subsection=subsection,
                section_order=section_order,
            )
        )

    for section in sections:
        if section.section is not SectionType.STEPS:
            continue

        lines = section.text.splitlines()
        has_bullets = any(_BULLET.match(line) for line in lines)

        if not has_bullets:
            for paragraph in re.split(r"\n\s*\n", section.text):
                add(paragraph, section.subsection, section.order)
            continue

        current: list[str] = []
        for line in lines:
            match = _BULLET.match(line)
            if match:
                if current:
                    add(" ".join(current), section.subsection, section.order)
                current = [match.group("body").strip()]
                continue
            if line.strip():
                # 列表项的续行（缩进说明）并入当前步骤
                current.append(line.strip())

        if current:
            add(" ".join(current), section.subsection, section.order)

    return steps


def _extract_difficulty(raw: str) -> int | None:
    match = re.search(r"难度\s*[:：]\s*([★☆]+)", raw)
    if not match:
        return None
    stars = match.group(1).count("★")
    return stars or None


def _extract_servings(*texts: str) -> str | None:
    for text in texts:
        match = re.search(r"\d+\s*[~～\-—至]\s*\d+\s*(?:个)?人", text)
        if match:
            return match.group(0).replace(" ", "")
        match = re.search(r"\d+\s*(?:个)?人(?:份|食用)?", text)
        if match:
            return match.group(0).replace(" ", "")
    return None


def parse_document(
    markdown: str,
    *,
    source_path: str,
    doc_type: DocType = DocType.RECIPE,
    fallback_title: str | None = None,
) -> ParsedDocument:
    """解析一份文档。`source_path` 决定 `doc_id`，因此必须传入稳定值。"""

    text = markdown.replace("\ufeff", "")
    doc_id = hashlib.sha256(source_path.encode("utf-8")).hexdigest()[:16]
    content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()

    warnings: list[ParseWarning] = []
    raw_title, sections, overview_text = _split_sections(text, warnings)

    fallback = fallback_title or source_path.rsplit("/", 1)[-1].removesuffix(".md")
    title = _clean_title(raw_title, fallback)
    if not raw_title:
        warnings.append(
            ParseWarning(code="no_title", message="缺少一级标题，已回退到文件名")
        )

    difficulty = _extract_difficulty(text)
    if doc_type is DocType.RECIPE and difficulty is None:
        warnings.append(
            ParseWarning(code="no_difficulty", message="未找到烹饪难度星级")
        )

    recipe: Recipe | None = None

    if doc_type is DocType.RECIPE:
        category = source_path.split("/")[0] if "/" in source_path else "unknown"
        description = "\n".join(
            line for line in overview_text.splitlines() if "难度" not in line
        ).strip()

        recipe = Recipe(
            recipe_id=doc_id,
            doc_id=doc_id,
            name=title,
            category=category,
            category_label=CATEGORY_LABELS.get(category, category),
            difficulty=difficulty,
            servings_raw=_extract_servings(
                " ".join(
                    section.text
                    for section in sections
                    if section.section is SectionType.CALCULATION
                ),
                overview_text,
            ),
            description=description[:200] or None,
            ingredients=_parse_ingredients(sections),
            steps=_parse_steps(sections),
        )

        if not recipe.ingredients:
            warnings.append(
                ParseWarning(code="no_ingredients", message="未解析出任何原料")
            )
        if not recipe.steps:
            warnings.append(
                ParseWarning(code="no_steps", message="未解析出任何操作步骤")
            )

    status = DocStatus.WARNING if warnings else DocStatus.OK

    return ParsedDocument(
        doc_id=doc_id,
        doc_type=doc_type,
        source_path=source_path,
        title=title,
        content_hash=content_hash,
        raw_markdown=text,
        sections=sections,
        recipe=recipe,
        warnings=warnings,
        status=status,
    )


def parse_markdown(
    file_path: Path,
    root_dir: Path,
    doc_type: DocType = DocType.RECIPE,
) -> tuple[str, str, list[tuple[str, str, str]]]:
    """兼容旧接口：返回 (菜名, 分类, [(section, heading, text), ...])。

    新代码请直接用 `parse_document`，它保留了 `###` 与结构化字段。
    """

    root_dir = Path(root_dir)
    relative_path = Path(file_path).relative_to(root_dir)
    source_path = relative_path.as_posix()
    document = parse_document(
        Path(file_path).read_text(encoding="utf-8-sig"),
        source_path=source_path,
        doc_type=doc_type,
        fallback_title=Path(file_path).stem,
    )

    category = document.recipe.category if document.recipe else "unknown"
    sections = [
        (section.section.value, section.display_heading, section.text)
        for section in document.sections
    ]
    return document.title, category, sections
