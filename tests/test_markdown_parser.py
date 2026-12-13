"""解析器回归测试。

样例覆盖五种真实情况：
- `宫保鸡丁`：`###` 子章节、可选原料、嵌套计算；
- `奶油蘑菇汤`：全角标点、`---` 分隔线；
- `虎皮肘子`：表格书写的计算；
- `温泉蛋`：Mermaid 围栏与 `###` 分工序；
- `template/示例菜`：大量 HTML 注释且应被流水线跳过。
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from cookrag.ingestion.chunker import build_chunks
from cookrag.ingestion.markdown_parser import parse_document
from cookrag.schemas.recipe import DocType, SectionType

ROOT = Path(__file__).resolve().parents[1]
DISHES = ROOT / "data" / "dishes"


def load(relative_path: str, doc_type: DocType = DocType.RECIPE):
    markdown = (DISHES / relative_path).read_text(encoding="utf-8-sig")
    return parse_document(markdown, source_path=relative_path, doc_type=doc_type)


def test_gongbao_sections_and_ingredients():
    document = load("meat_dish/宫保鸡丁/宫保鸡丁.md")
    recipe = document.recipe

    assert document.title == "宫保鸡丁"
    assert recipe.difficulty == 4

    step_sections = [s for s in document.sections if s.section is SectionType.STEPS]
    assert len(step_sections) == 2
    assert {s.subsection for s in step_sections} == {
        "简易版本",
        "稍加复杂但是更加令人垂涎欲滴的版本",
    }

    # 旧版把 ### 可选原料 并进必备原料，这里必须是独立的可选分组
    optional_section = [s for s in document.sections if s.optional]
    assert len(optional_section) == 1
    assert optional_section[0].section is SectionType.INGREDIENTS

    required = [item for item in recipe.ingredients if item.group == "必需"]
    optional = [item for item in recipe.ingredients if item.group == "可选"]
    assert len(required) == 13
    assert len(optional) == 4
    assert "油泼辣子" in {item.name for item in optional}


def test_gongbao_chunks_steps_grouped_by_version():
    document = load("meat_dish/宫保鸡丁/宫保鸡丁.md")
    chunks = build_chunks(document)

    simple = [c for c in chunks if c.subsection == "简易版本"]
    complex_ = [c for c in chunks if c.subsection and "复杂" in c.subsection]

    assert simple and complex_
    # 两个版本不能混进同一个 chunk
    assert all("莴笋" not in c.text for c in simple)
    # 存储文本不含旧版前缀
    assert all("菜谱名称：" not in c.text for c in chunks)
    assert all("菜谱分类：" not in c.text for c in chunks)
    # embedding 文本才带菜名
    assert all(c.embed_text.startswith("宫保鸡丁") for c in chunks)


def test_mushroom_soup_cleaning():
    document = load("soup/奶油蘑菇汤.md")
    recipe = document.recipe

    assert recipe.difficulty == 1
    assert recipe.servings_raw == "1~2人"
    assert len(recipe.ingredients) == 9
    assert len(recipe.steps) == 7

    joined = "\n".join(section.text for section in document.sections)
    assert "---" not in joined
    assert "★" not in joined  # 难度星级只进 metadata，不重复进正文
    assert "![ " not in joined


def test_mermaid_fence_removed():
    document = load("breakfast/温泉蛋/温泉蛋.md")
    joined = "\n".join(section.text for section in document.sections)

    assert "```" not in joined
    assert "mermaid" not in joined.lower()

    tools = [s for s in document.sections if s.section is SectionType.TOOLS]
    assert tools, "### 必备工具 应被识别为 tools，而不是混进原料"


def test_table_in_calculation_is_kept():
    document = load("meat_dish/虎皮肘子.md")
    calculation = [
        section.text
        for section in document.sections
        if section.section is SectionType.CALCULATION
    ]
    assert calculation
    assert "猪前肘" in calculation[0]


def test_html_comments_do_not_leak():
    document = load("template/示例菜/示例菜.md")
    joined = "\n".join(section.text for section in document.sections)

    assert "<!--" not in joined
    assert "示例菜谱模板文件" not in joined
    assert document.recipe.difficulty == 4


@pytest.mark.parametrize(
    "relative_path",
    ["meat_dish/宫保鸡丁/宫保鸡丁.md", "soup/奶油蘑菇汤.md"],
)
def test_doc_id_is_stable_and_derived_from_path(relative_path):
    document = load(relative_path)
    expected = hashlib.sha256(relative_path.encode("utf-8")).hexdigest()[:16]

    assert document.doc_id == expected
    assert document.recipe.recipe_id == expected
