"""引用一致性检查：回答里的数字+单位必须能在上下文里找到。"""

import pytest

from cookrag.evaluation.citation import (
    ClaimCheck,
    check_citations,
    find_tokens,
    split_context,
)
from cookrag.generation.context import render_recipe


def context_of(*blocks: tuple[str, str]) -> str:
    return "\n\n---\n\n".join(
        f"【{name}】(meat, 相关度 0.710)\n\n{body}" for name, body in blocks
    )


@pytest.mark.parametrize(("text", "expected"), [
    ("排骨 300 g", ["300g"]),
    ("排骨 300克", ["300g"]),
    ("淡奶油 100 毫升", ["100ml"]),
    ("淡奶油 100ml", ["100ml"]),
    ("烤 180℃", ["180°c"]),
    ("烤 180 度", ["180°c"]),
    ("蒸 8 分钟", ["8min"]),
    ("1 汤匙", ["1勺"]),
    ("1 小勺", ["1小勺"]),
    ("３００ｇ", ["300g"]),
])
def test_find_tokens_normalizes_units(text, expected):
    assert find_tokens(text) == expected


def test_bare_numbers_and_chinese_numerals_not_extracted():
    # 有序编号、次数、中文数词都不应抽成断言
    assert find_tokens("1. 切丁\n2. 下锅，翻炒 3 次") == []
    assert find_tokens("三杯鸡") == []


def test_latex_math_delimiters_do_not_hide_claims():
    # 原文「$\pm 5$ 分钟」与回答「±5 分钟」应归一成同一断言
    context = context_of(("戚风蛋糕", "一般不超过 $\\pm 5$ 分钟"))
    assert check_citations("一般不超过 ±5 分钟", context) == [
        ClaimCheck(token="5min", matched=("戚风蛋糕",)),
    ]


def test_supported_claim_records_recipe_name():
    context = context_of(("糖醋排骨", "## 原料\n- 排骨 300 g"))
    assert check_citations("每份需要排骨 300克。", context) == [
        ClaimCheck(token="300g", matched=("糖醋排骨",)),
    ]


def test_fabricated_claim_is_unsupported():
    context = context_of(("糖醋排骨", "## 原料\n- 排骨 300 g"))
    checks = check_citations("每份需要排骨 500 g。", context)
    assert checks == [ClaimCheck(token="500g", matched=())]
    assert checks[0].ok is False


def test_substring_is_not_a_match():
    context = context_of(("某菜", "## 原料\n- 排骨 1300 g"))
    assert check_citations("需要 300 g", context)[0].matched == ()


def test_cross_recipe_records_all_matches():
    context = context_of(
        ("宫保鸡丁", "## 原料\n- 鸡腿肉 300 g"),
        ("糖醋排骨", "## 原料\n- 排骨 300 g"),
    )
    assert check_citations("需要 300 g 排骨", context)[0].matched == (
        "宫保鸡丁", "糖醋排骨",
    )


def test_duplicate_claims_are_deduped():
    context = context_of(("糖醋排骨", "## 原料\n- 排骨 300 g"))
    assert len(check_citations("排骨 300 g，也就是 300克", context)) == 1


def test_answer_without_numbers_returns_empty():
    context = context_of(("糖醋排骨", "## 步骤\n1. 焯水"))
    assert check_citations("先焯水再炖。", context) == []


def test_split_context_keeps_truncation_notice_in_last_block():
    context = context_of(
        ("糖醋排骨", "## 原料\n排骨 300 g"),
        ("鱼香肉丝", "## 原料\n猪肉 200 g"),
    )
    context += "\n\n【注意】以下菜谱内容因长度限制被截断：糖醋排骨。"
    blocks = split_context(context)
    assert [name for name, _ in blocks] == ["糖醋排骨", "鱼香肉丝"]
    assert "【注意】" in blocks[-1][1]
    assert "【注意】" not in blocks[0][1]


def test_real_render_recipe_context_round_trip():
    chunks = [
        {"seq": 1, "section": "ingredients", "heading": "必需原料",
         "text": "- 排骨 300 g\n- 醋 2 勺", "optional": 0},
        {"seq": 2, "section": "steps", "heading": "操作",
         "text": "1. 焯水", "optional": 0},
    ]
    context, cut = render_recipe("糖醋排骨", "(meat, 相关度 0.873)", chunks, 3000)
    assert cut is False
    assert check_citations("一份用排骨 300 克、醋 2勺。", context) == [
        ClaimCheck("300g", ("糖醋排骨",)),
        ClaimCheck("2勺", ("糖醋排骨",)),
    ]
