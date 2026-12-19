import re
import unicodedata
from dataclasses import dataclass

UNIT_ALIASES = [
    ("分钟", "min"), ("小时", "h"), ("千克", "kg"), ("公斤", "kg"),
    ("毫升", "ml"), ("汤匙", "勺"), ("大勺", "勺"), ("小勺", "小勺"),
    ("茶匙", "小勺"), ("克", "g"), ("升", "l"), ("度", "°c"), ("℃", "°c"),
    ("个", "个"), ("只", "个"), ("颗", "个"), ("粒", "个"), ("根", "根"),
    ("片", "片"), ("瓣", "瓣"), ("段", "段"), ("块", "块"), ("条", "条"),
    ("把", "把"), ("勺", "勺"), ("碗", "碗"), ("杯", "杯"), ("斤", "斤"),
    ("kg", "kg"), ("ml", "ml"), ("min", "min"), ("g", "g"), ("l", "l"),
    ("h", "h"), ("°c", "°c"),
]
UNIT_ALIASES.sort(key=lambda pair: len(pair[0]), reverse=True)
UNIT_CANON = {alias.lower(): canon for alias, canon in UNIT_ALIASES}
_UNITS = "|".join(re.escape(alias) for alias, _ in UNIT_ALIASES)
_CLAIM_RE = re.compile(rf"(\d+(?:\.\d+)?)\s*({_UNITS})", re.IGNORECASE)


def find_tokens(text: str) -> list[str]:
    # 菜谱原文偶有 LaTeX（如 $\pm 5$ 分钟），去掉 $ 让数字与单位相邻
    normalized = unicodedata.normalize("NFKC", text).replace("$", "")
    return [
        f"{number}{UNIT_CANON[unit.lower()]}"
        for number, unit in _CLAIM_RE.findall(normalized)
    ]


def split_context(context: str) -> list[tuple[str, str]]:
    blocks = []
    for block in context.split("\n\n---\n\n"):
        if not block.startswith("【"):
            continue
        head, sep, body = block[1:].partition("】")
        if sep:
            blocks.append((head, body))
    return blocks


@dataclass(frozen=True)
class ClaimCheck:
    token: str
    matched: tuple[str, ...]   # 命中的菜名；空元组表示未命中/编造

    @property
    def ok(self) -> bool:
        return bool(self.matched)


def check_citations(answer_text: str, context: str) -> list[ClaimCheck]:
    evidence = [(name, set(find_tokens(body))) for name, body in split_context(context)]
    checks, seen = [], set()
    for token in find_tokens(answer_text):
        if token in seen:
            continue
        seen.add(token)
        matched = tuple(name for name, tokens in evidence if token in tokens)
        checks.append(ClaimCheck(token=token, matched=matched))
    return checks
