import re
from collections import defaultdict

import unicodedata

_SUFFIXES = ("怎么做", "如何做", "的做法", "做法", "怎么制作",
             "需要什么材料", "需要哪些材料", "要多少", "用什么")

def normalize_query(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower().strip()
    text = re.sub(r"[\s，。！？、,.!?：:；;\"'“”‘’（）()]+", "", text)
    for s in sorted(_SUFFIXES, key=len, reverse=True):
        if text.endswith(s):
            text = text[:-len(s)]
    return text

class RecipeNameIndex:
    def __init__(self, metadatas):
        self.ids_by_name = defaultdict(set)
        for m in metadatas or []:
            if not isinstance(m, dict):
                continue

            name = m.get("recipe_name")
            rid = m.get("recipe_id")
            if not isinstance(name, str) or not isinstance(rid, str):
                continue

            name = normalize_query(name)
            if name:
                self.ids_by_name[name].add(rid)
        self.names = sorted(self.ids_by_name, key=len, reverse=True)

    def match(self, query: str):
        for name in self.names:          # 最长匹配优先
            if len(name) >= 2 and name in query:
                return name, self.ids_by_name[name]
        return None, set()

    @staticmethod
    def is_name_query(query: str, name: str) -> bool:
        if len(query) - len(name) > 8:
            return False
        return not any(w in query for w in ("推荐", "有什么", "可以做什么", "适合", "哪些菜"))
