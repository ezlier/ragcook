"""评测集的分层切分与交叉验证折叠。

两条约束：

1. **按 type 分层**：45 条里 semantic 10、no_answer 5、quantity 2，
   纯随机切分很容易把某个类型整块切到一边，导致 dev/test 分布不可比；
2. **必须可复现**：种子与切分结果一旦确定就写入文件、不再随机。
   调参只认 dev，test 只在策略定稿时跑一次，否则就是在同一批样本上反复过拟合。
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

DEFAULT_SEED = 20261212


def _group_by_type(items: list[dict]) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = defaultdict(list)

    for item in items:
        groups[item.get("type", "unknown")].append(item)

    return groups


def stratified_split(
    items: list[dict],
    dev_ratio: float = 2 / 3,
    seed: int = DEFAULT_SEED,
) -> tuple[list[dict], list[dict]]:
    """按 type 分层抽 dev / test，返回仍保持原始顺序的两份数据。"""

    groups = _group_by_type(items)
    rng = random.Random(seed)
    dev_ids: set[str] = set()
    test_ids: set[str] = set()

    for query_type in sorted(groups):
        group = sorted(groups[query_type], key=lambda item: str(item.get("id")))
        shuffled = group[:]
        rng.shuffle(shuffled)

        size = len(shuffled)
        dev_size = max(1, int(round(size * dev_ratio))) if size >= 2 else size
        dev_size = min(dev_size, size - 1) if size >= 2 else size

        for index, item in enumerate(shuffled):
            target = dev_ids if index < dev_size else test_ids
            target.add(str(item.get("id")))

    dev = [item for item in items if str(item.get("id")) in dev_ids]
    test = [item for item in items if str(item.get("id")) in test_ids]

    return dev, test


def assign_folds(
    items: list[dict],
    folds: int = 5,
    seed: int = DEFAULT_SEED,
) -> dict[str, int]:
    """分层 K 折：每个 type 内部打散后轮流分配，返回 id → fold(0..k-1)。"""

    if folds < 2:
        raise ValueError("folds 必须 >= 2")

    groups = _group_by_type(items)
    rng = random.Random(seed)
    assignments: dict[str, int] = {}
    cursor = 0

    for query_type in sorted(groups):
        group = sorted(groups[query_type], key=lambda item: str(item.get("id")))
        rng.shuffle(group)

        for offset, item in enumerate(group):
            assignments[str(item.get("id"))] = (cursor + offset) % folds

        cursor += len(group)

    return assignments


def fold_members(assignments: dict[str, int], fold: int) -> set[str]:
    return {query_id for query_id, index in assignments.items() if index == fold}


def load_split_ids(path: Path) -> set[str]:
    if not path.exists():
        raise FileNotFoundError(f"找不到切分文件：{path}，请先运行 scripts/split_dataset.py")

    data = json.loads(path.read_text(encoding="utf-8"))

    return {str(item.get("id")) for item in data}
