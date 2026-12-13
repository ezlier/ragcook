"""检索指标。

从 `tests/evaluation/evaluator.py` 迁入 `src`：离线实验台（`offline_rank.py`）
不应该反向依赖 `tests/` 包，否则脚本与指标会形成循环依赖。
`tests/evaluation/evaluator.py` 保留为转发模块，历史 import 不受影响。
"""

import math


def ndcg_at_k(
    relevant: set[str],
    retrieved: list[str],
    k: int = 5,
) -> float:
    """二值相关性的 nDCG@k。"""

    retrieved = retrieved[:k]

    dcg = sum(
        1.0 / math.log2(rank + 2)
        for rank, recipe_id in enumerate(retrieved)
        if recipe_id in relevant
    )

    ideal_hits = min(len(relevant), k)
    idcg = sum(
        1.0 / math.log2(rank + 2)
        for rank in range(ideal_hits)
    )

    return dcg / idcg if idcg else 0.0


def evaluate_case(
    relevant: set[str],
    retrieved: list[str],
    k: int = 5,
) -> dict:
    """对单条查询做 Recipe 级别评估。

    `retrieved` 必须是已按 recipe_id 去重的排序结果。
    """

    retrieved = retrieved[:k]

    hits = [recipe_id for recipe_id in retrieved if recipe_id in relevant]

    precision = len(hits) / k if k else 0
    recall = len(hits) / len(relevant) if relevant else 0

    reciprocal_rank = 0
    for rank, recipe_id in enumerate(retrieved, 1):
        if recipe_id in relevant:
            reciprocal_rank = 1 / rank
            break

    return {
        "precision@k": precision,
        "recall@k": recall,
        "mrr": reciprocal_rank,
        "hit@k": 1 if hits else 0,
        "ndcg@k": ndcg_at_k(relevant, retrieved, k),
    }


def aggregate(metrics: list[dict]) -> dict:
    """对多条查询的指标取平均。"""

    if not metrics:
        return {}

    return {
        key: sum(item[key] for item in metrics) / len(metrics)
        for key in metrics[0]
    }


def evaluate_dataset(dataset, retrieval_results, k=5):
    """计算整个测试集的平均指标。"""

    metrics = []

    for item, retrieved in zip(dataset, retrieval_results, strict=False):
        relevant = set(
            item.get("relevant_ids")
            or item.get("relevant_recipes")
            or []
        )
        metrics.append(evaluate_case(relevant, retrieved, k))

    return aggregate(metrics)
