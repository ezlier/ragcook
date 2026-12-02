
def evaluate_case(
    relevant: set[str],
    retrieved: list[str],
    k: int = 5,
):
    """
    对单条查询进行 Recipe 级别评估。

    retrieved 是已经按照 recipe_id 去重的排序结果。
    """

    # 只评估 Top-K
    retrieved = retrieved[:k]

    hits = [
        recipe_id
        for recipe_id in retrieved
        if recipe_id in relevant
    ]

    precision = len(hits) / k if k else 0

    recall = (
        len(hits) / len(relevant)
        if relevant else 0
    )

    reciprocal_rank = 0

    for rank, recipe_id in enumerate(retrieved, 1):
        if recipe_id in relevant:
            reciprocal_rank = 1 / rank
            break

    hit_rate = 1 if hits else 0

    return {
        "precision@k": precision,
        "recall@k": recall,
        "mrr": reciprocal_rank,
        "hit@k": hit_rate,
    }


def evaluate_dataset(dataset, retrieval_results, k=5):
    """计算整个测试集的平均指标。"""

    metrics = []

    for item, retrieved in zip(
        dataset,
        retrieval_results,
    ):
        result = evaluate_case(
            relevant=set(item["relevant_recipes"]),
            retrieved=retrieved,
            k=k,
        )

        metrics.append(result)

    if not metrics:
        return {}

    return {
        key: sum(x[key] for x in metrics) / len(metrics)
        for key in metrics[0]
    }
