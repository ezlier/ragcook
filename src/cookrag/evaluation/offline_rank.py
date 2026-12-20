"""离线融合实验台。

只消费 `dump_candidates.py` 落盘的候选池（chunk 级 similarity + rank），
不加载 bge-m3、不查 Chroma。一次配置评估是毫秒级，因此可以放心做网格搜索。

目的不是「跑出一个更高的分」，而是让每次改动都满足两个条件：
1. 能复现 baseline（`agg="max"` + `policy="single"` 时与 `run_eval.py` 同口径）；
2. 差异可归因（同一批候选，只有融合或拒答逻辑在变）。
"""

from __future__ import annotations

import itertools
from collections import Counter, defaultdict

from cookrag.evaluation.attribution import chunk_from_record
from cookrag.evaluation.metrics import aggregate, evaluate_case
from cookrag.evaluation.policy import AbstainPolicy, Knowledge, decide
from cookrag.retrieval.fusion import collapse_by_recipe, dedupe_by_chunk_id
from cookrag.schemas.retrieval import RetrievalConfig


def rank_recipes(query: dict, cfg: RetrievalConfig, use_boost: bool = True) -> list:
    chunks = dedupe_by_chunk_id([chunk_from_record(r) for r in query["chunks"]])
    boosted = set(query.get("name_ids") or []) if use_boost else set()

    return collapse_by_recipe(chunks, cfg, boosted, query.get("rerank_scores"))


def rank_query(query: dict, cfg: RetrievalConfig, use_boost: bool = True) -> list[str]:
    return [hit.recipe_id for hit in rank_recipes(query, cfg, use_boost)]


def evaluate(
    queries: list[dict],
    cfg: RetrievalConfig,
    use_boost: bool = True,
    policy: AbstainPolicy | None = None,
    knowledge: Knowledge | None = None,
) -> list[dict]:
    """按给定融合配置与拒答判据评估。

    `policy=None` 等价于 `single`（有菜谱穿过 `min_similarity` 就作答），
    与历史口径一致。
    """

    active = policy or AbstainPolicy(kind="single")
    knowledge = knowledge or Knowledge()
    gate = active.gate(cfg.min_similarity)
    ranking_cfg = (
        cfg if gate == cfg.min_similarity
        else cfg.model_copy(update={"min_similarity": gate})
    )

    rows = []

    for query in queries:
        recipes = rank_recipes(query, ranking_cfg, use_boost)
        decision = decide(query, recipes, active, knowledge)
        retrieved = [hit.recipe_id for hit in recipes] if decision.answered else []
        relevant = set(query["relevant"])

        row = {
            "id": query["id"],
            "type": query["type"],
            "retrieved": retrieved,
            "decision": decision.reason,
            "top_score": decision.top_score,
            "metrics": None,
            "no_answer_hit": None,
        }

        if not relevant:
            row["no_answer_hit"] = 1.0 if not retrieved else 0.0
        else:
            row["metrics"] = evaluate_case(relevant, retrieved, cfg.top_k)

        rows.append(row)

    return rows


def summarize(rows: list[dict]) -> dict:
    answerable = [row for row in rows if row["metrics"]]
    no_answer = [row for row in rows if row["no_answer_hit"] is not None]

    summary = aggregate([row["metrics"] for row in answerable])
    summary["no_answer_acc"] = (
        sum(row["no_answer_hit"] for row in no_answer) / len(no_answer)
        if no_answer else 0.0
    )
    summary["unique@k"] = (
        sum(len(row["retrieved"]) for row in answerable) / len(answerable)
        if answerable else 0.0
    )
    summary["n_answerable"] = len(answerable)
    summary["n_no_answer"] = len(no_answer)

    return summary


def summarize_by_type(rows: list[dict]) -> dict[str, dict]:
    buckets: dict[str, list[dict]] = defaultdict(list)

    for row in rows:
        buckets[row["type"]].append(row)

    return {query_type: summarize(items) for query_type, items in sorted(buckets.items())}


def reason_counts(rows: list[dict]) -> dict[str, int]:
    """拒答原因分布：看策略「因为什么」不答，比只看准确率有用。"""

    return dict(Counter(row["decision"] for row in rows))


def answered_but_wrong(rows: list[dict]) -> list[dict]:
    """no_answer 用例中仍然作答的（真正的泄漏）。"""

    return [
        row
        for row in rows
        if row["no_answer_hit"] is not None and row["no_answer_hit"] == 0.0
    ]


def refused_answerable(rows: list[dict]) -> list[dict]:
    """可答用例中被拒答的（判据的代价）。"""

    return [row for row in rows if row["metrics"] is not None and not row["retrieved"]]


def config_grid(
    base: RetrievalConfig,
    aggs: list[str],
    w_means: list[float],
    w_secs: list[float],
    thresholds: list[float],
) -> list[RetrievalConfig]:
    """生成配置网格，`agg="max"` 时忽略权重，避免重复评估同一组参数。"""

    configs = []
    seen = set()

    for agg, w_mean, w_sec, threshold in itertools.product(aggs, w_means, w_secs, thresholds):
        # 归一化：max 不吃权重；max_support 不吃章节权重；
        # max_support_sec 在 w_sec=0 时与 max_support 等价 —— 都跳过，避免同一组参数算两遍
        if agg == "max":
            if w_mean or w_sec:
                continue
        elif agg == "max_support":
            w_sec = 0.0
        elif agg == "max_support_sec" and not w_sec:
            continue

        key = (agg, w_mean, w_sec, threshold)
        if key in seen:
            continue
        seen.add(key)

        configs.append(base.model_copy(update={
            "agg": agg,
            "w_mean": w_mean,
            "w_sec": w_sec,
            "min_similarity": threshold,
        }))

    return configs


def describe(cfg: RetrievalConfig) -> str:
    if cfg.agg == "max":
        params = "max"
    elif cfg.agg == "max_support":
        params = f"support(w={cfg.w_mean:g})"
    else:
        params = f"{cfg.agg}(w={cfg.w_mean:g},sec={cfg.w_sec:g})"

    return f"{params}@{cfg.min_similarity:.2f}"
