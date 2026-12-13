"""检索失败归因：把「答不对」拆成三类可执行的问题。

- `recall_miss`：候选池里根本没有相关菜谱 —— 只能靠关键词召回或 query 改写；
- `threshold_cut`：池里有，但 best_similarity 低于阈值 —— 门槛问题；
- `rank_6_10` / `rank_gt_10`：过了门槛、排在 Top-K 之外 —— 排序问题，聚合才对症；
- `hit`：Top-K 内命中。

本模块只吃 `dump_candidates.py` 落盘的纯 dict 记录，不 import Chroma、
不 import 向量模型，因此可以在没有 GPU、不重建索引的前提下反复重放。
"""

from __future__ import annotations

from collections import defaultdict

from cookrag.retrieval.fusion import collapse_by_recipe
from cookrag.schemas.retrieval import ChunkHit, RetrievalConfig

# 报告里固定的展示顺序，避免每次跑出来列的顺序都在变
CATEGORIES = (
    "hit",
    "rank_6_10",
    "rank_gt_10",
    "threshold_cut",
    "recall_miss",
)
NO_ANSWER_CATEGORIES = ("no_answer_ok", "no_answer_leak")


def chunk_from_record(record: dict) -> ChunkHit:
    """把落盘记录还原成 `ChunkHit`，让归因与线上检索走同一套折叠逻辑。"""

    similarity = float(record["similarity"])

    return ChunkHit(
        chunk_id=record["chunk_id"],
        recipe_id=record["recipe_id"],
        recipe_name=record.get("recipe_name", ""),
        category=record.get("category", ""),
        section=record.get("section", ""),
        section_title=record.get("section_title", ""),
        source_path=record.get("source_path", ""),
        text=record.get("text", ""),
        distance=record.get("distance", 1.0 - similarity),
        similarity=similarity,
    )


def rank_recipes(chunks, cfg: RetrievalConfig, boosted_ids=frozenset()) -> list[str]:
    """在完整候选池上折叠，保留全部名次（不截断到 top_k）。

    归因必须看到 Top-K 之外的排名，否则「第 7 名」和「根本没进池」
    会被压成同一个结论。
    """

    if not chunks:
        return []

    full_cfg = cfg.model_copy(update={"top_k": len(chunks) + 1})
    return [hit.recipe_id for hit in collapse_by_recipe(chunks, full_cfg, boosted_ids)]


def classify(
    records: list[dict],
    relevant: set[str],
    cfg: RetrievalConfig,
    boosted_ids=frozenset(),
) -> dict:
    """对单条 query 判定失败类型。

    `relevant` 为空表示 no_answer 用例：期望没有任何菜谱穿过阈值。
    """

    chunks = [chunk_from_record(record) for record in records]
    boosted = set(boosted_ids)
    ranked = rank_recipes(chunks, cfg, boosted)
    pool = {chunk.recipe_id for chunk in chunks}

    if not relevant:
        return {
            "category": "no_answer_ok" if not ranked else "no_answer_leak",
            "rank": None,
            "best_relevant_similarity": None,
            "pool_size": len(pool),
            "relevant_size": 0,
            "relevant_chunk_count": 0,
            "survivors": len(ranked),
        }

    present = relevant & pool
    if not present:
        return {
            "category": "recall_miss",
            "rank": None,
            "best_relevant_similarity": None,
            "pool_size": len(pool),
            "relevant_size": len(relevant),
            "relevant_chunk_count": 0,
            "survivors": len(ranked),
        }

    best_by_recipe: dict[str, float] = {}
    for chunk in chunks:
        if chunk.recipe_id not in present:
            continue
        previous = best_by_recipe.get(chunk.recipe_id)
        if previous is None or chunk.similarity > previous:
            best_by_recipe[chunk.recipe_id] = chunk.similarity

    # 门槛按「单个菜谱的 best_similarity」判定，菜名命中可绕过 —— 与 fusion 保持一致
    survivors = {
        recipe_id
        for recipe_id, similarity in best_by_recipe.items()
        if similarity >= cfg.min_similarity or recipe_id in boosted
    }

    rank = None
    if survivors:
        positions = [
            index + 1 for index, recipe_id in enumerate(ranked) if recipe_id in survivors
        ]
        rank = min(positions) if positions else None

    if rank is None:
        category = "threshold_cut"
    elif rank <= cfg.top_k:
        category = "hit"
    elif rank <= 10:
        category = "rank_6_10"
    else:
        category = "rank_gt_10"

    return {
        "category": category,
        "rank": rank,
        "best_relevant_similarity": max(best_by_recipe.values()),
        "pool_size": len(pool),
        "relevant_size": len(relevant),
        "relevant_chunk_count": sum(
            1 for chunk in chunks if chunk.recipe_id in present
        ),
        "survivors": len(ranked),
    }


def summarize(rows: list[dict]) -> dict:
    overall: dict[str, int] = defaultdict(int)
    by_type: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for row in rows:
        overall[row["category"]] += 1
        by_type[row["type"]][row["category"]] += 1
        by_type[row["type"]]["total"] += 1

    return {
        "n": len(rows),
        "overall": dict(overall),
        "by_type": {query_type: dict(counts) for query_type, counts in by_type.items()},
    }


def _category_order(category: str) -> int:
    if category in CATEGORIES:
        return CATEGORIES.index(category)
    if category in NO_ANSWER_CATEGORIES:
        return NO_ANSWER_CATEGORIES.index(category)
    return len(CATEGORIES)


def render_report(rows: list[dict], summary: dict | None = None) -> str:
    """输出可直接贴进 PROGRESS 的失败归因表。"""

    summary = summary or summarize(rows)
    lines = [
        "",
        "检索失败归因（candidate_k 内，按菜谱折叠后）",
        "-" * 96,
        f"{'id':<17}{'type':<16}{'category':<16}{'best_sim':>9}{'rank':>6}{'pool':>6}  question",
    ]

    for row in rows:
        best = row["best_relevant_similarity"]
        rank = row["rank"]
        lines.append(
            f"{row['id']:<17}{row['type']:<16}{row['category']:<16}"
            f"{(f'{best:.3f}' if best is not None else '-'):>9}"
            f"{(str(rank) if rank is not None else '-'):>6}"
            f"{row['pool_size']:>6}  {row['question']}"
        )

    lines.append("-" * 96)

    for query_type, counts in summary["by_type"].items():
        parts = " ".join(
            f"{category}={count}"
            for category, count in sorted(
                counts.items(), key=lambda item: _category_order(item[0])
            )
            if category != "total"
        )
        lines.append(f"{query_type:<18} N={counts['total']:<3} {parts}")

    lines.append(
        "overall            N={} {}".format(
            summary["n"],
            " ".join(
                f"{category}={count}"
                for category, count in sorted(
                    summary["overall"].items(), key=lambda item: _category_order(item[0])
                )
            ),
        )
    )

    recall_miss = [row for row in rows if row["category"] == "recall_miss"]
    if recall_miss:
        lines.append("")
        lines.append(f"召回失败（{len(recall_miss)} 条，聚合与调阈值都无效）：")
        for row in recall_miss:
            lines.append(f"  - {row['id']}: {row['question']}")

    rank_fail = [row for row in rows if row["category"] in {"rank_6_10", "rank_gt_10"}]
    if rank_fail:
        lines.append("")
        lines.append(f"排序失败（{len(rank_fail)} 条，多 chunk 聚合对症）：")
        for row in rank_fail:
            # 相关 chunk 越多、best 越接近 Top-K 边界，聚合能救回的概率越高
            lines.append(
                f"  - {row['id']}: 名次 {row['rank']}、相关 chunk "
                f"{row.get('relevant_chunk_count', 0)} 个、best "
                f"{row['best_relevant_similarity']:.3f} / {row['question']}"
            )

    threshold_cut = [row for row in rows if row["category"] == "threshold_cut"]
    if threshold_cut:
        lines.append("")
        lines.append(f"阈值切掉（{len(threshold_cut)} 条，缺的是门槛不是排序）：")
        for row in threshold_cut:
            lines.append(
                f"  - {row['id']}: best {row['best_relevant_similarity']:.3f}"
                f"（低于阈值）、相关 chunk {row.get('relevant_chunk_count', 0)} 个"
                f" / {row['question']}"
            )

    return "\n".join(lines)
