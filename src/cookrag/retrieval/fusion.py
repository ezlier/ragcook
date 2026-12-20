"""菜谱级折叠与打分。

不变量（后续改动不要破坏）：
- **门槛**只看 `best.similarity`（单个菜谱里最相似的那个 chunk），
  聚合分可能大于 1，绝不能拿去和 `min_similarity` 比较；
- **排序**可以用聚合分，但 `agg="max"` 时必须与历史行为逐位一致，
  这样实验组与 baseline 的差异才只来自聚合策略本身。
"""

from collections import defaultdict

from cookrag.schemas.retrieval import RecipeHit

# 章节可信度：原料与步骤是「能不能做出来」的硬证据，概览与技巧是软描述
SECTION_BONUS = {
    "ingredients": 1.0,
    "steps": 1.0,
    "calculation": 0.5,
    "overview": 0.0,
    "tips": 0.0,
}


def _aggregate(items, cfg):
    """菜谱分：`max` 为基线，其余策略只对「额外证据」加分。

    注意不要写成 `max + w * mean(top3)`：单 chunk 菜谱的 mean 恰好等于 max，
    等价于整体乘以 `(1+w)`，排序几乎不变，实验会得到「没有任何效果」的假象。
    这里只聚合 best 之外的支撑 chunk，单 chunk 菜谱加分为 0。
    """

    base = items[0].similarity

    if cfg.agg == "max":
        return base

    support = [chunk.similarity for chunk in items[1:3]]
    score = base + (cfg.w_mean * (sum(support) / len(support)) if support else 0.0)

    if cfg.agg == "max_support_sec":
        score += cfg.w_sec * SECTION_BONUS.get(items[0].section, 0.0)

    return score


def collapse_by_recipe(chunks, cfg, boosted_ids=frozenset(), rerank_scores=None):
    if rerank_scores is not None and cfg.agg != "max":
        raise ValueError("rerank 实验只支持 agg='max'（聚合已判定不采纳）")

    groups = defaultdict(list)
    for c in chunks:
        groups[c.recipe_id].append(c)

    recipes = []
    for rid, items in groups.items():
        items.sort(key=lambda c: (-c.similarity, c.chunk_id))
        best = items[0]

        # 菜名精确命中时绕过阈值
        if best.similarity < cfg.min_similarity and rid not in boosted_ids:
            continue

        if rerank_scores is None:
            score = _aggregate(items, cfg)
        else:
            if rid not in rerank_scores:
                raise KeyError(f"rerank_scores 缺少菜谱 {rid}")
            score = float(rerank_scores[rid])
        score += cfg.name_boost if rid in boosted_ids else 0.0

        recipes.append(RecipeHit(
            recipe_id=rid, recipe_name=best.recipe_name,
            category=best.category, source_path=best.source_path,
            score=score,
            name_matched=rid in boosted_ids,
            matched_chunks=items[:cfg.max_chunks_per_recipe],
        ))

    recipes.sort(key=lambda r: (-r.score, -r.matched_chunks[0].similarity, r.recipe_name))
    return recipes[:cfg.top_k]


def dedupe_by_chunk_id(chunks):
    seen, out = set(), []
    for c in chunks:
        if c.chunk_id not in seen:
            seen.add(c.chunk_id)
            out.append(c)
    return out
