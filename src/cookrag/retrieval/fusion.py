from collections import defaultdict

from cookrag.schemas.retrieval import RecipeHit


def collapse_by_recipe(chunks, cfg, boosted_ids=frozenset()):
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

        recipes.append(RecipeHit(
            recipe_id=rid, recipe_name=best.recipe_name,
            category=best.category, source_path=best.source_path,
            score=best.similarity + (cfg.name_boost if rid in boosted_ids else 0.0),
            name_matched=rid in boosted_ids,
            matched_chunks=items[:cfg.max_chunks_per_recipe],
        ))

    recipes.sort(key=lambda r: (-r.score, -len(r.matched_chunks), r.recipe_name))
    return recipes[:cfg.top_k]


def dedupe_by_chunk_id(chunks):
    seen, out = set(), []
    for c in chunks:
        if c.chunk_id not in seen:
            seen.add(c.chunk_id)
            out.append(c)
    return out
