from dataclasses import dataclass


@dataclass(frozen=True)
class RecipeUnit:
    recipe_id: str
    text: str


def candidate_units(chunks: list[dict]) -> list[RecipeUnit]:

    best: dict[str, dict] = {}
    for chunk in chunks:
        rid = chunk["recipe_id"]
        prev = best.get(rid)
        if prev is None or (
                (-chunk["similarity"], chunk["chunk_id"])
                < (-prev["similarity"], prev["chunk_id"])
        ):
            best[rid] = chunk

    return [RecipeUnit(rid, best[rid].get("text", "")) for rid in sorted(best)]


def build_pairs(question: str, units: list[RecipeUnit]) -> list[list[str]]:
    return [[question, unit.text] for unit in units]


def score_map(units: list[RecipeUnit], scores: list[float]) -> dict[str, float]:
    if len(units) != len(scores):
        raise ValueError("units and scores must have the same length")
    return {unit.recipe_id: float(score) for unit, score in zip(units, scores, strict=True)}


class RecipeReranker:
    def __init__(self, model_id: str):
        from FlagEmbedding import FlagReranker
        self._model = FlagReranker(model_id, use_fp16=False)

    def score(self, question: str, units: list[RecipeUnit]) -> list[float]:
        raw = self._model.compute_score(build_pairs(question, units), normalize=True)
        if isinstance(raw, (int, float)):
            raw = [raw]
        return [float(score) for score in raw]
