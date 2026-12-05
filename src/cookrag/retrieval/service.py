import time

from cookrag.retrieval.fusion import collapse_by_recipe, dedupe_by_chunk_id
from cookrag.retrieval.query import RecipeNameIndex, normalize_query
from cookrag.schemas.retrieval import RetrievalConfig, RetrievalDebug, RetrievalResult


class RetrievalService:
    def __init__(self, retriever, store, config=None):
        self.retriever, self.store = retriever, store
        self.config = config or RetrievalConfig()
        self._name_index = None

    @property
    def name_index(self):
        if self._name_index is None:
            self._name_index = RecipeNameIndex(self.store.list_recipe_metadata())
        return self._name_index

    def search_raw(self, query, k):
        return self.retriever.retrieve(query, n_results=k)

    def search(self, query, top_k=None):
        start = time.perf_counter()
        cfg = self.config.model_copy(update={"top_k": top_k}) if top_k else self.config
        norm = normalize_query(query)
        name, ids = self.name_index.match(norm)
        boosted = set(ids) if name and RecipeNameIndex.is_name_query(norm, name) else set()

        raw = dedupe_by_chunk_id(self.search_raw(query, cfg.candidate_k))
        recipes = collapse_by_recipe(raw, cfg, boosted)

        notes = []
        if not raw:
            notes.append("empty_index")
        elif not recipes:
            notes.append("below_threshold")

        return RetrievalResult(
            query=query, recipes=recipes,
            debug=RetrievalDebug(
                normalized_query=norm, matched_name=name, boosted=bool(boosted),
                candidates=len(raw), kept=len(recipes),
                threshold=cfg.min_similarity,
                latency_ms=(time.perf_counter() - start) * 1000,
                notes=notes,
            ),
        )
