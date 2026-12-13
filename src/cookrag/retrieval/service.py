import time

from cookrag.evaluation.policy import AbstainPolicy, Knowledge, decide
from cookrag.retrieval.fusion import collapse_by_recipe, dedupe_by_chunk_id
from cookrag.retrieval.knowledge import load_knowledge
from cookrag.retrieval.query import RecipeNameIndex, normalize_query
from cookrag.schemas.retrieval import RetrievalConfig, RetrievalDebug, RetrievalResult


class RetrievalService:
    """检索 + 拒答。

    两件事必须分开：
    - **召回门槛**决定哪些菜谱进入候选（`min_similarity`，菜名命中可绕过）；
    - **拒答判据**决定候选里到底要不要作答（`policy.decide`）。

    默认 `abstain_policy="single"` 时两者等价，行为与历史逐位一致。
    """

    def __init__(self, retriever, store, config=None, knowledge: Knowledge | None = None):
        self.retriever, self.store = retriever, store
        self.config = config or RetrievalConfig()
        self._name_index = None
        self._knowledge = knowledge
        self.policy = AbstainPolicy(
            kind=self.config.abstain_policy,
            recall_similarity=self.config.abstain_recall_similarity,
            accept_similarity=self.config.abstain_accept_similarity,
            name_coverage=self.config.abstain_name_coverage,
            min_ingredient_hits=self.config.abstain_min_ingredient_hits,
        )

    @property
    def name_index(self):
        if self._name_index is None:
            self._name_index = RecipeNameIndex(self.store.list_recipe_metadata())
        return self._name_index

    @property
    def knowledge(self) -> Knowledge:
        if self._knowledge is None:
            self._knowledge = (
                load_knowledge() if self.policy.needs_knowledge else Knowledge()
            )
        return self._knowledge

    def search_raw(self, query, k):
        return self.retriever.retrieve(query, n_results=k)

    def search(self, query, top_k=None):
        start = time.perf_counter()
        cfg = self.config.model_copy(update={"top_k": top_k}) if top_k else self.config
        norm = normalize_query(query)
        name, ids = self.name_index.match(norm)
        boosted = set(ids) if name and RecipeNameIndex.is_name_query(norm, name) else set()

        # 需要看低分区的判据（dual / evidence）在这里拿到更低的召回门槛
        gate = self.policy.gate(cfg.min_similarity)
        ranking_cfg = (
            cfg if gate == cfg.min_similarity
            else cfg.model_copy(update={"min_similarity": gate})
        )

        raw = dedupe_by_chunk_id(self.search_raw(query, cfg.candidate_k))
        candidates = collapse_by_recipe(raw, ranking_cfg, boosted)

        decision = decide(
            {"id": None, "type": None, "normalized": norm, "relevant": []},
            candidates,
            self.policy,
            self.knowledge,
        )
        recipes = candidates if decision.answered else []

        notes = []
        if not raw:
            notes.append("empty_index")
        elif not candidates:
            notes.append("below_threshold")
        elif not decision.answered:
            notes.append(f"abstained:{decision.reason}")

        return RetrievalResult(
            query=query, recipes=recipes,
            debug=RetrievalDebug(
                normalized_query=norm, matched_name=name, boosted=bool(boosted),
                candidates=len(raw), kept=len(recipes),
                threshold=gate,
                latency_ms=(time.perf_counter() - start) * 1000,
                notes=notes,
                policy=self.policy.kind,
                abstain_reason=None if decision.answered else decision.reason,
            ),
        )
