"""离线融合 / 拒答实验台 CLI。

只看 dump 候选池，不加载向量模型：

    python scripts/rank_lab.py                              # dev 上评估当前配置
    python scripts/rank_lab.py --folds 5                    # 分层 5 折，报 mean ± std
    python scripts/rank_lab.py --policy name_guard          # 拒答判据对比
    python scripts/rank_lab.py --policies single,dual,name_guard,hybrid,evidence --folds 5
    python scripts/rank_lab.py --agg max_support --w-mean 0.1 --folds 5
    python scripts/rank_lab.py --split test --policy name_guard   # 定稿后复核

判据：
- `agg=max + policy=single` 必须复现 baseline（Hit@5 0.900、无答案 0.40，全量 45 条时）；
- 策略只在 dev 上挑，`--split test` 只在定稿时跑一次。
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

for path in (SRC, ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from cookrag.evaluation.offline_rank import (
    answered_but_wrong,
    config_grid,
    describe,
    evaluate,
    reason_counts,
    refused_answerable,
    summarize,
    summarize_by_type,
)
from cookrag.evaluation.policy import AbstainPolicy, Knowledge
from cookrag.evaluation.splits import assign_folds, fold_members, load_split_ids
from cookrag.retrieval.query import normalize_query
from cookrag.schemas.retrieval import RetrievalConfig
from cookrag.storage.sqlite_store import DEFAULT_DB_PATH, SQLiteChunkStore

EVAL_DIR = ROOT / "tests" / "evaluation"
DEFAULT_DUMP_DIR = ROOT / "data" / "evaluation"
POLICY_KINDS = ("single", "dual", "evidence", "name_guard", "hybrid")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CookRAG 离线融合 / 拒答实验台")
    parser.add_argument("--dump", type=Path, default=None, help="默认取 data/evaluation 下最新的候选池")
    parser.add_argument("--split", choices=["all", "dev", "test"], default="dev")
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--min-similarity", type=float, default=None)
    parser.add_argument("--agg", default=None, help="max | max_support | max_support_sec")
    parser.add_argument("--w-mean", type=float, default=None)
    parser.add_argument("--w-sec", type=float, default=None)
    parser.add_argument("--no-boost", action="store_true", help="关闭菜名 boost")

    parser.add_argument("--policy", choices=POLICY_KINDS, default="single")
    parser.add_argument("--policies", default=None, help="逗号分隔，多策略对比")
    parser.add_argument("--recall-similarity", type=float, default=0.50)
    parser.add_argument("--accept-similarity", type=float, default=0.60)
    parser.add_argument("--name-coverage", type=float, default=0.60)
    parser.add_argument("--min-ingredient-hits", type=int, default=1)

    parser.add_argument("--folds", type=int, default=0, help=">1 时做分层交叉验证")
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--grid", action="store_true", help="网格搜索融合参数")
    parser.add_argument("--aggs", default="max,max_support,max_support_sec")
    parser.add_argument("--w-means", default="0,0.05,0.1,0.15")
    parser.add_argument("--w-secs", default="0,0.02")
    parser.add_argument("--min-similarities", default="0.50,0.55,0.60")
    parser.add_argument("--max-grid-rows", type=int, default=15)
    parser.add_argument("--json", type=Path, default=None, help="把结果另存为 JSON")
    parser.add_argument(
        "--rerank", type=Path, default=None, help="rerank 分数缓存（rerank_candidates.py 产物）"
    )

    return parser.parse_args()


def latest_dump() -> Path:
    candidates = sorted(DEFAULT_DUMP_DIR.glob("candidates_*.json"), key=lambda p: p.stat().st_mtime)
    if not candidates:
        raise SystemExit("data/evaluation 下没有候选池，请先运行 scripts/dump_candidates.py")

    return candidates[-1]


def float_list(raw: str) -> list[float]:
    return [float(value) for value in raw.split(",") if value.strip()]


def build_config(base: RetrievalConfig, args) -> RetrievalConfig:
    update = {}

    for field in ("top_k", "min_similarity", "agg", "w_mean", "w_sec"):
        value = getattr(args, field)
        if value is not None:
            update[field] = value

    return base.model_copy(update=update)


def build_policies(args) -> list[AbstainPolicy]:
    kinds = args.policies.split(",") if args.policies else [args.policy]
    policies = []

    for kind in (item.strip() for item in kinds):
        if kind not in POLICY_KINDS:
            raise SystemExit(f"未知 policy：{kind}（可选 {', '.join(POLICY_KINDS)}）")
        policies.append(AbstainPolicy(
            kind=kind,
            recall_similarity=args.recall_similarity,
            accept_similarity=args.accept_similarity,
            name_coverage=args.name_coverage,
            min_ingredient_hits=args.min_ingredient_hits,
        ))

    return policies


def policy_label(policy: AbstainPolicy) -> str:
    if policy.kind == "single":
        return "single"
    if policy.kind == "name_guard":
        return "name_guard"
    if policy.kind == "evidence":
        return f"evidence[cov={policy.name_coverage:g},ing={policy.min_ingredient_hits}]"
    return (
        f"{policy.kind}[{policy.recall_similarity:g}~"
        f"{policy.accept_similarity:g}]"
    )


def load_knowledge(policies: list[AbstainPolicy]) -> Knowledge:
    if not any(policy.needs_knowledge for policy in policies):
        return Knowledge()

    if not Path(DEFAULT_DB_PATH).exists():
        raise SystemExit(f"缺少事实层 {DEFAULT_DB_PATH}，无法加载菜名/原料证据")

    with SQLiteChunkStore(DEFAULT_DB_PATH) as store:
        names = frozenset(normalize_query(name) for name in store.list_recipe_names())
        ingredients = store.list_recipe_ingredients()

    return Knowledge(names=names, ingredients=ingredients)


def load_queries(args) -> tuple[list[dict], str]:
    dump_path = args.dump or latest_dump()
    payload = json.loads(dump_path.read_text(encoding="utf-8"))
    queries = payload["queries"]

    if args.split != "all":
        split_ids = load_split_ids(EVAL_DIR / f"dataset_{args.split}.json")
        queries = [query for query in queries if query["id"] in split_ids]

    return queries, f"{dump_path.name} / {args.split}（{len(queries)} 条）"


def format_summary(label: str, summary: dict) -> str:
    return (
        f"{label:<34}"
        f"{summary.get('hit@k', 0):>9.4f}"
        f"{summary.get('recall@k', 0):>9.4f}"
        f"{summary.get('mrr', 0):>9.4f}"
        f"{summary.get('ndcg@k', 0):>9.4f}"
        f"{summary.get('no_answer_acc', 0):>9.2f}"
        f"{summary.get('unique@k', 0):>8.2f}"
    )


HEADER = (
    f"{'config / fold':<34}{'Hit@K':>9}{'Recall@K':>9}{'MRR':>9}"
    f"{'nDCG@K':>9}{'NoAns':>9}{'Unique':>8}"
)


def print_single(
    queries: list[dict],
    cfg: RetrievalConfig,
    policy: AbstainPolicy,
    knowledge: Knowledge,
    use_boost: bool,
) -> dict:
    rows = evaluate(queries, cfg, use_boost, policy, knowledge)
    summary = summarize(rows)
    label = f"{describe(cfg)} {policy_label(policy)}" + (" +boost" if use_boost else "")

    print(f"\n{HEADER}")
    print("-" * len(HEADER))
    print(format_summary(label, summary))

    print("\n按类型：")
    for query_type, type_summary in summarize_by_type(rows).items():
        print(
            f"  {query_type:<16} N={type_summary['n_answerable'] + type_summary['n_no_answer']:<3}"
            f"Hit={type_summary.get('hit@k', 0):.3f} "
            f"nDCG={type_summary.get('ndcg@k', 0):.3f} "
            f"NoAns={type_summary.get('no_answer_acc', 0):.2f}"
        )

    reasons = reason_counts(rows)
    print("\n判据原因：" + "  ".join(f"{k}={v}" for k, v in sorted(reasons.items())))

    leaks = answered_but_wrong(rows)
    if leaks:
        print("泄漏（no_answer 仍作答）：")
        for row in leaks:
            print(f"  - {row['id']}: top={row['top_score']:.3f} → {row['retrieved'][0]}")

    refused = refused_answerable(rows)
    if refused:
        print("代价（可答却被拒）：")
        for row in refused:
            print(f"  - {row['id']}: {row['decision']} top={row['top_score']:.3f}")

    failures = [
        row for row in rows
        if row["metrics"] and row["retrieved"] and not row["metrics"]["hit@k"]
    ]
    if failures:
        print("未命中：")
        for row in failures:
            print(f"  - {row['id']}: {row['retrieved'][:3]}")

    return summary


def fold_scores(
    queries: list[dict],
    cfg: RetrievalConfig,
    policy: AbstainPolicy,
    knowledge: Knowledge,
    use_boost: bool,
    folds: int,
    seed: int,
) -> dict:
    assignments = assign_folds(queries, folds, seed)
    per_fold = []

    print(f"\n{policy_label(policy)} 分层 {folds} 折（seed={seed}）：")
    print(HEADER)
    print("-" * len(HEADER))

    for fold in range(folds):
        members = fold_members(assignments, fold)
        subset = [query for query in queries if query["id"] in members]
        summary = summarize(evaluate(subset, cfg, use_boost, policy, knowledge))
        per_fold.append(summary)
        print(format_summary(f"fold {fold} (N={len(subset)})", summary))

    print("-" * len(HEADER))

    stats = {}
    for key in ("hit@k", "recall@k", "mrr", "ndcg@k", "no_answer_acc"):
        values = [summary.get(key, 0) for summary in per_fold]
        stats[key] = (statistics.fmean(values), statistics.pstdev(values))

    print(
        f"{'mean ± std':<34}"
        f"{stats['hit@k'][0]:>9.4f}{stats['recall@k'][0]:>9.4f}"
        f"{stats['mrr'][0]:>9.4f}{stats['ndcg@k'][0]:>9.4f}"
        f"{stats['no_answer_acc'][0]:>9.2f}"
    )
    print(
        f"{'':<34}{stats['hit@k'][1]:>9.4f}{stats['recall@k'][1]:>9.4f}"
        f"{stats['mrr'][1]:>9.4f}{stats['ndcg@k'][1]:>9.4f}"
        f"{stats['no_answer_acc'][1]:>9.2f}"
    )

    return stats


def run_grid(
    queries: list[dict],
    base: RetrievalConfig,
    policies: list[AbstainPolicy],
    knowledge: Knowledge,
    use_boost: bool,
    args,
) -> list[dict]:
    configs = config_grid(
        base,
        args.aggs.split(","),
        float_list(args.w_means),
        float_list(args.w_secs),
        float_list(args.min_similarities),
    )

    folds = args.folds if args.folds > 1 else 0
    assignments = assign_folds(queries, folds, args.seed) if folds else {}
    results = []

    for policy in policies:
        for cfg in configs:
            if folds:
                ndcgs, hits, noans = [], [], []
                for fold in range(folds):
                    members = fold_members(assignments, fold)
                    subset = [query for query in queries if query["id"] in members]
                    summary = summarize(evaluate(subset, cfg, use_boost, policy, knowledge))
                    ndcgs.append(summary.get("ndcg@k", 0))
                    hits.append(summary.get("hit@k", 0))
                    noans.append(summary.get("no_answer_acc", 0))
                summary = {
                    "ndcg@k": statistics.fmean(ndcgs),
                    "hit@k": statistics.fmean(hits),
                    "no_answer_acc": statistics.fmean(noans),
                    "ndcg_std": statistics.pstdev(ndcgs),
                }
            else:
                summary = summarize(evaluate(queries, cfg, use_boost, policy, knowledge))
                summary["ndcg_std"] = 0.0

            results.append({
                "config": cfg.model_dump(),
                "policy": policy_label(policy),
                "label": f"{describe(cfg)} {policy_label(policy)}",
                **summary,
            })

    results.sort(key=lambda item: (-item["ndcg@k"], -item["hit@k"], item["ndcg_std"]))

    print(f"\n网格结果（{len(results)} 组，按 nDCG 排序）：")
    print(f"{'config + policy':<40}{'Hit@K':>8}{'nDCG@K':>9}{'±std':>8}{'NoAns':>8}")
    print("-" * 74)
    for item in results[: args.max_grid_rows]:
        print(
            f"{item['label']:<40}{item['hit@k']:>8.4f}{item['ndcg@k']:>9.4f}"
            f"{item['ndcg_std']:>8.4f}{item['no_answer_acc']:>8.2f}"
        )

    return results


def main() -> int:
    args = parse_args()
    queries, source = load_queries(args)

    if args.rerank is not None:
        scores = json.loads(args.rerank.read_text(encoding="utf-8"))["scores"]
        missing = [q["id"] for q in queries if q["id"] not in scores]
        if missing:
            raise SystemExit(f"rerank 缓存缺少 {len(missing)} 条 query：{missing[:3]}…")
        for query in queries:
            query["rerank_scores"] = scores[query["id"]]

    if not queries:
        raise SystemExit(f"{source} 过滤后没有 query，请检查切分文件")

    print(f"数据源：{source}")

    dump_path = args.dump or latest_dump()
    payload = json.loads(dump_path.read_text(encoding="utf-8"))
    base = RetrievalConfig(**payload["meta"]["config"])
    cfg = build_config(base, args)
    use_boost = not args.no_boost
    policies = build_policies(args)

    if args.rerank is not None and any(
        policy.kind in {"dual", "evidence", "hybrid"} for policy in policies
    ):
        raise SystemExit("rerank 分数只用于排序；dual/evidence/hybrid 依赖 similarity 阈值，不兼容")

    knowledge = load_knowledge(policies)

    print(f"候选池配置：{base.model_dump()}")
    print(f"当前配置：{cfg.model_dump()}  boost={use_boost}")
    print(f"策略：{', '.join(policy_label(policy) for policy in policies)}")

    result: dict = {
        "source": source,
        "config": cfg.model_dump(),
        "policies": [policy_label(policy) for policy in policies],
    }

    if args.grid:
        result["grid"] = run_grid(queries, cfg, policies, knowledge, use_boost, args)
    else:
        summaries = {}
        for policy in policies:
            summaries[policy_label(policy)] = print_single(
                queries, cfg, policy, knowledge, use_boost
            )
            if args.folds > 1:
                summaries[policy_label(policy) + "|folds"] = fold_scores(
                    queries, cfg, policy, knowledge, use_boost, args.folds, args.seed
                )
        result["summaries"] = summaries

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        result["generated_at"] = datetime.now().isoformat(timespec="seconds")
        args.json.write_text(
            json.dumps(result, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        print(f"\n结果已写入：{args.json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
