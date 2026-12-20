from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for path in (SRC, ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from cookrag.evaluation.rerank import RecipeReranker, candidate_units, score_map  # noqa: E402

DEFAULT_MODEL = "BAAI/bge-reranker-base"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="候选池菜谱级 rerank 打分")
    parser.add_argument("--dump", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--force", action="store_true", help="忽略已有缓存全部重算")
    return parser.parse_args()


def default_output(dump: Path, model: str) -> Path:
    return dump.parent / f"rerank_{model.rsplit('/', 1)[-1]}_{dump.stem}.json"


def load_cache(path: Path) -> dict:
    if not path.exists():
        return {"meta": {}, "scores": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    args = parse_args()
    dump = json.loads(args.dump.read_text(encoding="utf-8"))
    if not dump["meta"].get("with_text"):
        raise SystemExit("候选池 with_text=false，先用 dump_candidates.py --with-text 重落盘")

    output = args.output or default_output(args.dump, args.model)
    cache = {"meta": {}, "scores": {}} if args.force else load_cache(output)
    if cache["meta"].get("model") not in (None, args.model):
        raise SystemExit(f"缓存模型 {cache['meta'].get('model')} 与指定模型 {args.model} 不一致")

    queries = dump["queries"][: args.limit] if args.limit else dump["queries"]
    todo = [q for q in queries if q["id"] not in cache["scores"]]
    if not todo:
        print(f"全部 {len(queries)} 条已有缓存：{output}（用 --force 重算）")
        return 0
    
    reranker = RecipeReranker(args.model)
    started = time.perf_counter()
    pairs = 0
    
    for index, query in enumerate(todo, 1):
        units = candidate_units(query["chunks"])
        scores = reranker.score(query["question"], units)
        cache["scores"][query["id"]] = score_map(units, scores)
        pairs += len(units)

        cache["meta"] = {
            "model": args.model,
            "dump": args.dump.name,
            "with_text": True,
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")

        print(f"[{index}/{len(todo)}] {query['id']} recipes={len(units)}", flush=True)

    elapsed = time.perf_counter() - started
    print(
        f"完成 {len(todo)} 条 / {pairs} 对 / {elapsed:.1f}s（{elapsed / pairs * 1000:.1f} ms/对）"
    )
    print(f"缓存写入：{output}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())