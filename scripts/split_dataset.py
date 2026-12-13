"""按 type 分层切分评测集为 dev / test。

用法：
    python scripts/split_dataset.py                 # 首次生成
    python scripts/split_dataset.py --force         # 重新随机（会破坏已冻结的 test）

切分一旦生成就视为冻结：后续调参只认 dev，`dataset_test.json` 只在策略定稿时评估一次。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

for path in (SRC, ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from cookrag.evaluation.dataset_io import load_dataset
from cookrag.evaluation.splits import DEFAULT_SEED, stratified_split

EVAL_DIR = ROOT / "tests" / "evaluation"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="评测集 dev/test 分层切分")
    parser.add_argument("--dataset", type=Path, default=EVAL_DIR / "dataset.json")
    parser.add_argument("--dev-ratio", type=float, default=2 / 3)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out-dir", type=Path, default=EVAL_DIR)
    parser.add_argument("--force", action="store_true", help="覆盖已存在的 dev/test 文件")
    return parser.parse_args()


def write(path: Path, items: list[dict]) -> None:
    path.write_text(json.dumps(items, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()

    dev_path = args.out_dir / "dataset_dev.json"
    test_path = args.out_dir / "dataset_test.json"

    existing = [path for path in (dev_path, test_path) if path.exists()]
    if existing and not args.force:
        print("切分文件已存在，视为冻结：")
        for path in existing:
            print(f"  - {path}")
        print("\n如需重新切分（会破坏 test 的历史可比性），加 --force。")
        return 1

    dataset = load_dataset(args.dataset)
    dev, test = stratified_split(dataset, args.dev_ratio, args.seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write(dev_path, dev)
    write(test_path, test)

    print(f"数据集：{args.dataset}（{len(dataset)} 条）")
    print(f"seed={args.seed}  dev_ratio={args.dev_ratio:.3f}")
    print(f"dev={len(dev)}  test={len(test)}\n")

    dev_counts = Counter(item.get("type", "unknown") for item in dev)
    test_counts = Counter(item.get("type", "unknown") for item in test)
    types = sorted(set(dev_counts) | set(test_counts))

    print(f"{'type':<18}{'dev':>5}{'test':>6}{'total':>7}")
    for query_type in types:
        print(
            f"{query_type:<18}{dev_counts[query_type]:>5}"
            f"{test_counts[query_type]:>6}{dev_counts[query_type] + test_counts[query_type]:>7}"
        )
    print(f"{'合计':<18}{len(dev):>5}{len(test):>6}{len(dataset):>7}")

    overlap = {item.get("id") for item in dev} & {item.get("id") for item in test}
    missing = {item.get("id") for item in dataset} - {
        item.get("id") for item in dev
    } - {item.get("id") for item in test}

    if overlap or missing:
        print(f"\n切分异常：重叠 {sorted(overlap)}，遗漏 {sorted(missing)}")
        return 2

    print(f"\n已写入：\n  {dev_path}\n  {test_path}")
    print("test 已冻结：后续调参只在 dev 上做，策略定稿后再跑一次 test。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
