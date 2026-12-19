"""引用一致性检查：离线读取问答样本，断言「数字 + 单位」能找到上下文依据。

用法：
    python scripts/check_citations.py
    python scripts/check_citations.py --input data/evaluation/citation_samples.json
    python scripts/check_citations.py --show-context

退出码：有任一 unsupported 断言返回 1；仅 no_claims / abstained 返回 0。
样本由 scripts/make_citation_samples.py 生成。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for path in (SRC, ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from cookrag.evaluation.citation import check_citations  # noqa: E402

DEFAULT_INPUT = ROOT / "data" / "evaluation" / "citation_samples.json"
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CookRAG 引用一致性检查")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument(
        "--show-context", action="store_true",
        help="未命中时列出上下文中包含该数字的行，便于人工核对",
    )
    return parser.parse_args()


def context_hits(context: str, token: str, limit: int = 3) -> list[str]:
    """找出上下文中出现该数字的行；只用于人工核对提示，不参与判定。"""

    match = _NUMBER_RE.search(token)
    if not match:
        return []
    number = match.group(0)
    return [line.strip() for line in context.splitlines() if number in line][:limit]


def classify(record: dict) -> tuple[str, list]:
    if not record.get("answered"):
        return "abstained", []
    checks = check_citations(record.get("answer") or "", record.get("context") or "")
    if not checks:
        return "no_claims", []
    if all(check.ok for check in checks):
        return "pass", checks
    return "fail", checks


def main() -> int:
    args = parse_args()
    if not args.input.exists():
        raise SystemExit(
            f"样本文件不存在：{args.input}\n先运行 scripts/make_citation_samples.py 生成"
        )

    records = json.loads(args.input.read_text(encoding="utf-8"))
    counts = {"pass": 0, "fail": 0, "no_claims": 0, "abstained": 0}
    failed: list[tuple[str, str]] = []

    for record in records:
        status, checks = classify(record)
        counts[status] += 1
        label = record.get("id") or record.get("question") or "?"
        print(f"\n[{status.upper()}] {label}  {record.get('question', '')}")

        if status == "abstained":
            print(f"  拒答：{record.get('abstain_reason') or 'unknown'}（不参与检查）")
        elif status == "no_claims":
            print("  回答不含「数字+单位」断言：未验证，不等于通过")
        else:
            context = record.get("context") or ""
            for check in checks:
                if check.ok:
                    print(f"  OK    {check.token:<10} <- {' / '.join(check.matched)}")
                else:
                    print(f"  FAIL  {check.token:<10} 上下文中未找到")
                    failed.append((label, check.token))
                    if args.show_context:
                        for line in context_hits(context, check.token):
                            print(f"        | {line}")

    print(
        "\n---- 汇总 ----\n"
        f"pass={counts['pass']} fail={counts['fail']} "
        f"no_claims={counts['no_claims']} abstained={counts['abstained']} "
        f"共 {len(records)} 条"
    )
    if failed:
        print("未命中断言：")
        for label, token in failed:
            print(f"  - {label}: {token}")

    return 1 if counts["fail"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
