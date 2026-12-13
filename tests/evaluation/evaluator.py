"""评测指标转发模块。

实现已迁到 `cookrag.evaluation.metrics`，这里保留旧路径的导入，
避免已有脚本和笔记里的 `from tests.evaluation.evaluator import ...` 失效。
"""

from cookrag.evaluation.metrics import (
    aggregate,
    evaluate_case,
    evaluate_dataset,
    ndcg_at_k,
)

__all__ = ["aggregate", "evaluate_case", "evaluate_dataset", "ndcg_at_k"]
