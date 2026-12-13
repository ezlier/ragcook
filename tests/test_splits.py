"""切分与折叠的可复现性。

切分一旦写进文件就是冻结的评测口径，必须保证：
同一 seed 结果稳定、dev/test 无重叠、每个 type 两侧都有样本。
"""

from cookrag.evaluation.splits import assign_folds, fold_members, stratified_split

DATASET = [
    *[{"id": f"name_{i:03d}", "type": "name"} for i in range(1, 13)],
    *[{"id": f"semantic_{i:03d}", "type": "semantic"} for i in range(1, 11)],
    *[{"id": f"multi_{i:03d}", "type": "multi_condition"} for i in range(1, 6)],
    {"id": "quantity_001", "type": "quantity"},
    {"id": "quantity_002", "type": "quantity"},
]


def test_split_covers_dataset_without_overlap():
    dev, test = stratified_split(DATASET, seed=7)

    dev_ids = {item["id"] for item in dev}
    test_ids = {item["id"] for item in test}

    assert dev_ids & test_ids == set()
    assert dev_ids | test_ids == {item["id"] for item in DATASET}
    assert len(dev) + len(test) == len(DATASET)


def test_split_is_stratified_and_deterministic():
    dev, test = stratified_split(DATASET, seed=7)
    same_dev, same_test = stratified_split(DATASET, seed=7)

    assert [item["id"] for item in dev] == [item["id"] for item in same_dev]
    assert [item["id"] for item in test] == [item["id"] for item in same_test]

    # 每个 type 在两侧都有样本（quantity 只有 2 条，各 1 条）
    for query_type in ("name", "semantic", "multi_condition", "quantity"):
        assert any(item["type"] == query_type for item in dev)
        assert any(item["type"] == query_type for item in test)


def test_split_ratio_is_close_to_target():
    dev, _ = stratified_split(DATASET, dev_ratio=2 / 3, seed=7)

    assert 0.6 <= len(dev) / len(DATASET) <= 0.75


def test_folds_are_disjoint_and_cover_everything():
    assignments = assign_folds(DATASET, folds=5, seed=7)

    assert set(assignments) == {item["id"] for item in DATASET}
    covered: set[str] = set()
    seen: set[str] = set()

    for fold in range(5):
        members = fold_members(assignments, fold)
        assert not (seen & members)
        seen |= members
        covered |= members

    assert covered == {item["id"] for item in DATASET}


def test_fold_assignment_is_deterministic():
    assert assign_folds(DATASET, folds=5, seed=7) == assign_folds(DATASET, folds=5, seed=7)
