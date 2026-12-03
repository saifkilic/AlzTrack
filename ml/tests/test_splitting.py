"""
ml/tests/test_splitting.py

Tests for the most important module in the pipeline. The critical test here
is test_leakage_detector_catches_real_leakage — a leakage check that has never
been proven to actually fail on leaky input is not a trustworthy safety net,
it's just code that happens to pass so far.

Run with: pytest ml/tests/test_splitting.py -v
"""

import pandas as pd
import pytest
from splitting import (
    get_holdout_split,
    get_group_kfold_splits,
    assert_no_subject_leakage,
    check_kfold_leakage,
)



def make_fake_pairs(n_subjects=50, pairs_per_subject=3):
    """Synthetic pairs table: each subject contributes several rows, same
    shape as a real *_pairs.csv (multiple baseline->follow-up pairs per
    subject sharing the same subject ID)."""
    rows = []
    for sid in range(n_subjects):
        for _ in range(pairs_per_subject):
            rows.append({"RID": sid, "feature_a": sid * 1.1, "label": sid % 2})
    return pd.DataFrame(rows)


def test_leakage_detector_catches_real_leakage():
    """
    The most important test in this file. Deliberately constructs a leaky
    split (the same subjects' rows split across train and test) and proves
    assert_no_subject_leakage() raises on it. If this test doesn't exist,
    a bug that makes the detector always pass would go unnoticed.
    """
    df = make_fake_pairs(n_subjects=10, pairs_per_subject=2)
    # subjects 0-4's first row goes to train, their second row goes to test —
    # same subjects on both sides, this MUST be flagged
    train_idx = [0, 2, 4, 6, 8]
    test_idx = [1, 3, 5, 7, 9]

    with pytest.raises(AssertionError, match="LEAKAGE DETECTED"):
        assert_no_subject_leakage(df, "RID", train_idx, test_idx)


def test_leakage_detector_passes_clean_split():
    """Sanity check the detector doesn't false-positive on a genuinely clean split."""
    df = make_fake_pairs(n_subjects=10, pairs_per_subject=2)
    # subjects 0-4 entirely in train, subjects 5-9 entirely in test — no overlap
    train_idx = df[df["RID"] < 5].index.tolist()
    test_idx = df[df["RID"] >= 5].index.tolist()

    assert assert_no_subject_leakage(df, "RID", train_idx, test_idx) is True


def test_holdout_split_has_no_leakage():
    df = make_fake_pairs(n_subjects=50, pairs_per_subject=3)
    train_idx, test_idx = get_holdout_split(df, id_col="RID", test_size=0.2)
    assert assert_no_subject_leakage(df, "RID", train_idx, test_idx) is True


def test_holdout_split_roughly_respects_test_size():
    """Group-based splitting can't hit test_size exactly (whole subjects move
    together), but it should land in a reasonable range."""
    df = make_fake_pairs(n_subjects=100, pairs_per_subject=3)
    train_idx, test_idx = get_holdout_split(df, id_col="RID", test_size=0.2)
    test_subject_frac = df.iloc[test_idx]["RID"].nunique() / df["RID"].nunique()
    assert 0.1 < test_subject_frac < 0.3


def test_group_kfold_has_no_leakage_in_any_fold():
    """Checks EVERY fold, not just the first — a bug that only affects fold 3
    of 5 would be missed if only one fold were checked."""
    df = make_fake_pairs(n_subjects=50, pairs_per_subject=3)
    splits = get_group_kfold_splits(df, id_col="RID", n_splits=5)
    assert len(splits) == 5
    for train_idx, test_idx in splits:
        assert assert_no_subject_leakage(df, "RID", train_idx, test_idx) is True


def test_check_kfold_leakage_runs_without_raising(capsys):
    df = make_fake_pairs(n_subjects=50, pairs_per_subject=3)
    splits = get_group_kfold_splits(df, id_col="RID", n_splits=5)
    check_kfold_leakage(df, "RID", splits, name="synthetic")
    captured = capsys.readouterr()
    assert "confirmed leakage-free" in captured.out


def test_kfold_splits_cover_every_subject_exactly_once_as_test():
    """Each subject should appear in the test fold exactly once across all
    k folds (standard k-fold property) — worth confirming explicitly given
    how much this project depends on grouping being correct."""
    df = make_fake_pairs(n_subjects=50, pairs_per_subject=3)
    splits = get_group_kfold_splits(df, id_col="RID", n_splits=5)

    test_subject_counts = {}
    for _, test_idx in splits:
        for sid in df.iloc[test_idx]["RID"].unique():
            test_subject_counts[sid] = test_subject_counts.get(sid, 0) + 1

    assert all(count == 1 for count in test_subject_counts.values())
    assert len(test_subject_counts) == df["RID"].nunique()

def make_imbalanced_pairs(n_subjects=100, pairs_per_subject=2, positive_frac=0.2):
    """Synthetic pairs with a controlled class imbalance, labels assigned at
    the SUBJECT level (as in the real data, where a subject's conversion
    status drives all their pairs). Used to test that stratification actually
    preserves class balance across the split."""
    rows = []
    n_positive = int(n_subjects * positive_frac)
    for sid in range(n_subjects):
        label = 1 if sid < n_positive else 0
        for _ in range(pairs_per_subject):
            rows.append({"RID": sid, "feature_a": sid * 1.1, "label": label})
    return pd.DataFrame(rows)


def test_stratified_holdout_has_no_leakage():
    """Stratification must not come at the cost of grouping — both properties
    have to hold at once."""
    df = make_imbalanced_pairs()
    train_idx, test_idx = get_holdout_split(df, id_col="RID", test_size=0.2)
    assert assert_no_subject_leakage(df, "RID", train_idx, test_idx) is True


def test_stratified_holdout_preserves_class_balance():
    """The reason stratify=True is the default. On an 20% positive dataset,
    train and test conversion rates should land close to each other — this is
    what the unstratified GroupShuffleSplit failed to do on OASIS-2."""
    df = make_imbalanced_pairs(n_subjects=100, positive_frac=0.2)
    train_idx, test_idx = get_holdout_split(df, id_col="RID", test_size=0.2)

    train_rate = df.iloc[train_idx]["label"].mean()
    test_rate = df.iloc[test_idx]["label"].mean()

    assert abs(train_rate - test_rate) < 0.05, (
        f"Stratified split drifted: train {train_rate:.3f} vs test {test_rate:.3f}"
    )


def test_unstratified_holdout_still_available_and_group_safe():
    """stratify=False must remain usable (and still leakage-free) for cases
    where there's no label to stratify on."""
    df = make_imbalanced_pairs()
    train_idx, test_idx = get_holdout_split(df, id_col="RID", test_size=0.2, stratify=False)
    assert assert_no_subject_leakage(df, "RID", train_idx, test_idx) is True


def test_kfold_X_excludes_id_and_label():
    """Subject ID is a grouping key, never a feature — it must not survive
    into the X frame the splitter builds."""
    import splitting

    df = make_fake_pairs(n_subjects=30, pairs_per_subject=2)
    captured = {}

    real_split = splitting.StratifiedGroupKFold.split

    def spy(self, X, y=None, groups=None):
        captured["cols"] = list(X.columns)
        return real_split(self, X, y, groups)

    splitting.StratifiedGroupKFold.split = spy
    try:
        get_group_kfold_splits(df, id_col="RID", n_splits=3)
    finally:
        splitting.StratifiedGroupKFold.split = real_split

    assert "RID" not in captured["cols"]
    assert "label" not in captured["cols"]