"""
ml/src/splitting.py

Leakage-free, group-aware train/test splitting for AlzTrack.

This is the single most important module in the pipeline: every result
downstream (baseline reproduction, fusion training, evaluation) is invalid
if this is wrong, since a subject's data leaking across train/test silently
inflates reported performance. This is the exact methodological weakness
identified and corrected by the base study (Ghiasi et al., 2026) and
independently confirmed on ADNI (Yagis et al., 2021) — see
docs/02_DATA_PIPELINE_AND_MODEL_TRAINING.md, Section 7.

Every split produced anywhere in this project must be checked with
assert_no_subject_leakage() before being trusted. No exceptions.
"""

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit


def get_holdout_split(df, id_col, label_col="label", test_size=0.2,
                      random_state=42, stratify=True):
    """
    A single group-aware train/test split, meant to carve off the FINAL
    held-out test set (per the Training -> Validation -> Model Selection ->
    Final Test discipline in Section 9). This split should happen ONCE, early,
    and the resulting test set must not be touched again until final
    evaluation — not for tuning, not for feature selection, not "just to check."

    stratify=True (default) uses StratifiedGroupKFold and returns its first
    fold, which is BOTH group-aware and class-balanced. This matters on small
    datasets: a plain GroupShuffleSplit is group-aware but ignores class
    balance entirely, which on OASIS-2 (149 subjects) produced a test set with
    10.9% converted against a training set with 18.3% — roughly 5 positive
    cases total, far too few to estimate precision or recall against a
    published benchmark.

    stratify=False falls back to GroupShuffleSplit (group-aware only). Use it
    only when there is no label to stratify on.

    Note: with stratification, test_size is quantized to 1/n_splits, since the
    split is "take one fold of n". test_size=0.2 -> 5 folds -> ~20% test.
    Group-based splitting can never hit test_size exactly anyway, because
    whole subjects move together.

    Returns (train_idx, test_idx).
    """
    if stratify:
        n_splits = max(2, round(1 / test_size))
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True,
                                    random_state=random_state)
        train_idx, test_idx = next(
            sgkf.split(df, df[label_col], groups=df[id_col])
        )
        return train_idx, test_idx

    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(gss.split(df, groups=df[id_col]))
    return train_idx, test_idx


def get_group_kfold_splits(df, id_col, label_col="label", n_splits=5, random_state=42):
    """
    Returns a list of (train_idx, test_idx) tuples using StratifiedGroupKFold,
    grouped by id_col so no subject's pairs cross a fold boundary. Intended
    for cross-validation / hyperparameter search WITHIN the train/val portion
    only — never re-run this on data that includes the final held-out test set.
    """
    # id_col is dropped from X as well as label_col: subject ID is a grouping
    # key, never a feature. Leaving it in X here would be harmless for the
    # splitter itself, but it makes the wrong thing easy to do downstream.
    X = df.drop(columns=[c for c in (label_col, id_col) if c in df.columns])
    y = df[label_col]
    groups = df[id_col]

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    return list(sgkf.split(X, y, groups=groups))


def assert_no_subject_leakage(df, id_col, train_idx, test_idx):
    """
    THE critical check. Raises AssertionError if any subject ID appears in
    both train and test. Call this after every single split in this project.

    Returns True on success (so it can be used inline in an assert or a print
    statement), raises on failure — never returns False silently.
    """
    train_subjects = set(df.iloc[train_idx][id_col])
    test_subjects = set(df.iloc[test_idx][id_col])
    overlap = train_subjects & test_subjects

    if len(overlap) > 0:
        preview = sorted(overlap)[:10]
        suffix = "..." if len(overlap) > 10 else ""
        raise AssertionError(
            f"LEAKAGE DETECTED: {len(overlap)} subject(s) appear in both train "
            f"and test: {preview}{suffix}"
        )
    return True


def summarize_split(df, id_col, label_col, train_idx, test_idx, name=""):
    """
    Prints sizes, subject counts, and class balance for a split, then runs
    the leakage check. Use this as the standard "did this split work
    correctly" report throughout the project.

    Assumes a BINARY label_col (prints "% converted"). For a multiclass
    label (e.g. the cross-sectional model's 3-class stage), use
    summarize_split_multiclass() instead — this function's "% converted"
    line is meaningless (and misleading) on a non-binary label.
    """
    train_df = df.iloc[train_idx]
    test_df = df.iloc[test_idx]

    label = f" ({name})" if name else ""
    print(f"--- Split summary{label} ---")
    print(f"Train: {len(train_df)} pairs, {train_df[id_col].nunique()} subjects, "
          f"{train_df[label_col].mean() * 100:.1f}% converted")
    print(f"Test:  {len(test_df)} pairs, {test_df[id_col].nunique()} subjects, "
          f"{test_df[label_col].mean() * 100:.1f}% converted")

    assert_no_subject_leakage(df, id_col, train_idx, test_idx)
    print("No subject leakage confirmed.")


def summarize_split_multiclass(df, id_col, label_col, train_idx, test_idx, name="", class_names=None):
    """
    Same purpose as summarize_split(), but reports per-class distribution
    instead of a single "% converted" figure — for the cross-sectional
    model's 3-class stage label (or any other multiclass target). Added
    alongside summarize_split() rather than replacing it, since every
    existing caller (08, 09) uses the binary version and depends on its
    exact print format.
    """
    train_df = df.iloc[train_idx]
    test_df = df.iloc[test_idx]

    label = f" ({name})" if name else ""
    print(f"--- Split summary{label} ---")
    print(f"Train: {len(train_df)} rows, {train_df[id_col].nunique()} subjects")
    train_dist = train_df[label_col].value_counts(normalize=True).sort_index() * 100
    test_dist = test_df[label_col].value_counts(normalize=True).sort_index() * 100
    for cls in sorted(set(train_dist.index) | set(test_dist.index)):
        cls_label = class_names[cls] if class_names else cls
        print(f"  class {cls_label}: train {train_dist.get(cls, 0):.1f}% | test {test_dist.get(cls, 0):.1f}%")
    print(f"Test:  {len(test_df)} rows, {test_df[id_col].nunique()} subjects")

    assert_no_subject_leakage(df, id_col, train_idx, test_idx)
    print("No subject leakage confirmed.")


def check_kfold_leakage(df, id_col, splits, name=""):
    """
    Runs assert_no_subject_leakage across every fold in a k-fold split list.
    Use this right after get_group_kfold_splits() to confirm every fold,
    not just the first one, is leakage-free.
    """
    label = f" ({name})" if name else ""
    for i, (train_idx, test_idx) in enumerate(splits):
        assert_no_subject_leakage(df, id_col, train_idx, test_idx)
    print(f"All {len(splits)} folds{label} confirmed leakage-free.")