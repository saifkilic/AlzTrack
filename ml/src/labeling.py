"""
ml/src/labeling.py

NOTE: this file is new as of the cross-sectional model work (Section 8.3). If
your repo already has a labeling.py (containing the baseline->follow-up pair
logic currently inline in 03_labeling_oasis2.ipynb / 04_labeling_adni.ipynb),
merge this into it rather than overwriting -- this file only adds the
cdr_to_stage() logic needed for the cross-sectional (single-visit) target,
referenced by both Section 8.3 and Section 8.4 of the pipeline doc.
"""

import pandas as pd


# 3-class cross-sectional target, per the proposal's stated target
# (Normal / MCI / Alzheimer's-consistent) and 01_PROJECT_STRUCTURE.md's
# routing description. Order matters -- used for consistent label encoding.
STAGE_ORDER = ["Normal", "MCI", "Alzheimer's-consistent"]
STAGE_TO_INT = {s: i for i, s in enumerate(STAGE_ORDER)}
INT_TO_STAGE = {i: s for s, i in STAGE_TO_INT.items()}


def cdr_to_stage(cdr):
    """
    Maps a single CDR (or CDGLOBAL) value to the project's 3-class
    cross-sectional target, using the standard CDR staging convention:
      - 0    -> "Normal"              (cognitively normal / CN)
      - 0.5  -> "MCI"                 (mild cognitive impairment)
      - >=1  -> "Alzheimer's-consistent"  (mild/moderate/severe dementia,
                collapsed into one class -- matches the proposal's stated
                3-class target; CDR 2/3 are rare enough in these cohorts
                that a finer split isn't justified by sample size)

    Returns None for NaN or any value outside {0, 0.5} and not >=1 (e.g. a
    negative code) -- callers must drop these rows explicitly rather than
    have them silently coerced into a class. This mirrors the existing
    labeling notebooks' pattern of reporting drops rather than hiding them.
    """
    if pd.isna(cdr):
        return None
    if cdr == 0:
        return "Normal"
    if cdr == 0.5:
        return "MCI"
    if cdr >= 1:
        return "Alzheimer's-consistent"
    return None


def build_stage_labels(df, cdr_col, verbose=True):
    """
    Adds a `stage` (string) and `stage_encoded` (int, via STAGE_TO_INT)
    column to df, derived from df[cdr_col] via cdr_to_stage(). Rows where
    cdr_to_stage() returns None are DROPPED, with the count reported --
    not silently kept with a null label.

    Returns (df_labeled, drop_count).
    """
    df = df.copy()
    df["stage"] = df[cdr_col].apply(cdr_to_stage)

    n_before = len(df)
    df = df[df["stage"].notna()].reset_index(drop=True)
    n_dropped = n_before - len(df)

    df["stage_encoded"] = df["stage"].map(STAGE_TO_INT)

    if verbose:
        print(f"Dropped {n_dropped} rows with unmappable/missing {cdr_col} "
              f"(out of {n_before}).")
        print("Stage distribution:")
        counts = df["stage"].value_counts()
        pct = df["stage"].value_counts(normalize=True) * 100
        for stage in STAGE_ORDER:
            if stage in counts.index:
                print(f"  {stage}: {counts[stage]} ({pct[stage]:.1f}%)")

    return df, n_dropped