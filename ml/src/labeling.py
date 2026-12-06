"""
ml/src/labeling.py

Pair construction (`build_pairs`) and the cross-sectional stage mapping
(`cdr_to_stage` / `build_stage_labels`) for the 3-class target.

`build_pairs` is the ADNI baseline->follow-up logic used by 04_labeling_adni.ipynb.
OASIS-2 still builds pairs inline in 03_labeling_oasis2.ipynb (first visit as
baseline). Do not point that notebook at `build_pairs` with its integer `Visit`
column: `pd.to_datetime` would read those integers as nanoseconds (the ordering
still survives, but the dates become 1970).
"""

import pandas as pd

# Columns that must be present at the baseline visit before it can anchor a pair.
# On ADNI the screening visit (v01) has CDR/MMSE but NO MRI volumes; volumes arrive at
# v05/v11. Taking the first dated visit as baseline therefore threw away every pair of
# every ADNI2 subject (3,425 pairs / 743 subjects with 0 baseline volumes).
ADNI_BASELINE_REQUIRED = ("Hippocampus", "Ventricles", "Entorhinal", "ICV",
                          "MMSCORE", "AGE", "PTGENDER", "PTEDUCAT")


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


def build_pairs(df, id_col="RID", order_col="EXAMDATE_x", cdr_col="CDGLOBAL",
                baseline_required=None, min_gap_days=0, verbose=True):
    """Baseline -> every later visit pairs, with a *usable* baseline.

    baseline_required: columns that must all be non-null at the baseline visit. The
    baseline is then the FIRST visit that satisfies them, not simply the first dated
    visit. `None` keeps the old first-visit rule (correct for OASIS-2, where every visit
    has the tabular measures).

    Label: 1 when the follow-up CDR is higher than the baseline CDR, else 0.

    Rows with an unparseable/missing order column are dropped and reported; subjects with
    no visit satisfying `baseline_required` contribute no pairs and are counted. Every
    returned pair's follow-up date is strictly later than its baseline date.
    """
    d = df.copy()
    d["_pair_date"] = pd.to_datetime(d[order_col], errors="coerce")
    n_undated = int(d["_pair_date"].isna().sum())
    d = d[d["_pair_date"].notna()]

    required = list(baseline_required) if baseline_required is not None else []
    pairs, no_baseline = [], []
    for sid, g in d.sort_values("_pair_date").groupby(id_col):
        g = g.reset_index(drop=True)
        usable = g[g[cdr_col].notna()]
        if required:
            usable = usable[usable[required].notna().all(axis=1)]
        if usable.empty:
            no_baseline.append(sid)
            continue
        base = usable.iloc[0]
        later = g[(g["_pair_date"] > base["_pair_date"]) & g[cdr_col].notna()]
        if min_gap_days:
            later = later[later["_pair_date"] >= base["_pair_date"] + pd.Timedelta(days=min_gap_days)]
        for _, follow in later.iterrows():
            pair = {id_col: sid}
            for col in df.columns:
                pair[f"baseline_{col}"] = base[col]
            for col in df.columns:
                pair[f"followup_{col}"] = follow[col]
            pair["label"] = int(follow[cdr_col] > base[cdr_col])
            pairs.append(pair)

    out = pd.DataFrame(pairs)
    if verbose:
        print(f"Dropped {n_undated} rows with no usable {order_col}.")
        print(f"Built {len(out)} pairs from {out[id_col].nunique() if len(out) else 0} subjects; "
              f"{len(no_baseline)} subjects had no visit with a complete baseline.")
    return out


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