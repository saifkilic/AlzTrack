"""
ml/src/features.py

Reusable feature engineering logic for AlzTrack, validated in 05_features_adni.ipynb
and (once run) 06_features_oasis2.ipynb.

This module is imported by:
  - the feature-engineering notebooks (exploration/verification only, no logic duplicated there)
  - train_survival.py (training)
  - backend/app/services/scoring.py (inference — MUST match training exactly)

`train_baseline.py` and `train_fusion.py` are empty stubs: the OASIS-2 baseline is trained in
notebook 08 / `freeze_models.py`, and fusion v2 in notebook 09.

Do not reimplement any of this logic in the backend. If the backend needs it,
import from here (directly, or via a copy built by the same build process).
See docs/01_PROJECT_STRUCTURE.md, Section 4, for why this matters.
"""

import pandas as pd
import numpy as np


# ---------------------------------------------------------------------------
# Column name configuration
#
# ADNI and OASIS-2 use different raw column names for the same concepts.
# Each dataset's notebook/script should build its own FeatureConfig and pass
# it into every function below, rather than hardcoding either dataset's
# column names inside this module.
# ---------------------------------------------------------------------------

class FeatureConfig:
    """Column-name mapping for one dataset. Instantiate one per dataset."""

    def __init__(self, vol_cols, norm_cols, mmse_col, demog_cols,
                 id_col, gender_col=None, gender_map=None, already_normalized=False,
                 date_col=None, interval_days_col=None):
        self.vol_cols = vol_cols          # e.g. ["Hippocampus", "Ventricles", "Entorhinal", "ICV"]
        self.norm_cols = norm_cols        # subset of vol_cols that end up as *_norm columns
        self.mmse_col = mmse_col          # e.g. "MMSCORE" (ADNI) or "MMSE" (OASIS-2)
        self.demog_cols = demog_cols      # e.g. ["AGE", "PTGENDER", "PTEDUCAT"]
        self.id_col = id_col              # e.g. "RID" (ADNI) or "Subject ID" (OASIS-2)
        self.gender_col = gender_col      # which demog_cols entry needs categorical encoding, if any
        self.gender_map = gender_map      # dict, e.g. {"Male": 0, "Female": 1}
        self.already_normalized = already_normalized
        # If True, normalize_volumes() copies norm_cols straight to *_norm
        # instead of dividing by ICV — for datasets (OASIS-2) that already
        # ship a head-size-normalized volume measure (nWBV) rather than raw
        # regional volumes to normalize ourselves.
        self.date_col = date_col
        # Real calendar-date column (e.g. "EXAMDATE_x" for ADNI), present as
        # baseline_{date_col} and followup_{date_col} in the pairs table.
        # When set, compute_visit_interval() derives interval_years from the
        # difference between these two dates. Mutually exclusive with
        # interval_days_col — setting both raises ValueError in __init__.
        self.interval_days_col = interval_days_col
        # Alternative to date_col: a column that IS the interval directly, in
        # days (e.g. OASIS-2's "MR Delay"), present as followup_{interval_days_col}
        # (days since the subject's own baseline scan). Not used by ADNI_CONFIG
        # today; present so OASIS-2 can adopt the same rate-of-change logic
        # later without duplicating it.

        if date_col is not None and interval_days_col is not None:
            raise ValueError(
                "FeatureConfig: set at most one of date_col and interval_days_col -- "
                "they are two ways to derive the same interval_years column."
            )


# Validated ADNI configuration (matches 05_features_adni.ipynb exactly, plus
# date_col added for rate-of-change features — see compute_visit_interval()
# and compute_rate_of_change() below).
#
# NOTE on WholeBrain: intentionally still excluded from vol_cols, NOT an
# oversight. Confirmed in 02_eda_adni.ipynb: WholeBrain exists only in the
# ADNI1-era UCSFFSX table (50 of 28,858 rows, 0.17% coverage). Adding it would
# either gut the complete-case filter or impute a near-constant for 99.8% of
# rows. The proposal's Objective 2 / Table 1 wording naming "whole-brain" as a
# fusion feature does not match what's actually available in ADNIMERGE for
# this cohort's coverage — a documented limitation, not something to silently
# work around.
ADNI_CONFIG = FeatureConfig(
    vol_cols=["Hippocampus", "Ventricles", "Entorhinal", "ICV"],
    norm_cols=["Hippocampus", "Ventricles", "Entorhinal"],
    mmse_col="MMSCORE",
    demog_cols=["AGE", "PTGENDER", "PTEDUCAT"],
    id_col="RID",
    gender_col="PTGENDER",
    gender_map={"Male": 0, "Female": 1, 1: 0, 2: 1, "1": 0, "2": 1},
    date_col="EXAMDATE_x",
)

# OASIS-2 configuration — confirmed against the real oasis2_pairs.csv columns.
# OASIS-2 has no per-region volumes (Hippocampus/Ventricles/Entorhinal) in this
# tabular file — those only come from the separate segmentation branch. What it
# has instead is nWBV, an already head-size-normalized whole-brain volume
# measure (OASIS did the ICV-division step at the source). eTIV (raw ICV) and
# ASF (FreeSurfer's internal scaling factor) are not used as model features —
# eTIV is only the normalizer nWBV was already divided by, and ASF isn't a
# brain-volume measure at all. already_normalized=True tells normalize_volumes()
# to pass nWBV straight through to *_norm instead of dividing by ICV again.
OASIS2_CONFIG = FeatureConfig(
    vol_cols=["nWBV"],
    norm_cols=["nWBV"],
    mmse_col="MMSE",
    demog_cols=["Age", "M/F", "EDUC"],
    id_col="Subject ID",
    gender_col="M/F",
    gender_map={"M": 0, "F": 1},
    already_normalized=True,
)

# --- Empirical ablation: eTIV / ASF ---
#
# The reasoning above ("eTIV is only the normalizer nWBV was already divided by,
# and ASF isn't a brain-volume measure at all") is a real, considered argument
# against including them -- it is NOT being silently overridden here. But Ghiasi
# et al. (2026) report ASF as SVC's single highest-importance feature by
# permutation importance on this exact cohort, and eTIV in their top 3 for both
# models. Those two claims aren't reconcilable by argument alone -- one says the
# columns carry no real signal, the other reports them as the strongest signal
# found. This config exists so 08_baseline_oasis2.ipynb can run BOTH configs
# side by side on the same folds and let the actual OOF numbers on this data
# settle it, rather than deciding it from either argument in isolation.
#
# If eTIV/ASF turn out to help: it likely means ASF/eTIV are acting as a proxy
# for head size / scanner calibration that correlates with the label for reasons
# beyond brain atrophy -- worth understanding (and disclosing) before shipping,
# not just accepting the accuracy gain, since a scanner-correlated feature may
# not generalize to a different clinical site's MRI hardware.
OASIS2_CONFIG_ETIV_ASF = FeatureConfig(
    vol_cols=["nWBV"],
    norm_cols=["nWBV"],
    mmse_col="MMSE",
    demog_cols=["Age", "M/F", "EDUC", "eTIV", "ASF"],
    id_col="Subject ID",
    gender_col="M/F",
    gender_map={"M": 0, "F": 1},
    already_normalized=True,
)

# --- Rate-of-change variant: uses OASIS-2's MR Delay ---
#
# Same 7 base features as OASIS2_CONFIG, plus (via include_rate_features=True in
# build_features) interval_years, nWBV_rate and MMSE_rate. MR Delay in the pairs table
# is present as followup_MR Delay = days since the subject's own baseline scan, which
# IS the baseline->follow-up interval (baseline MR Delay is 0 by definition).
#
# Caveat worth stating in any write-up: interval_years is a time-exposure variable.
# A pair whose follow-up is 5 years out has had more time to convert than one 6 months
# out, so interval_years can correlate with the label for purely mechanical reasons.
# 08_baseline_oasis2.ipynb reports interval_years' stand-alone AUC so this is visible.
OASIS2_CONFIG_RATE = FeatureConfig(
    vol_cols=["nWBV"],
    norm_cols=["nWBV"],
    mmse_col="MMSE",
    demog_cols=["Age", "M/F", "EDUC"],
    id_col="Subject ID",
    gender_col="M/F",
    gender_map={"M": 0, "F": 1},
    already_normalized=True,
    interval_days_col="MR Delay",
)


# ---------------------------------------------------------------------------
# Step 1: bias check (reporting only — does not filter anything)
# ---------------------------------------------------------------------------

def check_missingness_bias(df, config, age_col="baseline_AGE",
                            bins=(50, 60, 70, 80, 90, 105),
                            labels=("50s", "60s", "70s", "80s", "90s+"),
                            warn_threshold_pct=15):
    """
    Buckets subjects by baseline age and reports volumetric-missingness rate
    per bucket. Does not drop any rows — this is a diagnostic only, meant to
    run BEFORE filter_complete_cases(), so a systematic skew is caught and
    documented rather than silently introduced by the filter.

    Returns (bias_table, spread_pct, is_flagged).
    """
    df = df.copy()
    df["_age_bucket"] = pd.cut(df[age_col], bins=list(bins), labels=list(labels), right=False)

    vol_baseline_cols = [f"baseline_{c}" for c in config.vol_cols]
    vol_followup_cols = [f"followup_{c}" for c in config.vol_cols]
    df["_volume_complete"] = df[vol_baseline_cols + vol_followup_cols].notna().all(axis=1)

    bias_table = df.groupby("_age_bucket", observed=True)["_volume_complete"].agg(
        total="count", complete="sum"
    )
    bias_table["missing_rate_pct"] = (1 - bias_table["complete"] / bias_table["total"]) * 100

    spread = bias_table["missing_rate_pct"].max() - bias_table["missing_rate_pct"].min()
    is_flagged = spread > warn_threshold_pct

    return bias_table, spread, is_flagged


def check_missingness_by_group(df, config, group_col, min_rows=30):
    """
    Same volumetric-missingness diagnostic as check_missingness_bias(), but
    bucketed by an arbitrary categorical column instead of age.

    WHY THIS EXISTS: the ADNI age-bucket bias check fires at ~22pp spread, but
    the pattern is non-monotonic and points the "wrong" way — missingness is
    HIGHEST in the 50s/60s buckets (64.6%/68.7%) and LOWEST in the 70s/80s
    (51.8%/46.4%). That is not what age-driven dropout looks like. The more
    likely driver is study phase: the volumetric columns come from the
    ADNI1-era UCSFFSX tables, and different ADNI protocols enrolled different
    age profiles, so age is probably acting as a proxy for protocol.

    Run this with group_col="baseline_ORIGPROT" (and/or "baseline_COLPROT")
    against the *pairs* table BEFORE filtering. If missingness separates
    cleanly by protocol, describe the limitation as "volumetric coverage
    varies by ADNI phase" rather than "varies by age" — accurate, and much
    easier to defend.

    Buckets with fewer than min_rows rows are reported but marked low_n, since
    small buckets (e.g. ADNI's 90s+ age bucket, n=39) produce noisy rates that
    should not drive conclusions.

    Returns (table, spread_pct) over sufficiently-large buckets only.
    """
    if group_col not in df.columns:
        raise KeyError(
            f"'{group_col}' not in the pairs table. Available protocol-like "
            f"columns: {[c for c in df.columns if 'PROT' in c.upper()]}"
        )

    df = df.copy()
    vol_baseline_cols = [f"baseline_{c}" for c in config.vol_cols]
    vol_followup_cols = [f"followup_{c}" for c in config.vol_cols]
    df["_volume_complete"] = df[vol_baseline_cols + vol_followup_cols].notna().all(axis=1)

    table = df.groupby(group_col, observed=True)["_volume_complete"].agg(
        total="count", complete="sum"
    )
    table["missing_rate_pct"] = (1 - table["complete"] / table["total"]) * 100
    table["low_n"] = table["total"] < min_rows

    reliable = table[~table["low_n"]]["missing_rate_pct"]
    spread = (reliable.max() - reliable.min()) if len(reliable) > 1 else 0.0

    return table.sort_values("total", ascending=False), spread


# ---------------------------------------------------------------------------
# Step 2: complete-case filtering (Option A), as three explicit sub-steps
# ---------------------------------------------------------------------------

def filter_complete_cases(df, config, verbose=True):
    """
    Three-step complete-case filter: volumes -> MMSE -> demographics.

    KNOWN LIMITATION (ADNI, measured in 05_features_adni.ipynb): most of the
    loss is at the volume step, and the retained count depends on which pair
    table is supplied (the pre-fix table retained 44.3%, 10,007 -> 4,435).
    Quote the printed counts for the table actually in use, not a pinned
    number. Volumetric missingness varies across baseline-age buckets by
    ~22 percentage points (46-69%), but NOT monotonically with age — it is
    highest in the 50s/60s and lowest in the 70s/80s, which is the opposite of
    age-driven dropout. Run check_missingness_by_group(df, config,
    "baseline_ORIGPROT") to test the more likely explanation: that coverage
    tracks ADNI study phase (the volumes come from ADNI1-era UCSFFSX tables)
    and age is only a proxy for it. State whichever the data supports as the
    limitation alongside any model built from this output.

    Returns (filtered_df, counts_dict) where counts_dict records how many
    pairs each step cost, for a printable/loggable waterfall.
    """
    counts = {"start": len(df)}
    running = df.copy()

    vol_baseline_cols = [f"baseline_{c}" for c in config.vol_cols]
    vol_followup_cols = [f"followup_{c}" for c in config.vol_cols]
    running = running[running[vol_baseline_cols + vol_followup_cols].notna().all(axis=1)]
    counts["after_volume_filter"] = len(running)

    mmse_cols = [f"baseline_{config.mmse_col}", f"followup_{config.mmse_col}"]
    running = running[running[mmse_cols].notna().all(axis=1)]
    counts["after_mmse_filter"] = len(running)

    demog_baseline_cols = [f"baseline_{c}" for c in config.demog_cols]
    running = running[running[demog_baseline_cols].notna().all(axis=1)]
    counts["after_demographics_filter"] = len(running)

    counts["final_pairs"] = len(running)
    counts["final_subjects"] = running[config.id_col].nunique()
    counts["retained_pct"] = round(counts["final_pairs"] / counts["start"] * 100, 1)

    if verbose:
        print(f"Complete-case filtering ({config.id_col}):")
        print(f"  Start:                 {counts['start']}")
        print(f"  After volume filter:   {counts['after_volume_filter']}")
        print(f"  After MMSE filter:     {counts['after_mmse_filter']}")
        print(f"  After demographics:    {counts['after_demographics_filter']}")
        print(f"  Final: {counts['final_pairs']} pairs, {counts['final_subjects']} subjects "
              f"({counts['retained_pct']}% retained)")

    return running.reset_index(drop=True), counts


# ---------------------------------------------------------------------------
# Step 3: ICV normalization
# ---------------------------------------------------------------------------

def normalize_volumes(df, config, icv_col="ICV"):
    """
    For each column in config.norm_cols, produce a *_norm column, separately
    for baseline and follow-up.

    - config.already_normalized=False (ADNI): divides by ICV.
    - config.already_normalized=True (OASIS-2): copies the column straight
      through — OASIS-2's nWBV is already a head-size-normalized measure
      (OASIS did the ICV-division at the source), so dividing it by eTIV
      again would double-normalize it, which is wrong, not just redundant.
    """
    if not config.norm_cols:
        return df.copy()

    df = df.copy()
    for col in config.norm_cols:
        if config.already_normalized:
            df[f"baseline_{col}_norm"] = df[f"baseline_{col}"]
            df[f"followup_{col}_norm"] = df[f"followup_{col}"]
        else:
            df[f"baseline_{col}_norm"] = df[f"baseline_{col}"] / df[f"baseline_{icv_col}"]
            df[f"followup_{col}_norm"] = df[f"followup_{col}"] / df[f"followup_{icv_col}"]
    return df


# ---------------------------------------------------------------------------
# Step 4: delta features
# ---------------------------------------------------------------------------

def compute_deltas(df, config):
    """Follow-up minus baseline, for each normalized volume column plus MMSE."""
    df = df.copy()
    for col in config.norm_cols:
        df[f"{col}_delta"] = df[f"followup_{col}_norm"] - df[f"baseline_{col}_norm"]
    df["MMSE_delta"] = df[f"followup_{config.mmse_col}"] - df[f"baseline_{config.mmse_col}"]
    return df


# ---------------------------------------------------------------------------
# Step 4b: visit interval + rate-of-change features (added after critical
# review: raw deltas don't distinguish "shrank a lot over 3 years" from
# "shrank the same amount in 3 months" — Ghiasi et al.'s own feature set
# includes rate-of-change and visit-interval terms for exactly this reason).
# ---------------------------------------------------------------------------

def compute_visit_interval(df, config, min_interval_days=1):
    """
    Adds `interval_years`: time between baseline and follow-up visit.

    - If config.date_col is set (ADNI: "EXAMDATE_x"): computed from
      followup_{date_col} - baseline_{date_col}.
    - Elif config.interval_days_col is set (future OASIS-2 use, e.g.
      "MR Delay"): computed directly from followup_{interval_days_col}
      (days since the subject's own baseline scan).
    - Else: returns df unchanged (no interval column added) — callers must
      check for "interval_years" in the result before using it.

    Rows with interval_years <= 0 (same-day duplicate, bad data, or a data
    entry error) are NOT silently kept — they'd produce infinite or
    wildly unstable rate-of-change values. They are flagged and can be
    dropped by the caller; this function reports the count rather than
    dropping them itself, so the decision is visible.
    """
    df = df.copy()

    if config.date_col is not None:
        base_dates = pd.to_datetime(df[f"baseline_{config.date_col}"], errors="coerce")
        follow_dates = pd.to_datetime(df[f"followup_{config.date_col}"], errors="coerce")
        interval_days = (follow_dates - base_dates).dt.days
    elif config.interval_days_col is not None:
        interval_days = df[f"followup_{config.interval_days_col}"]
    else:
        return df

    df["interval_years"] = interval_days / 365.25

    n_bad = (df["interval_years"] <= (min_interval_days / 365.25)).sum()
    n_missing = df["interval_years"].isna().sum()
    if n_bad > 0 or n_missing > 0:
        print(f"WARNING: {n_bad} pairs have interval_years <= 0 (or a near-zero interval) "
              f"and {n_missing} have a missing/unparseable date -- these will produce "
              f"unreliable rate-of-change values. They are NOT dropped here; filter them "
              f"explicitly (e.g. df = df[df['interval_years'] > 0]) before computing rates.")

    return df


def compute_rate_of_change(df, config):
    """
    Adds `{col}_rate` for each normalized volume column plus MMSE: the delta
    (already computed by compute_deltas) divided by interval_years. Must be
    called AFTER compute_deltas() and compute_visit_interval().

    Rows with interval_years <= 0 get NaN here rather than inf -- silently
    producing inf would poison any model or scaler touching this column.
    """
    df = df.copy()
    if "interval_years" not in df.columns:
        raise KeyError("interval_years not found -- call compute_visit_interval() first.")

    safe_interval = df["interval_years"].where(df["interval_years"] > 0, np.nan)

    for col in config.norm_cols:
        df[f"{col}_rate"] = df[f"{col}_delta"] / safe_interval
    df["MMSE_rate"] = df["MMSE_delta"] / safe_interval

    return df


# ---------------------------------------------------------------------------
# Step 5: gender encoding
# ---------------------------------------------------------------------------

def encode_gender(df, config, verbose=True):
    """
    Maps config.gender_col (baseline_ prefixed) to 0/1 using config.gender_map.
    Prints unmapped-value warnings loudly rather than silently producing NaN.
    """
    if config.gender_col is None:
        return df.copy()

    df = df.copy()
    col = f"baseline_{config.gender_col}"
    encoded_col = f"baseline_{config.gender_col}_encoded"

    if verbose:
        print(f"{col} unique values:", df[col].unique())

    df[encoded_col] = df[col].map(config.gender_map)

    unmapped = df[encoded_col].isna().sum()
    if unmapped > 0:
        print(f"WARNING: {unmapped} values in {col} did not match gender_map "
              f"{config.gender_map} — extend the map before trusting this column.")
    elif verbose:
        print(f"All values mapped cleanly using {config.gender_map}.")

    return df


# ---------------------------------------------------------------------------
# Step 6: final assembly
# ---------------------------------------------------------------------------

def assemble_feature_vector(df, config, include_rate_features=False):
    """
    Final column selection: normalized baseline volumes + baseline MMSE +
    deltas + demographics + id + label. No raw un-normalized volumes, no
    CDR/CDGLOBAL, no follow-up diagnosis columns — all excluded upstream
    during labeling (see labeling.py / 03-04_labeling_*.ipynb).

    include_rate_features=True additionally includes interval_years and
    {col}_rate / MMSE_rate (see compute_visit_interval / compute_rate_of_change).
    Like the plain deltas, these depend on the follow-up visit's date and are
    NOT baseline-only/prospective features — 09_fusion_model.ipynb's
    baseline-only comparison (Robustness Check A) must exclude them the same
    way it excludes *_delta.
    """
    feature_cols = (
        [f"baseline_{c}_norm" for c in config.norm_cols]
        + [f"baseline_{config.mmse_col}"]
        + [f"{c}_delta" for c in config.norm_cols]
        + ["MMSE_delta"]
    )

    if include_rate_features:
        if "interval_years" not in df.columns:
            raise KeyError(
                "include_rate_features=True but interval_years not found -- run "
                "compute_visit_interval() and compute_rate_of_change() before assembling."
            )
        feature_cols += ["interval_years"] + [f"{c}_rate" for c in config.norm_cols] + ["MMSE_rate"]

    for c in config.demog_cols:
        if c == config.gender_col:
            feature_cols.append(f"baseline_{c}_encoded")
        else:
            feature_cols.append(f"baseline_{c}")

    final_cols = [config.id_col] + feature_cols + ["label"]
    return df[final_cols].copy(), feature_cols


# ---------------------------------------------------------------------------
# Cross-sectional (single-visit) feature pipeline — Section 8.3
#
# Parallel to the pair-based functions above, but operating on UNPREFIXED
# columns (a single-visit row has "Hippocampus", not "baseline_Hippocampus"
# / "followup_Hippocampus" — there is no follow-up). No deltas, no rate
# features, since neither exists on a single visit. Reuses the SAME
# FeatureConfig objects (ADNI_CONFIG / OASIS2_CONFIG) — vol_cols, norm_cols,
# mmse_col, demog_cols, gender_col, gender_map all apply identically; only
# the column-prefix convention differs.
# ---------------------------------------------------------------------------

def filter_complete_cases_cross_sectional(df, config, verbose=True):
    """
    Complete-case filter for single-visit rows: volumes -> MMSE ->
    demographics, same three-step structure and reporting style as
    filter_complete_cases(), but no baseline_/followup_ prefixes.
    """
    counts = {"start": len(df)}
    running = df.copy()

    running = running[running[config.vol_cols].notna().all(axis=1)]
    counts["after_volume_filter"] = len(running)

    running = running[running[config.mmse_col].notna()]
    counts["after_mmse_filter"] = len(running)

    running = running[running[config.demog_cols].notna().all(axis=1)]
    counts["after_demographics_filter"] = len(running)

    counts["final_rows"] = len(running)
    counts["final_subjects"] = running[config.id_col].nunique()
    counts["retained_pct"] = round(counts["final_rows"] / counts["start"] * 100, 1)

    if verbose:
        print(f"Complete-case filtering, cross-sectional ({config.id_col}):")
        print(f"  Start:                 {counts['start']}")
        print(f"  After volume filter:   {counts['after_volume_filter']}")
        print(f"  After MMSE filter:     {counts['after_mmse_filter']}")
        print(f"  After demographics:    {counts['after_demographics_filter']}")
        print(f"  Final: {counts['final_rows']} rows, {counts['final_subjects']} subjects "
              f"({counts['retained_pct']}% retained)")

    return running.reset_index(drop=True), counts


def normalize_volumes_cross_sectional(df, config, icv_col="ICV"):
    """Same ICV-normalization logic as normalize_volumes(), unprefixed columns."""
    if not config.norm_cols:
        return df.copy()
    df = df.copy()
    for col in config.norm_cols:
        if config.already_normalized:
            df[f"{col}_norm"] = df[col]
        else:
            df[f"{col}_norm"] = df[col] / df[icv_col]
    return df


def encode_gender_cross_sectional(df, config, verbose=True):
    """Same mapping logic as encode_gender(), unprefixed column."""
    if config.gender_col is None:
        return df.copy()
    df = df.copy()
    col = config.gender_col
    encoded_col = f"{col}_encoded"
    if verbose:
        print(f"{col} unique values:", df[col].unique())
    df[encoded_col] = df[col].map(config.gender_map)
    unmapped = df[encoded_col].isna().sum()
    if unmapped > 0:
        print(f"WARNING: {unmapped} values in {col} did not match gender_map "
              f"{config.gender_map} — extend the map before trusting this column.")
    elif verbose:
        print(f"All values mapped cleanly using {config.gender_map}.")
    return df


def assemble_cross_sectional_features(df, config, label_col="stage_encoded"):
    """
    Final column selection for the cross-sectional model: normalized volumes
    + MMSE + demographics. No deltas (none exist on a single visit) — this
    is the key difference from assemble_feature_vector().
    """
    feature_cols = [f"{c}_norm" for c in config.norm_cols] + [config.mmse_col]

    for c in config.demog_cols:
        if c == config.gender_col:
            feature_cols.append(f"{c}_encoded")
        else:
            feature_cols.append(c)

    final_cols = [config.id_col] + feature_cols + [label_col]
    return df[final_cols].copy(), feature_cols


def build_cross_sectional_features(df, config, label_col="stage_encoded", verbose=True):
    """
    Runs the full cross-sectional pipeline: complete-case filter -> ICV
    normalize -> gender encode -> assemble. Returns (feature_df,
    feature_cols, filter_counts). No bias-check step here (unlike
    build_features()) — add one if the same age-bucket missingness concern
    turns out to apply to this row set; not assumed to carry over from the
    pairs-based analysis without checking.
    """
    df_complete, counts = filter_complete_cases_cross_sectional(df, config, verbose=verbose)
    df_complete = normalize_volumes_cross_sectional(df_complete, config)
    df_complete = encode_gender_cross_sectional(df_complete, config, verbose=verbose)
    df_features, feature_cols = assemble_cross_sectional_features(df_complete, config, label_col=label_col)

    null_counts = df_features.isnull().sum()
    if null_counts.sum() > 0:
        print("WARNING: nulls remain in the final feature table after filtering:")
        print(null_counts[null_counts > 0])
    elif verbose:
        print("Final feature table has no nulls.")

    return df_features, feature_cols, counts


# ---------------------------------------------------------------------------
# Convenience: run the full pipeline in one call
# ---------------------------------------------------------------------------

def build_features(df, config, run_bias_check=True, verbose=True, age_col="baseline_AGE",
                    include_rate_features=False):
    """
    Runs the full Section 6 pipeline: bias check -> filter -> normalize ->
    deltas -> [visit interval + rate-of-change, if requested] -> gender
    encode -> assemble. Returns (feature_df, feature_cols, filter_counts,
    bias_check_result).

    age_col defaults to ADNI's casing ("baseline_AGE"). OASIS-2 uses
    "baseline_Age" — pass it explicitly for that dataset, e.g.
    build_features(df, OASIS2_CONFIG, age_col="baseline_Age").

    include_rate_features=True adds interval_years and {col}_rate/MMSE_rate
    (requires config.date_col or config.interval_days_col to be set — raises
    if neither is configured, rather than silently skipping the request).
    Rows with a non-positive or missing interval are dropped here (with the
    count reported) rather than left to poison the rate columns with NaN/inf,
    since this filter must run before any downstream complete-case check
    would otherwise treat those NaNs as ordinary missingness.

    bias_check_result is None if run_bias_check=False or if age_col isn't
    found in df (a KeyError is caught and reported rather than crashing).
    """
    bias_result = None
    if run_bias_check:
        try:
            bias_table, spread, flagged = check_missingness_bias(df, config, age_col=age_col)
            bias_result = {"table": bias_table, "spread_pct": spread, "flagged": flagged}
            if verbose:
                print(f"Bias check spread: {spread:.1f} percentage points "
                      f"({'FLAGGED — document as limitation' if flagged else 'looks safe'})")
        except KeyError as e:
            if verbose:
                print(f"Bias check skipped (column not found: {e}) — run it manually with the correct age_col.")

    df_complete, counts = filter_complete_cases(df, config, verbose=verbose)
    df_complete = normalize_volumes(df_complete, config)
    df_complete = compute_deltas(df_complete, config)

    if include_rate_features:
        if config.date_col is None and config.interval_days_col is None:
            raise ValueError(
                "include_rate_features=True but this config has neither date_col nor "
                "interval_days_col set -- add one to the FeatureConfig before requesting rates."
            )
        df_complete = compute_visit_interval(df_complete, config)
        n_before = len(df_complete)
        df_complete = df_complete[df_complete["interval_years"] > 0].reset_index(drop=True)
        n_dropped = n_before - len(df_complete)
        if n_dropped > 0 and verbose:
            print(f"Dropped {n_dropped} pairs with non-positive/missing interval_years "
                  f"before computing rate-of-change features.")
        counts["after_interval_filter"] = len(df_complete)
        df_complete = compute_rate_of_change(df_complete, config)

    df_complete = encode_gender(df_complete, config, verbose=verbose)
    df_features, feature_cols = assemble_feature_vector(
        df_complete, config, include_rate_features=include_rate_features
    )

    # IMPORTANT: final_pairs/final_subjects/retained_pct must reflect the
    # actual output, not just the state after filter_complete_cases(). The
    # interval filter above (when include_rate_features=True) can drop
    # additional rows; if these three values weren't refreshed here, they'd
    # silently understate what got dropped -- exactly the kind of stale
    # count a reproduction-check assertion downstream would trust blindly.
    counts["final_pairs"] = len(df_features)
    counts["final_subjects"] = df_features[config.id_col].nunique()
    counts["retained_pct"] = round(counts["final_pairs"] / counts["start"] * 100, 1)

    null_counts = df_features.isnull().sum()
    if null_counts.sum() > 0:
        print("WARNING: nulls remain in the final feature table after filtering:")
        print(null_counts[null_counts > 0])
    elif verbose:
        print("Final feature table has no nulls.")

    return df_features, feature_cols, counts, bias_result