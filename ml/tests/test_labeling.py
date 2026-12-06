"""Tests for ml/src/labeling.py: stage labels and baseline->follow-up pair construction.

The pair tests exist because the old inline `base = g.iloc[0]` rule silently used a
screening visit with no MRI volumes as the baseline, which removed every ADNI2 subject
from the pair/fusion model.
"""
import pandas as pd
import pytest

import labeling


def _visit(rid, date, cdr, hippo=None, mmse=27):
    return {"RID": rid, "EXAMDATE_x": date, "CDGLOBAL": cdr,
            "Hippocampus": hippo, "MMSCORE": mmse}


def test_baseline_is_first_visit_with_complete_measurements():
    df = pd.DataFrame([
        _visit(1, "2020-01-01", 0.5, hippo=None),   # screening: CDR but no MRI
        _visit(1, "2020-06-01", 0.5, hippo=7000),   # first usable baseline
        _visit(1, "2021-06-01", 1.0, hippo=6800),
    ])
    pairs = labeling.build_pairs(df, baseline_required=["Hippocampus"], verbose=False)

    assert len(pairs) == 1
    assert pairs.iloc[0]["baseline_EXAMDATE_x"] == "2020-06-01"
    assert pairs.iloc[0]["followup_EXAMDATE_x"] == "2021-06-01"
    assert pairs.iloc[0]["baseline_Hippocampus"] == 7000
    assert pairs.iloc[0]["label"] == 1


def test_first_visit_rule_is_still_available_for_oasis():
    df = pd.DataFrame([
        _visit(1, "2020-01-01", 0.0, hippo=None),
        _visit(1, "2021-01-01", 0.5, hippo=7000),
    ])
    pairs = labeling.build_pairs(df, baseline_required=None, verbose=False)
    assert len(pairs) == 1
    assert pairs.iloc[0]["baseline_EXAMDATE_x"] == "2020-01-01"


def test_subject_without_a_usable_baseline_contributes_no_pairs(capsys):
    df = pd.DataFrame([
        _visit(1, "2020-01-01", 0.0, hippo=None),
        _visit(1, "2021-01-01", 0.5, hippo=None),
    ])
    pairs = labeling.build_pairs(df, baseline_required=["Hippocampus"])
    assert pairs.empty
    assert "1 subjects had no visit with a complete baseline" in capsys.readouterr().out


def test_label_is_rise_only_and_every_pair_looks_forward():
    df = pd.DataFrame([
        _visit(1, "2020-01-01", 0.5, hippo=7000),
        _visit(1, "2021-01-01", 1.0, hippo=6800),   # rise -> 1
        _visit(1, "2022-01-01", 0.5, hippo=6500),   # fall -> 0
    ])
    pairs = labeling.build_pairs(df, baseline_required=["Hippocampus"], verbose=False)
    assert list(pairs["label"]) == [1, 0]
    assert (pd.to_datetime(pairs["followup_EXAMDATE_x"])
            > pd.to_datetime(pairs["baseline_EXAMDATE_x"])).all()


def test_undated_rows_are_dropped_and_counted(capsys):
    df = pd.DataFrame([
        _visit(1, "2020-01-01", 0.5, hippo=7000),
        _visit(1, None, 1.0, hippo=6900),
        _visit(1, "2021-01-01", 1.0, hippo=6800),
    ])
    pairs = labeling.build_pairs(df, baseline_required=["Hippocampus"])
    assert len(pairs) == 1
    assert "Dropped 1 rows with no usable EXAMDATE_x" in capsys.readouterr().out


def test_pair_count_matches_rows_minus_subjects_when_nothing_is_missing():
    rows = []
    for rid in (1, 2):
        for i, date in enumerate(("2020-01-01", "2021-01-01", "2022-01-01")):
            rows.append(_visit(rid, date, 0.5 + i * 0.5, hippo=7000 - i * 100))
    df = pd.DataFrame(rows)
    pairs = labeling.build_pairs(df, baseline_required=["Hippocampus"], verbose=False)
    assert len(pairs) == len(df) - df["RID"].nunique()


@pytest.mark.parametrize("cdr,expected", [(0, "Normal"), (0.5, "MCI"), (1, "Alzheimer's-consistent"),
                                          (2, "Alzheimer's-consistent"), (float("nan"), None), (-1, None)])
def test_cdr_to_stage(cdr, expected):
    assert labeling.cdr_to_stage(cdr) == expected
