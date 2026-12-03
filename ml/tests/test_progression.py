import json
import numpy as np
import pandas as pd
import pytest
import progression as pg


def make_pairs(path, n=400, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        label = int(rng.random() < 0.3)
        iv = rng.uniform(0.5, 3.0)
        base = {"Hippocampus": 0.0045, "Ventricles": 0.02, "Entorhinal": 0.0019}
        row = {"RID": i // 2, "label": label, "interval_years": iv, "MMSE_delta": rng.normal(-0.3 - 1.2 * label, 1.0) * iv}
        for s, sign in pg.STRUCTURES.items():
            pct_per_year = rng.normal(0.8 + 2.0 * label, 0.8)             # worsening %/year
            row[f"baseline_{s}_norm"] = base[s]
            row[f"{s}_delta"] = sign * pct_per_year / 100 * iv * base[s]
        rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)


@pytest.fixture
def ref(tmp_path):
    make_pairs(tmp_path / "pairs.csv")
    return pg.build_reference(str(tmp_path / "pairs.csv"), str(tmp_path / "ref.json"))


def test_reference_shape_and_monotonic(ref):
    q = ref["groups"]["stable"]["worsening_pct_per_year"]["Hippocampus"]
    assert len(q) == 101 and all(a <= b for a, b in zip(q, q[1:]))
    assert ref["groups"]["progressed"]["n_pairs"] > 30
    # progressors worsen faster than stable patients at the median
    assert ref["groups"]["progressed"]["worsening_pct_per_year"]["Hippocampus"][50] > q[50]


def test_reference_rejects_missing_columns(tmp_path):
    pd.DataFrame({"label": [0, 1]}).to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(KeyError):
        pg.build_reference(str(tmp_path / "bad.csv"))


def test_direction_signs():
    assert pg.worsening_pct_per_year(1.0, 0.95, 1.0, -1.0) == pytest.approx(5.0)      # hippocampus shrinks 5%/yr -> worse
    assert pg.worsening_pct_per_year(1.0, 1.05, 1.0, +1.0) == pytest.approx(5.0)      # ventricles grow 5%/yr -> worse
    assert pg.worsening_pct_per_year(1.0, 1.05, 1.0, -1.0) == pytest.approx(-5.0)     # hippocampus grows -> better


def test_fastest_structure_is_the_one_that_moves_most(ref):
    base = {"Hippocampus": 0.0045, "Ventricles": 0.02, "Entorhinal": 0.0019, "mmse": 27}
    cur = {"Hippocampus": 0.0045 * 0.93, "Ventricles": 0.02 * 1.005, "Entorhinal": 0.0019 * 0.995, "mmse": 26}
    r = pg.compare_visits(base, cur, 1.0, ref)
    assert r["reliable"] and r["fastest_structure"] == "Hippocampus"
    hip = next(x for x in r["structures"] if x["structure"] == "Hippocampus")
    assert hip["change_pct"] == pytest.approx(-7.0) and hip["percentile_vs_stable"] > 95


def test_no_structure_fast_when_nothing_changed(ref):
    base = {"Hippocampus": 0.0045, "Ventricles": 0.02, "Entorhinal": 0.0019, "mmse": 27}
    r = pg.compare_visits(base, dict(base), 1.0, ref)
    assert r["fastest_structure"] is None and "no structure" in r["summary"]


def test_short_interval_is_not_ranked(ref):
    base = {"Hippocampus": 0.0045, "Ventricles": 0.02, "Entorhinal": 0.0019, "mmse": 27}
    cur = {**base, "Hippocampus": 0.0040}
    r = pg.compare_visits(base, cur, 0.2, ref)
    assert not r["reliable"] and r["fastest_structure"] is None
    assert "percentile_vs_stable" not in r["structures"][0] and r["structures"][0]["change_pct"] < 0


def test_visit_must_be_after_baseline(ref):
    base = {"Hippocampus": 1, "Ventricles": 1, "Entorhinal": 1, "mmse": 27}
    with pytest.raises(ValueError):
        pg.compare_visits(base, base, 0.0, ref)
    with pytest.raises(ValueError):
        pg.compare_visits(base, base, -1.0, ref)


def test_works_without_reference():
    base = {"Hippocampus": 1, "Ventricles": 1, "Entorhinal": 1, "mmse": 27}
    r = pg.compare_visits(base, {**base, "Hippocampus": 0.9}, 1.0, None)
    assert not r["reliable"] and r["structures"][0]["change_pct"] == pytest.approx(-10.0)
