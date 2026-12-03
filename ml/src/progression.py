"""
ml/src/progression.py

"How much has the patient progressed since the baseline visit, and which brain part is changing fastest?"

Rates are made comparable across structures by ranking each one against ADNI patients who did NOT progress
(label 0 in the training pairs): worsening %/year -> percentile among those stable pairs.
  hippocampus, entorhinal : shrinking is worse   ventricles : growing is worse   MMSE : falling is worse
Reference file is built once from the TRAINING pairs only:   python progression.py build

Limits (written into the reference file too):
  * ADNI pairs normalise each visit by that visit's own ICV; the app reuses the baseline ICV, so app changes carry
    less ICV noise than the reference. Percentiles are therefore slightly conservative.
  * Segmentation noise between two scans is not measured here. Intervals under MIN_INTERVAL_YEARS are not ranked.
  * 'stable' = no CDR increase between those two ADNI visits; it includes many MCI patients.
"""
from __future__ import annotations

import json
import os
import sys
from typing import Mapping, Optional

import numpy as np
import pandas as pd

STRUCTURES = {"Hippocampus": -1.0, "Ventricles": +1.0, "Entorhinal": -1.0}   # +1: growth is worsening, -1: loss is worsening
MIN_INTERVAL_YEARS = 0.5
FASTER_THAN_MOST = 75.0
MUCH_FASTER = 95.0
GRID = np.arange(0, 101)


def worsening_pct_per_year(base: float, cur: float, interval_years: float, sign: float) -> float:
    return sign * (cur - base) / base * 100.0 / interval_years


def percentile_of(value: float, quantiles) -> float:
    """Percentile (0-100) of `value` within a reference given as its 0..100th percentile values (ascending)."""
    return float(np.interp(value, np.asarray(quantiles, float), GRID))


def speed_label(p: float) -> str:
    if p >= MUCH_FASTER:
        return "much faster than stable patients"
    if p >= FASTER_THAN_MOST:
        return "faster than most stable patients"
    return "within the range of stable patients"


def build_reference(pairs_csv: str, out_json: Optional[str] = None, min_interval: float = MIN_INTERVAL_YEARS) -> dict:
    d = pd.read_csv(pairs_csv)
    need = ["label", "interval_years", "MMSE_delta"] + [f"baseline_{s}_norm" for s in STRUCTURES] + [f"{s}_delta" for s in STRUCTURES]
    missing = [c for c in need if c not in d.columns]
    if missing:
        raise KeyError(f"{pairs_csv}: missing columns {missing}")
    d = d.dropna(subset=need)
    d = d[d["interval_years"] >= min_interval]
    groups = {}
    for name, g in (("stable", d[d["label"] == 0]), ("progressed", d[d["label"] == 1])):
        if len(g) < 30:
            raise ValueError(f"only {len(g)} {name} pairs with interval >= {min_interval} y: too few for a reference")
        entry = {"n_pairs": int(len(g)), "n_subjects": int(g["RID"].nunique()) if "RID" in g.columns else None, "worsening_pct_per_year": {}}
        for s, sign in STRUCTURES.items():
            v = sign * g[f"{s}_delta"] / g[f"baseline_{s}_norm"] * 100.0 / g["interval_years"]
            entry["worsening_pct_per_year"][s] = np.percentile(v, GRID).round(4).tolist()
        entry["mmse_points_lost_per_year"] = np.percentile(-g["MMSE_delta"] / g["interval_years"], GRID).round(4).tolist()
        groups[name] = entry
    ref = {"name": "progression_reference_v1", "source": os.path.basename(pairs_csv), "min_interval_years": min_interval,
           "groups": groups,
           "notes": ["built from TRAINING pairs only", "ADNI pairs use per-visit ICV; the app reuses baseline ICV",
                     "stable = no CDR increase between the two visits (includes many MCI patients)",
                     "pairs from the same subject are not independent; percentiles are descriptive"]}
    if out_json:
        os.makedirs(os.path.dirname(out_json) or ".", exist_ok=True)
        json.dump(ref, open(out_json, "w"))
    return ref


def compare_visits(base: Mapping[str, float], cur: Mapping[str, float], interval_years: float,
                   reference: Optional[dict] = None, min_interval: float = MIN_INTERVAL_YEARS) -> dict:
    """base/cur: {'Hippocampus': norm, 'Ventricles': norm, 'Entorhinal': norm, 'mmse': points}. Volumes must already be
    normalised by the SAME ICV (the app uses the baseline ICV for every visit)."""
    if interval_years <= 0:
        raise ValueError("interval_years must be positive (is the current visit after the baseline visit?)")
    reliable = interval_years >= min_interval and reference is not None
    stable = reference["groups"]["stable"] if reference else None
    prog = reference["groups"]["progressed"] if reference else None
    warnings = []
    if interval_years < min_interval:
        warnings.append(f"interval of {interval_years:.2f} years is shorter than {min_interval} years: showing absolute changes only, no ranking")
    if reference is None:
        warnings.append("no progression reference loaded: showing absolute changes only, no ranking")

    rows = []
    for s, sign in STRUCTURES.items():
        b, c = float(base[s]), float(cur[s])
        row = {"structure": s, "change_pct": (c - b) / b * 100.0,
               "worsening_pct_per_year": worsening_pct_per_year(b, c, interval_years, sign)}
        if reliable:
            q = stable["worsening_pct_per_year"][s]
            row["percentile_vs_stable"] = percentile_of(row["worsening_pct_per_year"], q)
            row["percentile_vs_progressed"] = percentile_of(row["worsening_pct_per_year"], prog["worsening_pct_per_year"][s])
            row["speed"] = speed_label(row["percentile_vs_stable"])
        rows.append(row)
    mm = {"baseline": float(base["mmse"]), "current": float(cur["mmse"]), "change": float(cur["mmse"]) - float(base["mmse"]),
          "points_lost_per_year": -(float(cur["mmse"]) - float(base["mmse"])) / interval_years}
    if reliable:
        mm["percentile_vs_stable"] = percentile_of(mm["points_lost_per_year"], stable["mmse_points_lost_per_year"])
        mm["speed"] = speed_label(mm["percentile_vs_stable"])

    fastest = None
    if reliable:
        best = max(rows, key=lambda r: r["percentile_vs_stable"])
        if best["percentile_vs_stable"] >= FASTER_THAN_MOST:
            fastest = best["structure"]
    if not reliable:
        summary = "Rates are not ranked (" + "; ".join(warnings) + ")."
    elif fastest:
        p = next(r for r in rows if r["structure"] == fastest)["percentile_vs_stable"]
        summary = (f"Over {interval_years:.1f} year(s), the {fastest.lower()} is changing fastest relative to stable patients "
                   f"(faster than {p:.0f}% of them).")
    else:
        summary = f"Over {interval_years:.1f} year(s), no structure is changing faster than most stable patients."
    return {"interval_years": interval_years, "reliable": reliable, "structures": rows, "mmse": mm,
            "fastest_structure": fastest, "summary": summary, "warnings": warnings}


if __name__ == "__main__":
    if sys.argv[1:2] == ["build"]:
        r = build_reference("../data/processed/adni_train_val.csv", "../models/progression_reference_v1.json")
        print({k: (v["n_pairs"], v["n_subjects"]) for k, v in r["groups"].items()}, "-> ../models/progression_reference_v1.json")
    else:
        print(__doc__)
