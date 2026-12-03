"""
backend/scripts/check_oasis_scans.py: end-to-end sanity check on the OASIS-2 scans you already processed.
FastSurfer volumes -> ICV proxy -> ADNI stage + risk models, compared with the recorded CDR. Each scan is scored twice:
  proxy ICV  (what the app will do)      and      true ICV from OASIS eTIV (what the proxy costs you)

n is about 13, so this is a SANITY CHECK of the whole chain on a different cohort, not a validation or an accuracy figure.

Usage (repo root, venv311):
  python backend/scripts/check_oasis_scans.py [extraction_results.csv] [oasis2_clean.csv | demographics.xlsx]
Needs columns in the second file: MRI ID, Age, M/F, EDUC, MMSE, CDR, eTIV
"""
import os
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
os.environ.setdefault("ML_SRC_PATH", str(ROOT / "ml" / "src"))
from app.services.scoring import InputValidationError, SchemaMismatchError, ScoringService, VisitInput  # noqa: E402
import labeling  # noqa: E402

META_COLS = ["MRI ID", "Age", "M/F", "EDUC", "MMSE", "CDR", "eTIV"]


def load_meta(path) -> pd.DataFrame:
    d = pd.read_excel(path) if str(path).lower().endswith((".xlsx", ".xls")) else pd.read_csv(path)
    missing = [c for c in META_COLS if c not in d.columns]
    if missing:
        raise KeyError(f"{path}: missing columns {missing}. Columns present: {list(d.columns)}")
    return d[META_COLS].drop_duplicates("MRI ID")


def run_check(svc: ScoringService, results: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    rows = []
    m = results[results["status"] == "ok"].merge(meta, on="MRI ID", how="left")
    for r in m.to_dict("records"):
        row = {"MRI ID": r["MRI ID"], "sex": r["M/F"], "age": r["Age"], "CDR": r["CDR"]}
        if any(pd.isna(r[k]) for k in ("Age", "M/F", "EDUC", "MMSE", "CDR", "eTIV")):
            rows.append({**row, "note": "missing demographics"}); continue
        row["recorded_stage"] = labeling.cdr_to_stage(float(r["CDR"]))
        v = VisitInput(hippocampus_mm3=r["Hippocampus"], ventricles_mm3=r["Ventricles_lateral"], entorhinal_mm3=r["Entorhinal_DKT"],
                       mask_vol_mm3=r["MaskVol"], mmse=r["MMSE"], age=r["Age"], sex=r["M/F"], education_years=r["EDUC"],
                       volume_source="fastsurfer")
        try:
            a = svc.analyze(v)                                                    # ICV from the proxy
            b = svc.analyze(replace(v, icv_mm3=float(r["eTIV"]) * 1000.0))        # true ICV
        except (InputValidationError, SchemaMismatchError) as e:
            rows.append({**row, "note": f"{type(e).__name__}: {e}"}); continue
        pr = a["stage"]["probabilities"]
        row.update({"stage_proxy_icv": a["stage"]["label"], "p_normal": pr["Normal"], "p_mci": pr["MCI"], "p_ad": pr["Alzheimer's-consistent"],
                    "borderline": a["stage"]["borderline"], "stage_true_icv": b["stage"]["label"],
                    "risk2y_proxy": (a["risk"].get("probability") or {}).get("2"), "risk2y_true": (b["risk"].get("probability") or {}).get("2"),
                    "n_flags": len(a["flags"]), "note": ""})
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> None:
    ok = df.dropna(subset=["stage_proxy_icv"]) if "stage_proxy_icv" in df else df.iloc[0:0]
    print(f"\nscored {len(ok)} of {len(df)} scans")
    if ok.empty:
        return
    idx = {s: i for i, s in enumerate(labeling.STAGE_ORDER)}
    for col in ("stage_proxy_icv", "stage_true_icv"):
        hit = (ok[col] == ok["recorded_stage"]).sum()
        near = sum(abs(idx[a] - idx[b]) == 1 for a, b in zip(ok[col], ok["recorded_stage"]))
        far = sum(abs(idx[a] - idx[b]) == 2 for a, b in zip(ok[col], ok["recorded_stage"]))
        print(f"{col:16s}: matches the recorded stage for {hit}/{len(ok)}; one stage off for {near}; two stages off for {far}")
    print("same stage with proxy ICV and true ICV for", int((ok["stage_proxy_icv"] == ok["stage_true_icv"]).sum()), "of", len(ok))
    print("\nrecorded stage (rows) vs predicted with proxy ICV (columns):")
    print(pd.crosstab(ok["recorded_stage"], ok["stage_proxy_icv"]).to_string())
    print("\nSmall n: do not quote an accuracy from this. Look for crashes, absurd flags, and confident misses.")


def main(argv):
    res_path = Path(argv[0]) if argv else next((p for p in (ROOT / "ml" / "reports" / "extraction_results.csv",
                                                           ROOT / "ml" / "extraction_results_calibration_batch.csv") if p.exists()), None)
    meta_path = Path(argv[1]) if len(argv) > 1 else ROOT / "ml" / "data" / "interim" / "oasis2_clean.csv"
    if res_path is None or not res_path.exists() or not meta_path.exists():
        sys.exit(f"need the extraction results csv ({res_path}) and demographics ({meta_path}); pass them as arguments")
    svc = ScoringService.from_dir(ROOT / "ml" / "models", icv_proxy_path=str(ROOT / "ml" / "icv_proxy_v1.json"))
    out = run_check(svc, pd.read_csv(res_path), load_meta(meta_path))
    out_path = ROOT / "ml" / "reports" / "oasis_scan_check.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    pd.set_option("display.width", 220)
    show = [c for c in ("MRI ID", "sex", "age", "CDR", "recorded_stage", "stage_proxy_icv", "p_mci", "stage_true_icv", "risk2y_proxy", "note") if c in out]
    print(out[show].round(3).to_string(index=False))
    summarize(out)
    print(f"\nsaved {out_path}")


if __name__ == "__main__":
    main(sys.argv[1:])
