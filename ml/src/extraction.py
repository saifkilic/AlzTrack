"""
ml/src/extraction.py   (starter for the scan -> volumes wrapper; extend into the full ADNIMERGE-schema + ROI overlay step)

What it does (all verified on one OASIS-2 scan, FastSurfer 2.7.0 seg-only, Colab T4):
  convert    : OASIS-2 session folder (Analyze .hdr/.img) -> 3D NIfTI (squeezes the extra length-1 dimension)
  prepare    : convert a list of sessions in one go (for the Colab batch)
  command    : print the FastSurfer command (adds --allow_root automatically when running as root, e.g. Colab)
  run        : run it and log wall-clock time
  volumes    : Hippocampus / lateral Ventricles / Entorhinal(DKT) volumes in mm^3 from the segmentation
  audit      : compare against the ADNI training range -> PASS / WARN / MISSING
  summary    : one scan's volumes + head-size proxies (MaskVol, BrainSegVol, ...) from its output folder
  batch      : run FastSurfer on every .nii.gz in a folder and write ONE csv (volumes, proxies, runtime, status)
  (helper)   : estimate_icv(MaskVol) -> calibrated ICV from icv_proxy_v1.json, with an out-of-range flag
  calibrate  : compare the batch csv with OASIS eTIV/nWBV: correlation, linear fit, leave-one-out error, Bland-Altman
  overlay    : generate 6-panel radiological ROI overlay PNG (Hippocampus, Ventricles, Entorhinal) from T1 + segmentation

Usage (from ml/src):
  python extraction.py convert   <oasis_session_dir> <out.nii.gz>
  python extraction.py prepare   <raw_oasis_root> <out_dir> <MRI ID> [<MRI ID> ...]
  python extraction.py command   <t1.nii.gz> <subject_id> <out_dir> [cpu|cuda]
  python extraction.py run       <t1.nii.gz> <subject_id> <out_dir> [cpu|cuda]
  python extraction.py volumes   <segmentation.mgz>
  python extraction.py audit     <segmentation.mgz> [stats_file] [../data/interim/adni_clean.csv]
  python extraction.py summary   <fastsurfer_subject_dir>
  python extraction.py batch     <nifti_dir> <fs_out_root> <results.csv> [cpu|cuda] [FastSurfer_dir]
  python extraction.py calibrate <results.csv> <demographics.xlsx|oasis2_clean.csv>
  python extraction.py overlay   <t1.nii.gz|orig.mgz> <segmentation.mgz> <out.png>

FINDINGS SO FAR (one scan): seg-only mode writes NO ICV/eTIV. It does write MaskVol (brain-mask volume), BrainSegVol and
BrainSegVolNotVent in the stats header; MaskVol is the candidate head-size proxy and `calibrate` measures how well it tracks
OASIS eTIV. Entorhinal is a voxel count of the DKT cortical label, not FreeSurfer's surface-based volume: expect an offset.
Check flag names against the FastSurfer README for the version you install.
"""
from __future__ import annotations

import glob
import os
import re
import shlex
import subprocess
import sys
import time

import numpy as np

try:
    from overlay import generate_roi_overlay, render_overlay_grid
except ImportError:
    from .overlay import generate_roi_overlay, render_overlay_grid

# FreeSurfer colour-table ids
LABELS = {
    "Hippocampus": [17, 53],              # Left/Right-Hippocampus
    "Ventricles_lateral": [4, 43],        # Left/Right-Lateral-Ventricle
    "Entorhinal_DKT": [1006, 2006],       # ctx-lh/rh-entorhinal  (present in aparc.DKTatlas+aseg)
}
SEG_NAMES = ["aparc.DKTatlas+aseg.deep.withCC.mgz", "aparc.DKTatlas+aseg.deep.mgz"]   # preferred first
STATS_NAMES = ["aseg+DKT.VINN.withCC.stats", "aseg+DKT.VINN.stats"]
PROXY_KEYS = ["MaskVol", "BrainSegVol", "BrainSegVolNotVent", "SupraTentorialVol", "SubCortGrayVol"]


# ----------------------------------------------------------------------------- conversion
def oasis_to_nifti(session_dir, out_path, scan="mpr-1"):
    """OASIS-2 raw scans are Analyze pairs <session>/RAW/mpr-1.nifti.hdr + .img with shape (x, y, z, 1).
    FastSurfer needs 3D, so the length-1 axis is squeezed."""
    import nibabel as nib
    hits = sorted(glob.glob(os.path.join(session_dir, "RAW", f"{scan}*.hdr")))
    if not hits:
        raise FileNotFoundError(f"no {scan}*.hdr under {session_dir}/RAW")
    img = nib.load(hits[0])
    data = np.asarray(img.dataobj).squeeze()
    if data.ndim != 3:
        raise ValueError(f"expected a 3D volume after squeeze, got shape {data.shape}")
    out = nib.Nifti1Image(data, img.affine)
    out.header.set_zooms(img.header.get_zooms()[:3])
    nib.save(out, out_path)
    return out_path


def prepare_sessions(raw_root, out_dir, mri_ids):
    """Convert several sessions; names the files <MRI ID>.nii.gz. Reports missing folders instead of stopping."""
    os.makedirs(out_dir, exist_ok=True)
    done, failed = [], []
    for mid in mri_ids:
        sess = os.path.join(raw_root, mid)
        try:
            oasis_to_nifti(sess, os.path.join(out_dir, f"{mid}.nii.gz"))
            done.append(mid)
        except Exception as e:
            failed.append((mid, f"{type(e).__name__}: {e}"))
    print(f"converted {len(done)}/{len(mri_ids)} -> {out_dir}")
    for mid, why in failed:
        print(f"  FAILED {mid}: {why}")
    return done, failed


def ensure_3d(nifti_path, out_path):
    """If a NIfTI has a trailing length-1 axis, write a squeezed copy and return its path; else return the input."""
    import nibabel as nib
    img = nib.load(nifti_path)
    if len(img.shape) == 3:
        return nifti_path
    data = np.asarray(img.dataobj).squeeze()
    out = nib.Nifti1Image(data, img.affine)
    out.header.set_zooms(img.header.get_zooms()[:3])
    nib.save(out, out_path)
    return out_path


# ----------------------------------------------------------------------------- FastSurfer
def _is_root():
    return hasattr(os, "geteuid") and os.geteuid() == 0


def fastsurfer_command(t1, sid, out_dir, device="cpu", threads=4, fastsurfer_dir="FastSurfer", allow_root=None):
    cmd = [os.path.join(fastsurfer_dir, "run_fastsurfer.sh"), "--t1", t1, "--sid", sid, "--sd", out_dir,
           "--seg_only", "--device", device, "--threads", str(threads)]
    if allow_root or (allow_root is None and _is_root()):      # Colab runs as root; FastSurfer refuses without this
        cmd.append("--allow_root")
    return cmd


def run_timed(cmd, log_csv="../reports/extraction_runtime.csv"):
    os.makedirs(os.path.dirname(log_csv) or ".", exist_ok=True)
    t0 = time.time()
    rc = subprocess.run(cmd).returncode
    secs = time.time() - t0
    new = not os.path.exists(log_csv)
    with open(log_csv, "a") as f:
        if new:
            f.write("command,return_code,seconds\n")
        f.write(f"\"{shlex.join(cmd)}\",{rc},{secs:.1f}\n")
    print(f"return code {rc}, wall-clock {secs / 60:.1f} min -> {log_csv}")
    return rc, secs


# ----------------------------------------------------------------------------- reading outputs
def find_file(folder, names):
    for n in names:
        p = os.path.join(folder, n)
        if os.path.exists(p):
            return p
    return None


def find_segmentation(subject_dir):
    """Always the same file for every scan: the CC-painted segmentation if present, else the plain one."""
    return find_file(os.path.join(subject_dir, "mri"), SEG_NAMES)


def find_stats(subject_dir):
    return find_file(os.path.join(subject_dir, "stats"), STATS_NAMES)


def volumes_from_seg(seg_path):
    """Volumes (mm^3) by counting voxels of each label. Voxel size comes from the file header."""
    import nibabel as nib
    img = nib.load(seg_path)
    data = np.asarray(img.dataobj).astype(int)
    vox = float(np.prod(img.header.get_zooms()[:3]))
    present = set(np.unique(data).tolist())
    out, missing = {}, []
    for name, ids in LABELS.items():
        have = [i for i in ids if i in present]
        if len(have) < len(ids):
            missing.append(f"{name} (labels absent: {[i for i in ids if i not in present]})")
        # Both hemispheres are required: a one-sided count is HALF the structure, so returning
        # it as the total would halve the hippocampus and silently shift the model input.
        # None makes the caller fail loudly with the reason instead.
        out[name] = float(sum((data == i).sum() for i in have) * vox) if len(have) == len(ids) else None
    out["_missing"] = missing
    return out


def stats_measures(stats_path):
    """All '# Measure <id>, <Name>, <description>, <value>, <unit>' header lines -> {Name: value}."""
    out = {}
    if not stats_path or not os.path.exists(stats_path):
        return out
    for line in open(stats_path):
        if line.startswith("# Measure"):
            parts = [p.strip() for p in line[len("# Measure"):].split(",")]
            if len(parts) >= 4:
                try:
                    out[parts[1]] = float(parts[-2])
                except ValueError:
                    pass
    return out


def icv_from_stats(stats_path):
    """True ICV/eTIV if the stats file has one. Seg-only FastSurfer does not write it, so this is normally None."""
    m = stats_measures(stats_path)
    for k in ("EstimatedTotalIntraCranialVol", "eTIV", "IntraCranialVol"):
        if k in m:
            return m[k]
    return None


def scan_summary(subject_dir):
    seg, stats = find_segmentation(subject_dir), find_stats(subject_dir)
    if seg is None:
        raise FileNotFoundError(f"no segmentation in {subject_dir}/mri (looked for {SEG_NAMES})")
    volumes = volumes_from_seg(seg)
    row = {k: v for k, v in volumes.items() if not k.startswith("_")}
    row["_missing"] = volumes["_missing"]      # reason a structure is None, for the caller's error
    meas = stats_measures(stats)
    for k in PROXY_KEYS:
        row[k] = meas.get(k)
    row["ICV_true"] = icv_from_stats(stats)
    row["seg_file"], row["stats_file"] = os.path.basename(seg), os.path.basename(stats) if stats else None
    return row


def estimate_icv(mask_vol, params_path="../icv_proxy_v1.json"):
    """ICV estimate (mm^3) from the brain-mask volume, using the calibrated line stored in icv_proxy_v1.json.
    Returns (icv_mm3, flag). flag is None when the proxy is inside the range the line was fitted on, else a warning string."""
    import json
    p = json.load(open(params_path))
    icv = p["intercept"] + p["slope"] * float(mask_vol)
    lo, hi = p["valid_MaskVol_range_mm3"]
    flag = None if lo <= mask_vol <= hi else (f"MaskVol {mask_vol:,.0f} mm3 is outside the fitted range "
                                              f"[{lo:,.0f}, {hi:,.0f}]: ICV is an extrapolation")
    return icv, flag


def audit(vols, icv, adni_csv=None):
    """PASS/WARN per structure against ADNI training ranges (1st-99th percentile). PASS = inside the range only."""
    rows, ref = [], {}
    if adni_csv and os.path.exists(adni_csv):
        import pandas as pd
        d = pd.read_csv(adni_csv, low_memory=False)
        for col in ("Hippocampus", "Ventricles", "Entorhinal", "ICV"):
            if col in d.columns:
                ref[col] = d[col].dropna().quantile([0.01, 0.99]).tolist()
    mapping = {"Hippocampus": "Hippocampus", "Ventricles_lateral": "Ventricles", "Entorhinal_DKT": "Entorhinal"}
    for k, v in vols.items():
        if k.startswith("_"):
            continue
        col = mapping[k]
        if v is None:
            rows.append((k, "MISSING", "label not found in segmentation")); continue
        if col in ref:
            lo, hi = ref[col]
            rows.append((k, "PASS" if lo <= v <= hi else "WARN", f"{v:,.0f} mm3 vs ADNI p1-p99 [{lo:,.0f}, {hi:,.0f}]"))
        else:
            rows.append((k, "NO-REF", f"{v:,.0f} mm3 (no ADNI reference loaded)"))
    if icv is None:
        rows.append(("ICV", "MISSING", "not written by seg-only mode: use a calibrated proxy (see `calibrate`) or another source"))
    else:
        lo, hi = ref.get("ICV", (None, None))
        rows.append(("ICV", "PASS" if lo is None or lo <= icv <= hi else "WARN", f"{icv:,.0f} mm3"))
    return rows


# ----------------------------------------------------------------------------- batch
def run_batch(nifti_dir, out_root, results_csv, device="cuda", fastsurfer_dir="FastSurfer", threads=4):
    """Runs FastSurfer on every <MRI ID>.nii.gz in nifti_dir, skipping scans that already have a segmentation.
    One row per scan is written to results_csv after EVERY scan, so a disconnect does not lose finished work."""
    import pandas as pd
    files = sorted(p for p in glob.glob(os.path.join(nifti_dir, "*.nii.gz"))
                   if not os.path.basename(p).startswith("_"))      # ignore temp files
    if not files:
        raise FileNotFoundError(f"no .nii.gz files in {nifti_dir}")
    os.makedirs(out_root, exist_ok=True)
    rows = []
    if os.path.exists(results_csv):
        rows = pd.read_csv(results_csv).to_dict("records")
    done = {r["MRI ID"] for r in rows if r.get("status") == "ok"}
    for f in files:
        sid = os.path.basename(f).replace(".nii.gz", "")
        if sid in done:
            print(f"skip {sid} (already ok)"); continue
        sub = os.path.join(out_root, sid)
        row = {"MRI ID": sid, "status": "failed", "seconds": None}
        try:
            os.makedirs(os.path.join(out_root, "_tmp"), exist_ok=True)       # temp 3D copies live here, not in nifti_dir
            t1 = ensure_3d(f, os.path.join(out_root, "_tmp", f"{sid}_3d.nii.gz"))
            t0 = time.time()
            rc = subprocess.run(fastsurfer_command(t1, sid, out_root, device, threads, fastsurfer_dir)).returncode
            row["seconds"] = round(time.time() - t0, 1)
            if rc != 0:
                row["status"] = f"fastsurfer exit {rc}"
            else:
                row.update(scan_summary(sub))
                row["status"] = "ok"
        except Exception as e:
            row["status"] = f"{type(e).__name__}: {e}"
        rows = [r for r in rows if r.get("MRI ID") != sid] + [row]
        pd.DataFrame(rows).to_csv(results_csv, index=False)
        print(f"{sid}: {row['status']} ({row['seconds']} s)")
    return pd.DataFrame(rows)


def _load_reference(path):
    import pandas as pd
    d = pd.read_excel(path) if path.lower().endswith((".xlsx", ".xls")) else pd.read_csv(path)
    return d[["MRI ID", "eTIV", "nWBV", "Group", "M/F", "CDR", "Age"]]


def calibrate(results_csv, reference_path, proxy="MaskVol", report_png=None):
    """How well does the proxy track OASIS eTIV (cm^3 x 1000 = mm^3)? Prints correlation, line, LOO error, Bland-Altman."""
    import pandas as pd
    r = pd.read_csv(results_csv)
    r = r[r["status"] == "ok"].merge(_load_reference(reference_path), on="MRI ID", how="inner")
    n = len(r)
    if n < 5:
        print(f"only {n} usable scans: need at least 5 (ideally 10+)"); return None
    y = r["eTIV"].values * 1000.0
    x = r[proxy].astype(float).values
    corr = np.corrcoef(x, y)[0, 1]
    b, a = np.polyfit(x, y, 1)
    pred = a + b * x
    loo = np.array([np.polyval(np.polyfit(np.delete(x, i), np.delete(y, i), 1), x[i]) for i in range(n)])
    err = (loo - y) / y * 100
    ba_diff = (x - y) / y * 100
    print(f"n = {n} scans | proxy = {proxy}")
    print(f"correlation with eTIV: r = {corr:.3f}  (r^2 = {corr**2:.3f})")
    print(f"fit: eTIV_mm3 = {a:,.0f} + {b:.3f} x {proxy}")
    print(f"leave-one-out error of the fitted ICV: mean abs {np.abs(err).mean():.1f}%, worst {np.abs(err).max():.1f}%")
    print(f"raw proxy vs eTIV (Bland-Altman): bias {ba_diff.mean():+.1f}%, 95% limits "
          f"[{ba_diff.mean() - 1.96 * ba_diff.std(ddof=1):+.1f}%, {ba_diff.mean() + 1.96 * ba_diff.std(ddof=1):+.1f}%]")
    if "BrainSegVolNotVent" in r.columns:
        tissue = r["eTIV"].values * 1000.0 * r["nWBV"].values
        c2 = np.corrcoef(r["BrainSegVolNotVent"].astype(float).values, tissue)[0, 1]
        print(f"brain tissue check: BrainSegVolNotVent vs eTIV x nWBV, r = {c2:.3f}")
    if report_png:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        ax[0].scatter(x / 1000, y / 1000); ax[0].plot(sorted(x / 1000), [(a + b * v * 1000) / 1000 for v in sorted(x / 1000)], "r-")
        ax[0].set_xlabel(f"{proxy} (cm3)"); ax[0].set_ylabel("OASIS eTIV (cm3)"); ax[0].set_title(f"r = {corr:.3f}")
        mean = (x + y) / 2 / 1000
        ax[1].scatter(mean, ba_diff); ax[1].axhline(ba_diff.mean(), c="k"); ax[1].set_xlabel("mean (cm3)")
        ax[1].set_ylabel("proxy - eTIV (% of eTIV)"); ax[1].set_title("Bland-Altman")
        fig.tight_layout(); fig.savefig(report_png, dpi=140); plt.close(fig)
    return {"n": n, "r": corr, "intercept": a, "slope": b, "loo_mean_abs_pct": float(np.abs(err).mean())}


# ----------------------------------------------------------------------------- CLI
def main(argv):
    if len(argv) < 2:
        print(__doc__); return
    cmd, a = argv[0], argv[1:]
    need = {"convert": 2, "prepare": 3, "command": 3, "run": 3, "volumes": 1, "audit": 1, "summary": 1,
            "batch": 3, "calibrate": 2, "overlay": 3}
    if cmd not in need:
        print(__doc__); return
    if len(a) < need[cmd]:
        sys.exit(f"'{cmd}' needs at least {need[cmd]} argument(s). Usage:\n" +
                 "\n".join(l for l in __doc__.splitlines() if l.strip().startswith(f"python extraction.py {cmd}")))
    if cmd == "convert":
        print(oasis_to_nifti(a[0], a[1]))
    elif cmd == "prepare":
        prepare_sessions(a[0], a[1], a[2:])
    elif cmd in ("command", "run"):
        c = fastsurfer_command(a[0], a[1], a[2], a[3] if len(a) > 3 else "cpu")
        print(shlex.join(c))
        if cmd == "run":
            run_timed(c)
    elif cmd == "volumes":
        print({k: (round(v) if isinstance(v, float) else v) for k, v in volumes_from_seg(a[0]).items()})
    elif cmd == "audit":
        vols = volumes_from_seg(a[0])
        icv = icv_from_stats(a[1]) if len(a) > 1 else None
        for r in audit(vols, icv, a[2] if len(a) > 2 else "../data/interim/adni_clean.csv"):
            print(f"{r[1]:8s} {r[0]:20s} {r[2]}")
    elif cmd == "summary":
        for k, v in scan_summary(a[0]).items():
            print(f"{k:22s} {v}")
    elif cmd == "batch":
        run_batch(a[0], a[1], a[2], a[3] if len(a) > 3 else "cuda", a[4] if len(a) > 4 else "FastSurfer")
    elif cmd == "calibrate":
        calibrate(a[0], a[1], report_png=os.path.splitext(a[0])[0] + "_calibration.png")
    elif cmd == "overlay":
        vols = volumes_from_seg(a[1])
        out = generate_roi_overlay(a[0], a[1], a[2], volumes=vols)
        print(f"ROI overlay saved -> {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
