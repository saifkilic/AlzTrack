"""FastSurfer vs FreeSurfer (recon-all) agreement for the three model structures.

Both tools write a DKT-labelled volume in FreeSurfer's conformed space, so agreement is
measured by counting the same label ids in each:

    hippocampus  17 / 53      lateral ventricles  4 / 43      entorhinal  1006 / 2006

Reported per structure: bias (FastSurfer - recon-all), 95% limits of agreement, mean absolute
percentage error, and a Bland-Altman plot. This is the check the plan lists as outstanding;
it needs recon-all output, which needs a FreeSurfer licence.

Layout expected (one directory per subject in each root):

    <fastsurfer_root>/<sid>/mri/aparc.DKTatlas+aseg.deep[.withCC].mgz
    <recon_root>/<sid>/mri/aparc+aseg.mgz

Usage:
    python agreement.py --fastsurfer <root> --recon <root> --out ../reports/agreement

`<fastsurfer_root>` is the directory the Colab batch wrote (one `<MRI ID>/mri/...` folder per
scan), and `<recon_root>` is the FreeSurfer subjects dir after `recon-all` (`<sid>/mri/aparc+aseg.mgz`).
Until both exist there is no agreement result to report -- the OASIS eTIV/nWBV calibration
(`extraction.py calibrate`) is a proxy check, not FastSurfer-vs-FreeSurfer agreement.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, asdict
from pathlib import Path

import nibabel as nib
import numpy as np

STRUCTURES: dict[str, tuple[int, ...]] = {
    "hippocampus": (17, 53),
    "ventricles": (4, 43),
    "entorhinal": (1006, 2006),
}

FASTSURFER_SEG_NAMES = ("aparc.DKTatlas+aseg.deep.withCC.mgz", "aparc.DKTatlas+aseg.deep.mgz")
RECON_SEG_NAMES = ("aparc+aseg.mgz",)


def find_seg(subject_dir: str | Path, names: tuple[str, ...]) -> Path:
    for name in names:
        candidate = Path(subject_dir) / "mri" / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"no segmentation ({' or '.join(names)}) under {subject_dir}/mri — "
        f"is the pipeline finished?"
    )


def volume_mm3(seg_path: str | Path, labels: tuple[int, ...]) -> float:
    """Voxel count of `labels` times the voxel volume, in mm^3."""
    img = nib.load(str(seg_path))
    data = np.asanyarray(img.dataobj)
    if data.ndim == 4:
        data = data[..., 0]
    voxel_mm3 = float(np.prod(img.header.get_zooms()[:3]))
    return float(np.isin(data, labels).sum()) * voxel_mm3


@dataclass
class Agreement:
    n: int
    bias_mm3: float          # mean(FastSurfer - recon-all)
    sd_mm3: float
    loa_low_mm3: float       # bias - 1.96 sd
    loa_high_mm3: float
    mean_abs_pct: float      # mean |diff| / recon-all (the reference method)
    r: float                 # Pearson correlation

    def as_row(self) -> dict:
        return asdict(self)


def bland_altman(pairs: list[tuple[float, float]]) -> Agreement:
    """pairs are (fastsurfer, recon_all); bias uses the signed difference."""
    if len(pairs) < 2:
        raise ValueError("at least two subjects are needed for limits of agreement")
    fast = np.array([p[0] for p in pairs], dtype=float)
    recon = np.array([p[1] for p in pairs], dtype=float)
    diff = fast - recon
    mean = (fast + recon) / 2.0
    sd = float(diff.std(ddof=1))
    safe_ref = np.where(recon == 0, np.nan, recon)
    return Agreement(
        n=len(pairs),
        bias_mm3=float(diff.mean()),
        sd_mm3=sd,
        loa_low_mm3=float(diff.mean() - 1.96 * sd),
        loa_high_mm3=float(diff.mean() + 1.96 * sd),
        mean_abs_pct=float(np.nanmean(np.abs(diff) / safe_ref) * 100.0),
        r=float(np.corrcoef(fast, recon)[0, 1]) if fast.std() > 0 and recon.std() > 0 else float("nan"),
    )


def compare_subject(fast_subject_dir: str | Path, recon_subject_dir: str | Path) -> dict[str, tuple[float, float]]:
    """Volumes per structure for one subject, as (fastsurfer_mm3, recon_all_mm3)."""
    fast_seg = find_seg(fast_subject_dir, FASTSURFER_SEG_NAMES)
    recon_seg = find_seg(recon_subject_dir, RECON_SEG_NAMES)
    if nib.load(str(fast_seg)).shape != nib.load(str(recon_seg)).shape:
        raise ValueError(
            f"grid mismatch for {Path(fast_subject_dir).name}: "
            f"{nib.load(str(fast_seg)).shape} vs {nib.load(str(recon_seg)).shape}. "
            "Both should be conformed 256^3; check the FastSurfer --conformed_name output."
        )
    return {name: (volume_mm3(fast_seg, ids), volume_mm3(recon_seg, ids))
            for name, ids in STRUCTURES.items()}


def paired_subjects(fast_root: str | Path, recon_root: str | Path) -> list[str]:
    """Subject ids present in both roots, in sorted order. Announces the ones it drops."""
    fast_root, recon_root = Path(fast_root), Path(recon_root)
    subjects = sorted(p.name for p in fast_root.iterdir() if p.is_dir())
    paired = [sid for sid in subjects if (recon_root / sid).is_dir()]
    skipped = [sid for sid in subjects if sid not in paired]
    if skipped:
        print(f"skipping {len(skipped)} subject(s) with no recon-all output: {', '.join(skipped[:5])}"
              + (" ..." if len(skipped) > 5 else ""))
    return paired


def collect_with_subjects(fast_root: str | Path, recon_root: str | Path
                          ) -> tuple[list[str], dict[str, list[tuple[float, float]]], list[dict]]:
    """Pair the subjects present in both roots and keep every row tied to its own subject id.

    Returning the subject list alongside the values is what stops the per-subject table from
    pairing measurements with the wrong id when some subjects have no reference run.
    """
    fast_root, recon_root = Path(fast_root), Path(recon_root)
    subjects = paired_subjects(fast_root, recon_root)
    pairs: dict[str, list[tuple[float, float]]] = {name: [] for name in STRUCTURES}
    rows: list[dict] = []
    for sid in subjects:
        for name, (fast, recon) in compare_subject(fast_root / sid, recon_root / sid).items():
            pairs[name].append((fast, recon))
            rows.append({"structure": name, "subject": sid, "fastsurfer_mm3": fast,
                         "recon_all_mm3": recon, "diff_mm3": fast - recon,
                         "pct_diff": (fast - recon) / recon * 100 if recon else float("nan")})
    return subjects, pairs, rows


def collect(fast_root: str | Path, recon_root: str | Path) -> dict[str, list[tuple[float, float]]]:
    """Pair every subject present in both roots; report the ones that cannot be paired."""
    return collect_with_subjects(fast_root, recon_root)[1]


def write_csv(per_structure: dict[str, Agreement], out_csv: str | Path, subject_rows: list[dict]) -> None:
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["structure", "n", "bias_mm3", "sd_mm3",
                                                "loa_low_mm3", "loa_high_mm3", "mean_abs_pct", "r"])
        writer.writeheader()
        for name, agreement in per_structure.items():
            writer.writerow({"structure": name, **agreement.as_row()})

    per_subject = out_csv.with_name(out_csv.stem + "_subjects.csv")
    if subject_rows:
        with per_subject.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(subject_rows[0]))
            writer.writeheader()
            writer.writerows(subject_rows)


def plot_bland_altman(pairs: dict[str, list[tuple[float, float]]], out_png: str | Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(pairs), figsize=(5.2 * len(pairs), 4.4), facecolor="#0B0F19")
    for ax, (name, values) in zip(np.atleast_1d(axes), pairs.items()):
        fast = np.array([v[0] for v in values])
        recon = np.array([v[1] for v in values])
        diff, mean = fast - recon, (fast + recon) / 2
        agreement = bland_altman(values)
        ax.scatter(mean, diff, s=42, color="#38BDF8", edgecolor="#0B0F19")
        for y, style, label in ((agreement.bias_mm3, "-", f"bias {agreement.bias_mm3:,.0f}"),
                                (agreement.loa_low_mm3, "--", "95% LoA"),
                                (agreement.loa_high_mm3, "--", "")):
            ax.axhline(y, color="#F59E0B" if style == "-" else "#EF4444", linestyle=style, linewidth=1.2,
                       label=label if label else None)
        ax.set_title(f"{name} (n={agreement.n})", color="#E2E8F0")
        ax.set_xlabel("mean of FastSurfer and recon-all (mm³)", color="#94A3B8", fontsize=9)
        ax.set_ylabel("FastSurfer − recon-all (mm³)", color="#94A3B8", fontsize=9)
        ax.tick_params(colors="#94A3B8", labelsize=8)
        ax.set_facecolor("#0B0F19")
        for spine in ax.spines.values():
            spine.set_color("#1F2937")
        ax.legend(facecolor="#111827", edgecolor="#1F2937", labelcolor="#E2E8F0", fontsize=8)
    fig.suptitle("FastSurfer vs FreeSurfer recon-all — agreement", color="#FFFFFF")
    fig.tight_layout()
    fig.savefig(out_png, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_png


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fastsurfer", required=True, help="root of FastSurfer subject dirs")
    parser.add_argument("--recon", required=True, help="root of recon-all subject dirs")
    parser.add_argument("--out", default="../reports/agreement.csv", help="CSV path (plot shares the stem)")
    args = parser.parse_args(argv)

    subjects, pairs, subject_rows = collect_with_subjects(args.fastsurfer, args.recon)
    if not subjects:
        raise SystemExit("no subject has both FastSurfer and recon-all output")
    for name, values in pairs.items():
        if len(values) < 2:
            raise SystemExit(f"need at least two paired subjects for {name}, found {len(values)}")
    per_structure = {name: bland_altman(values) for name, values in pairs.items()}
    write_csv(per_structure, args.out, subject_rows)
    png = plot_bland_altman(pairs, Path(args.out).with_suffix(".png"))

    for name, agreement in per_structure.items():
        print(f"{name:12s} n={agreement.n} bias={agreement.bias_mm3:+.0f} mm3 "
              f"LoA=[{agreement.loa_low_mm3:+.0f}, {agreement.loa_high_mm3:+.0f}] "
              f"MAPE={agreement.mean_abs_pct:.1f}% r={agreement.r:.3f}")
    print(f"wrote {args.out} and {png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
