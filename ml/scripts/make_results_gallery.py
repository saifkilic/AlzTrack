"""Build a self-contained visual results gallery for AlzTrack.

Writes:
  ml/reports/overlay_demo_synthetic.png  - the ROI overlay renderer, on a synthetic phantom
  ml/reports/real_t1_slice.png           - a real OASIS-2 T1 slice, for reference
  ml/reports/results_gallery.html        - everything embedded as base64, no server needed

FastSurfer is not installed on this machine and no segmentation output is kept, so the overlay
panel uses a phantom with DKT-like labels: it demonstrates the renderer's layout, not patient
anatomy. The model figures are the real report PNGs produced by the pipeline.

Run:  ml/.venv311/Scripts/python.exe ml/scripts/make_results_gallery.py
"""
from __future__ import annotations

import base64
import html
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

REPORTS = Path(__file__).resolve().parents[1] / "reports"
ML = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ML / "src"))

from overlay import render_overlay_grid  # noqa: E402

REAL_T1 = ML / "data" / "processed" / "calib_niftis" / "OAS2_0001_MR1.nii.gz"


def synthetic_phantom() -> tuple[np.ndarray, np.ndarray]:
    """A brain-shaped phantom with the three DKT structures the overlay colours."""
    shape = (160, 192, 160)
    x, y, z = np.indices(shape, dtype=float)
    cx, cy, cz = 80.0, 96.0, 80.0

    brain = (((x - cx) / 62) ** 2 + ((y - cy) / 78) ** 2 + ((z - cz) / 58) ** 2) <= 1.0
    t1 = np.zeros(shape, dtype=float)
    tissue = 0.52 + 0.20 * np.exp(-(((x - cx) / 40) ** 2 + ((y - cy) / 50) ** 2 + ((z - cz) / 38) ** 2))
    t1[brain] = tissue[brain]

    seg = np.zeros(shape, dtype=np.int16)

    ventricles = (((x - cx) / 9) ** 2 + ((y - (cy - 6)) / 34) ** 2 + ((z - (cz + 4)) / 22) ** 2) <= 1
    seg[ventricles & (x < cx)] = 4
    seg[ventricles & (x >= cx)] = 43
    t1[ventricles] = 0.16

    for label, sx in ((17, cx - 26), (53, cx + 26)):
        hippo = (((x - sx) / 8) ** 2 + ((y - (cy - 24)) / 16) ** 2 + ((z - (cz - 14)) / 8) ** 2) <= 1
        seg[hippo] = label
        t1[hippo] = 0.40

    for label, sx in ((1006, cx - 31), (2006, cx + 31)):
        ento = (((x - sx) / 10) ** 2 + ((y - (cy - 26)) / 8) ** 2 + ((z - (cz - 22)) / 7) ** 2) <= 1
        ento &= ~np.isin(seg, (17, 53, 4, 43))
        seg[ento] = label
        t1[ento] = 0.47

    t1 += np.random.default_rng(7).normal(0, 0.02, shape)
    return np.clip(t1, 0.0, 1.0), seg


def render_overlay_panel() -> Path:
    t1, seg = synthetic_phantom()
    # 1 mm isotropic voxels -> mm^3 equals the voxel count
    volumes = {
        "hippocampus_mm3": float(np.isin(seg, (17, 53)).sum()),
        "ventricles_mm3": float(np.isin(seg, (4, 43)).sum()),
        "entorhinal_mm3": float(np.isin(seg, (1006, 2006)).sum()),
    }
    out = REPORTS / "overlay_demo_synthetic.png"
    render_overlay_grid(t1, seg, out, volumes=volumes,
                        scan_id="SYNTHETIC PHANTOM (not a brain scan)")
    _stamp_synthetic(out)
    return out


def _stamp_synthetic(path: Path) -> None:
    """Make it impossible to mistake the demo panel for patient anatomy."""
    from PIL import Image, ImageDraw, ImageFont

    img = Image.open(path).convert("RGBA")
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    try:
        font = ImageFont.load_default(size=max(18, img.size[0] // 26))
    except TypeError:                      # older Pillow: fixed-size default font
        font = ImageFont.load_default()
    draw.text((img.size[0] / 2, img.size[1] * 0.5), "SYNTHETIC PHANTOM - NOT A BRAIN SCAN",
              font=font, fill=(255, 70, 70, 105), anchor="mm")
    Image.alpha_composite(img, layer).convert("RGB").save(path)


def render_real_t1_panel() -> Path | None:
    if not REAL_T1.exists():
        return None
    img = nib.as_closest_canonical(nib.load(str(REAL_T1)))
    data = np.asarray(img.dataobj, dtype=float)
    if data.ndim == 4:
        data = data[..., 0]
    coronal = data[:, data.shape[1] // 2, :].T

    fig, ax = plt.subplots(figsize=(5.5, 5.5), facecolor="#0B0F19")
    ax.imshow(coronal, cmap="gray", origin="lower", aspect="equal")
    ax.set_title(f"Real OASIS-2 T1 — mid coronal slice ({REAL_T1.stem})", color="#E2E8F0", fontsize=10)
    ax.axis("off")
    out = REPORTS / "real_t1_slice.png"
    fig.savefig(out, dpi=130, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return out


def agreement_plot() -> Path | None:
    """The Bland-Altman figure from ml/src/agreement.py, once the recon-all runs exist."""
    for candidate in (REPORTS / "agreement.png", REPORTS / "agreement_plot.png"):
        if candidate.exists():
            return candidate
    return None


def real_overlays(limit: int = 4) -> list[Path]:
    """Overlay PNGs imported from a real FastSurfer run, if any exist yet."""
    root = ML / "data" / "processed" / "fastsurfer"
    return sorted(root.glob("*/roi_overlay.png"))[:limit] if root.exists() else []


def data_uri(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def figure_card(path: Path, title: str, caption: str) -> str:
    return f"""
      <figure class="card">
        <img src="{data_uri(path)}" alt="{html.escape(title)}">
        <figcaption><strong>{html.escape(title)}</strong><br>{caption}</figcaption>
      </figure>"""


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    overlay = render_overlay_panel()
    real_t1 = render_real_t1_panel()

    model_figures = [
        ("ablation_ladder.png", "Ablation ladder",
         "MMSE 0.616 → +demographics 0.620 → +volumes 0.658 → +deltas/rates 0.807 (LogReg)."),
        ("leakage_demo.png", "Leakage demonstration",
         "Random split 0.839 vs group-aware 0.789 on ADNI; shuffled labels 0.514."),
        ("cross_sectional_shap_importance.png", "Stage model — SHAP",
         "What the shipped cross_sectional_adni_v3 (macro-AUC-OVR 0.849) actually uses."),
        ("ablation_reliability.png", "Reliability curves",
         "Calibration of the models on held-out data."),
        ("fusion_adni_shap_importance.png", "Fusion v2 — SHAP (research only)",
         "The superseded fusion model, kept as a research artifact."),
    ]
    model_cards = "".join(
        figure_card(REPORTS / name, title, caption)
        for name, title, caption in model_figures if (REPORTS / name).exists()
    )

    agreement = agreement_plot()
    agreement_section = ""
    if agreement:
        agreement_section = f"""
  <h2>3. FastSurfer vs recon-all agreement</h2>
  <p class="note">Bland–Altman per structure: each dot is one subject, the amber line is the mean
  bias (FastSurfer − recon-all), the red dashed lines are the 95% limits of agreement. Points
  inside the dashed band are within normal tool-to-tool variation; the width of the band is what
  the 5-subject check is measuring.</p>
  <div class="grid">{figure_card(agreement, "Agreement — Bland–Altman", "From <code>ml/src/agreement.py</code>; numbers are in <code>ml/reports/agreement.csv</code>.")}</div>
"""

    real = real_overlays()
    if real:
        overlay_note = (
            f"Real FastSurfer segmentation rendered on {len(real)} OASIS-2 subject(s) by "
            "<code>ml/src/overlay.py</code> — the same code path the backend worker runs. The masks "
            "sit on each subject's own T1, so the anatomy, orientation and printed volumes are all "
            "checkable."
        )
        overlay_cards = "".join(
            figure_card(path, f"ROI overlay — {path.parent.name}",
                        "Hippocampus (17/53), lateral ventricles (4/43) and entorhinal cortex "
                        "(1006/2006) from that scan's FastSurfer segmentation, with orientation "
                        "markers and the volumes read from the same labels.")
            for path in real
        )
    else:
        overlay_note = (
            "No FastSurfer output is in the repository yet, so this panel is a <strong>synthetic "
            "phantom</strong> — a sphere with ellipsoid blobs, not a brain and not patient data. It "
            "exercises the renderer's layout and colours only. Run "
            "<code>ml/scripts/colab_fastsurfer_overlay.sh</code> on Colab, import the download with "
            "<code>ml/scripts/import_colab_outputs.py</code>, and rebuild this gallery to replace it "
            "with real anatomy."
        )
        overlay_cards = figure_card(
            overlay, "Renderer output — SYNTHETIC, not a brain",
            "Hippocampus, lateral ventricles and entorhinal cortex painted onto a phantom. The "
            "layout and colour coding are real; the anatomy is not.")

    if real_t1:
        overlay_cards += figure_card(
            real_t1, "Real OASIS-2 T1 — verifiable anatomy",
            "OAS2_0001_MR1, canonicalised, mid-coronal: what the renderer consumes in production.")
    else:
        overlay_cards += ""

    document = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>AlzTrack — visual results</title>
<style>
  :root {{ color-scheme: dark; }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; padding: 32px; background: #0B0F19; color: #E2E8F0;
         font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif; }}
  h1 {{ font-size: 28px; margin: 0 0 4px; }}
  .sub {{ color: #94A3B8; margin: 0 0 28px; }}
  h2 {{ font-size: 18px; margin: 34px 0 6px; color: #F1F5F9; }}
  .note {{ color: #94A3B8; font-size: 13px; max-width: 860px; line-height: 1.5; margin: 0 0 16px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 18px; }}
  .card {{ margin: 0; background: #111827; border: 1px solid #1F2937; border-radius: 12px;
           overflow: hidden; }}
  .card img {{ width: 100%; display: block; background: #0B0F19; }}
  figcaption {{ padding: 12px 14px; font-size: 13px; color: #94A3B8; line-height: 1.45; }}
  figcaption strong {{ color: #E2E8F0; display: block; margin-bottom: 4px; font-size: 14px; }}
  .stats {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 14px; }}
  .stat {{ background: #111827; border: 1px solid #1F2937; border-radius: 12px; padding: 14px 16px; }}
  .stat .k {{ color: #38BDF8; font-size: 22px; font-weight: 700; }}
  .stat .v {{ color: #94A3B8; font-size: 12px; margin-top: 4px; line-height: 1.4; }}
  .wide {{ grid-column: 1 / -1; }}
  footer {{ margin-top: 34px; color: #64748B; font-size: 12px; }}
</style>
</head>
<body>
  <h1>AlzTrack — visual results</h1>
  <p class="sub">ROI overlay renderer, real data, and the model evidence behind the shipped artifacts.</p>

  <h2>1. ROI overlay (the feature completed today)</h2>
  <p class="note">{overlay_note}</p>
  <div class="grid">{overlay_cards}</div>

  <h2>2. Model evidence (real report figures)</h2>
  <p class="note">Produced by the ML pipeline on the leakage-free splits; held-out test sets were scored once.</p>
  <div class="grid">{model_cards}</div>

{agreement_section}
  <h2>4. What is built</h2>
  <div class="stats">
    <div class="stat"><div class="k">2 models</div><div class="v">cross_sectional_adni_v3 (stage, macro-AUC-OVR 0.849) + survival_adni_v1 (CoxPH, test C-index 0.781)</div></div>
    <div class="stat"><div class="k">DICOM → NIfTI</div><div class="v">Zipped series or single .dcm via dcm2niix in the worker, with a shared format registry</div></div>
    <div class="stat"><div class="k">Overlay</div><div class="v">Generated in the extraction job, stored outside the ephemeral work dir, served as PNG</div></div>
    <div class="stat"><div class="k">Failure reasons</div><div class="v">A failed render is recorded in <code>overlay_error</code> and explained in the endpoint's 404</div></div>
    <div class="stat"><div class="k">Backend</div><div class="v">FastAPI: auth, patients, visits (manual + scan), jobs, scoring, reviews, overlay</div></div>
    <div class="stat"><div class="k">Tests</div><div class="v">ML suite and backend API/scoring suite, run locally</div></div>
  </div>

  <footer>AlzTrack FYP · gallery generated locally from <code>ml/reports/</code> · {"real FastSurfer overlays" if real else "synthetic overlay panel is not patient data"}</footer>
</body>
</html>
"""
    out = REPORTS / "results_gallery.html"
    out.write_text(document, encoding="utf-8")
    print(f"overlay: {overlay}")
    print(f"real t1: {real_t1}")
    print(f"gallery: {out}")


if __name__ == "__main__":
    main()
