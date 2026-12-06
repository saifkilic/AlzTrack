"""
ml/src/overlay.py — High-resolution ROI overlay generator for AlzTrack.

Produces multi-planar (Coronal, Axial, Sagittal) radiological visualization panels
highlighting the three core Alzheimer's biomarker structures:
  1. Hippocampus (Left: 17, Right: 53)
  2. Lateral Ventricles (Left: 4, Right: 43)
  3. Entorhinal Cortex (Left: 1006, Right: 2006)

Outputs:
  - Multi-panel PNG overlay with clean clinical dark theme, structure contours,
    color-coded semi-transparent masks, orientation markers, and volume statistics.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

ROI_SPECS: dict[str, dict[str, Any]] = {
    "Hippocampus": {
        "ids": (17, 53),
        "name": "Hippocampus",
        "labels_desc": "L: 17, R: 53",
        "hex": "#2ECC71",
        "rgba": np.array([0.18, 0.80, 0.44, 0.55]),
        "contour_color": "#27AE60",
    },
    "Ventricles_lateral": {
        "ids": (4, 43),
        "name": "Lateral Ventricles",
        "labels_desc": "L: 4, R: 43",
        "hex": "#3498DB",
        "rgba": np.array([0.20, 0.60, 0.86, 0.50]),
        "contour_color": "#2980B9",
    },
    "Entorhinal_DKT": {
        "ids": (1006, 2006),
        "name": "Entorhinal Cortex",
        "labels_desc": "L: 1006, R: 2006",
        "hex": "#E74C3C",
        "rgba": np.array([0.91, 0.30, 0.24, 0.60]),
        "contour_color": "#C0392B",
    },
}

ALL_ROI_IDS = [label_id for spec in ROI_SPECS.values() for label_id in spec["ids"]]

# Radiological display: image left = patient right, the convention clinicians read.
# Canonical RAS+ puts x=0 (patient LEFT) in image column 0, so coronal/axial panels must be
# mirrored before the "R"/"L" edge labels are drawn. Sagittal panels are not mirrored (their
# horizontal axis is A/P). One table, used by every panel, so labels and pixels cannot disagree.
VIEW_FLIP_H = {"coronal": True, "axial": True, "sagittal": False}


def _orient_slice(slice_2d: np.ndarray, flip_h: bool = False) -> np.ndarray:
    """Mirror a slice horizontally when the view is displayed radiologically."""
    return np.fliplr(slice_2d) if flip_h else slice_2d


def find_roi_slices(seg_data: np.ndarray) -> dict[str, int]:
    """Find the most informative slice index along each anatomical axis in canonical RAS coordinates.

    Canonical RAS+ axis mapping:
      Axis 0 (x): Left (-) to Right (+)
      Axis 1 (y): Posterior (-) to Anterior (+)
      Axis 2 (z): Inferior (-) to Superior (+)
    """
    slices: dict[str, int] = {}
    nx, ny, nz = seg_data.shape

    slices["sagittal_mid"] = nx // 2
    slices["coronal_mid"] = ny // 2
    slices["axial_mid"] = nz // 2

    # Coronal slice through Hippocampus
    hippo_mask = np.isin(seg_data, ROI_SPECS["Hippocampus"]["ids"])
    if hippo_mask.any():
        hippo_coronal_counts = hippo_mask.sum(axis=(0, 2))
        slices["coronal_hippo"] = int(np.argmax(hippo_coronal_counts))
        left_hippo = seg_data == 17
        right_hippo = seg_data == 53
        slices["sagittal_left_hippo"] = int(np.argmax(left_hippo.sum(axis=(1, 2)))) if left_hippo.any() else nx // 3
        slices["sagittal_right_hippo"] = int(np.argmax(right_hippo.sum(axis=(1, 2)))) if right_hippo.any() else 2 * nx // 3
        slices["axial_hippo"] = int(np.argmax(hippo_mask.sum(axis=(0, 1))))
    else:
        slices["coronal_hippo"] = ny // 2
        slices["sagittal_left_hippo"] = nx // 3
        slices["sagittal_right_hippo"] = 2 * nx // 3
        slices["axial_hippo"] = nz // 2

    # Coronal slice through Lateral Ventricles
    vent_mask = np.isin(seg_data, ROI_SPECS["Ventricles_lateral"]["ids"])
    if vent_mask.any():
        slices["coronal_vent"] = int(np.argmax(vent_mask.sum(axis=(0, 2))))
        slices["axial_vent"] = int(np.argmax(vent_mask.sum(axis=(0, 1))))
    else:
        slices["coronal_vent"] = ny // 2
        slices["axial_vent"] = 3 * nz // 5

    # Coronal slice through Entorhinal Cortex
    ento_mask = np.isin(seg_data, ROI_SPECS["Entorhinal_DKT"]["ids"])
    if ento_mask.any():
        slices["coronal_ento"] = int(np.argmax(ento_mask.sum(axis=(0, 2))))
    else:
        slices["coronal_ento"] = slices["coronal_hippo"]

    return slices


def _normalize_intensity(slice_2d: np.ndarray) -> np.ndarray:
    """Normalize grayscale brain slice intensity to [0, 1] using robust percentile clipping."""
    valid = slice_2d[slice_2d > 0]
    if len(valid) == 0:
        return np.zeros_like(slice_2d, dtype=float)
    p2, p98 = np.percentile(valid, [2.0, 98.0])
    if p98 <= p2:
        p98 = p2 + 1.0
    return np.clip((slice_2d - p2) / (p98 - p2), 0.0, 1.0)


def _draw_slice_with_overlay(
    ax,
    t1_slice: np.ndarray,
    seg_slice: np.ndarray,
    title: str,
    h_labels: tuple[str, str],
    v_labels: tuple[str, str],
    active_rois: list[str] | None = None,
    flip_h: bool = False,
) -> None:
    """Render a single anatomical 2D slice with semi-transparent ROI masks and boundary contours.

    flip_h mirrors the image (and its masks) so that a "R"/"L" edge label is anatomically
    correct in radiological convention. Without it, RAS column 0 is the patient's LEFT and
    the overlay labels both hemispheres backwards.
    """
    t1_slice = _orient_slice(t1_slice, flip_h)
    seg_slice = _orient_slice(seg_slice, flip_h)
    norm_t1 = _normalize_intensity(t1_slice)
    ax.imshow(norm_t1, cmap="gray", origin="lower", aspect="equal", interpolation="bilinear")

    for key, spec in ROI_SPECS.items():
        if active_rois is not None and key not in active_rois:
            continue
        mask = np.isin(seg_slice, spec["ids"])
        if not mask.any():
            continue

        rgba = np.zeros((*seg_slice.shape, 4), dtype=float)
        rgba[mask] = spec["rgba"]
        ax.imshow(rgba, origin="lower", aspect="equal", interpolation="nearest")

        try:
            ax.contour(mask.astype(float), levels=[0.5], colors=[spec["contour_color"]],
                       linewidths=1.2, origin="lower")
        except Exception:
            pass

    h, w = t1_slice.shape
    text_kwargs = dict(
        color="#94A3B8", fontsize=10, fontweight="bold",
        bbox=dict(boxstyle="square,pad=0.15", facecolor="#0F172A", edgecolor="none", alpha=0.7)
    )
    ax.text(w // 2, h - 8, v_labels[1], ha="center", va="top", **text_kwargs)
    ax.text(w // 2, 8, v_labels[0], ha="center", va="bottom", **text_kwargs)
    ax.text(8, h // 2, h_labels[0], ha="left", va="center", **text_kwargs)
    ax.text(w - 8, h // 2, h_labels[1], ha="right", va="center", **text_kwargs)

    ax.set_title(title, color="#E2E8F0", fontsize=11, fontweight="bold", pad=8)
    ax.axis("off")


def render_overlay_grid(
    t1_data: np.ndarray,
    seg_data: np.ndarray,
    out_png_path: str | Path,
    volumes: dict[str, float | None] | None = None,
    scan_id: str | None = None,
    dpi: int = 140,
) -> str:
    """Render a 2x3 multi-planar clinical overlay figure and save to PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    os.makedirs(os.path.dirname(out_png_path) or ".", exist_ok=True)
    slice_indices = find_roi_slices(seg_data)

    fig, axes = plt.subplots(2, 3, figsize=(16, 11), facecolor="#0B0F19")
    plt.subplots_adjust(left=0.03, right=0.97, top=0.88, bottom=0.08, wspace=0.10, hspace=0.22)

    # Panel 1: Coronal at Hippocampus & Entorhinal
    y_hippo = slice_indices["coronal_hippo"]
    t1_cor_h = t1_data[:, y_hippo, :].T
    seg_cor_h = seg_data[:, y_hippo, :].T
    _draw_slice_with_overlay(
        axes[0, 0], t1_cor_h, seg_cor_h,
        title=f"Coronal: Medial Temporal Lobe (y={y_hippo})",
        h_labels=("R", "L"), v_labels=("I", "S"), flip_h=VIEW_FLIP_H["coronal"],
    )

    # Panel 2: Coronal at Lateral Ventricles
    y_vent = slice_indices["coronal_vent"]
    t1_cor_v = t1_data[:, y_vent, :].T
    seg_cor_v = seg_data[:, y_vent, :].T
    _draw_slice_with_overlay(
        axes[0, 1], t1_cor_v, seg_cor_v,
        title=f"Coronal: Lateral Ventricles (y={y_vent})",
        h_labels=("R", "L"), v_labels=("I", "S"), flip_h=VIEW_FLIP_H["coronal"],
    )

    # Panel 3: Axial at Lateral Ventricles
    z_vent = slice_indices["axial_vent"]
    t1_ax_v = t1_data[:, :, z_vent].T
    seg_ax_v = seg_data[:, :, z_vent].T
    _draw_slice_with_overlay(
        axes[0, 2], t1_ax_v, seg_ax_v,
        title=f"Axial: Ventricular Expansion (z={z_vent})",
        h_labels=("R", "L"), v_labels=("P", "A"), flip_h=VIEW_FLIP_H["axial"],
    )

    # Panel 4: Axial at Hippocampus
    z_hippo = slice_indices["axial_hippo"]
    t1_ax_h = t1_data[:, :, z_hippo].T
    seg_ax_h = seg_data[:, :, z_hippo].T
    _draw_slice_with_overlay(
        axes[1, 0], t1_ax_h, seg_ax_h,
        title=f"Axial: Temporal Lobe (z={z_hippo})",
        h_labels=("R", "L"), v_labels=("P", "A"), flip_h=VIEW_FLIP_H["axial"],
    )

    # Panel 5: Sagittal - Left Hippocampus
    x_left = slice_indices["sagittal_left_hippo"]
    t1_sag_l = t1_data[x_left, :, :].T
    seg_sag_l = seg_data[x_left, :, :].T
    _draw_slice_with_overlay(
        axes[1, 1], t1_sag_l, seg_sag_l,
        title=f"Sagittal: Left Hemisphere (x={x_left})",
        h_labels=("P", "A"), v_labels=("I", "S"), flip_h=VIEW_FLIP_H["sagittal"],
    )

    # Panel 6: Sagittal - Right Hippocampus
    x_right = slice_indices["sagittal_right_hippo"]
    t1_sag_r = t1_data[x_right, :, :].T
    seg_sag_r = seg_data[x_right, :, :].T
    _draw_slice_with_overlay(
        axes[1, 2], t1_sag_r, seg_sag_r,
        title=f"Sagittal: Right Hemisphere (x={x_right})",
        h_labels=("P", "A"), v_labels=("I", "S"), flip_h=VIEW_FLIP_H["sagittal"],
    )

    header_text = "AlzTrack — Automated Brain MRI ROI Segmentation Overlay"
    if scan_id:
        header_text += f" | Scan: {scan_id}"
    fig.suptitle(header_text, color="#FFFFFF", fontsize=15, fontweight="bold", y=0.96)

    vol_strings = []
    if volumes:
        h_vol = volumes.get("hippocampus_mm3") or volumes.get("Hippocampus")
        v_vol = volumes.get("ventricles_mm3") or volumes.get("Ventricles_lateral")
        e_vol = volumes.get("entorhinal_mm3") or volumes.get("Entorhinal_DKT")
        if h_vol is not None:
            vol_strings.append(f"Hippocampus: {h_vol:,.0f} mm³")
        if v_vol is not None:
            vol_strings.append(f"Ventricles: {v_vol:,.0f} mm³")
        if e_vol is not None:
            vol_strings.append(f"Entorhinal: {e_vol:,.0f} mm³")

    stats_line = "  •  ".join(vol_strings) if vol_strings else "Biomarker structures extracted for volumetric stage & survival modeling"
    fig.text(0.5, 0.92, stats_line, color="#38BDF8", fontsize=11, ha="center", va="center")

    legend_elements = [
        Patch(facecolor=spec["rgba"], edgecolor=spec["contour_color"], label=f"{spec['name']} ({spec['labels_desc']})")
        for spec in ROI_SPECS.values()
    ]
    fig.legend(
        handles=legend_elements,
        loc="lower center",
        ncol=3,
        frameon=True,
        facecolor="#1E293B",
        edgecolor="#334155",
        labelcolor="#F1F5F9",
        fontsize=10,
        handlelength=1.6,
        handleheight=1.0,
        bbox_to_anchor=(0.5, 0.02),
    )

    fig.savefig(str(out_png_path), dpi=dpi, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close(fig)
    return str(out_png_path)


def generate_roi_overlay(
    t1_path: str | Path,
    seg_path: str | Path,
    out_png_path: str | Path,
    volumes: dict[str, float | None] | None = None,
    scan_id: str | None = None,
    dpi: int = 140,
) -> str:
    """Load T1 and segmentation volumes, canonicalize coordinates, and generate the ROI overlay PNG."""
    import nibabel as nib

    if not os.path.exists(t1_path):
        raise FileNotFoundError(f"T1 scan not found: {t1_path}")
    if not os.path.exists(seg_path):
        raise FileNotFoundError(f"Segmentation file not found: {seg_path}")

    t1_img = nib.load(str(t1_path))
    seg_img = nib.load(str(seg_path))

    t1_canon = nib.as_closest_canonical(t1_img)
    seg_canon = nib.as_closest_canonical(seg_img)

    t1_data = np.asarray(t1_canon.dataobj, dtype=float)
    seg_data = np.asarray(seg_canon.dataobj, dtype=int)

    if t1_data.ndim == 4 and t1_data.shape[3] == 1:
        t1_data = t1_data.squeeze(axis=3)
    if seg_data.ndim == 4 and seg_data.shape[3] == 1:
        seg_data = seg_data.squeeze(axis=3)

    if t1_data.shape != seg_data.shape:
        seg_dir = os.path.dirname(os.path.abspath(seg_path))
        orig_candidate = os.path.join(seg_dir, "orig.mgz")
        if os.path.exists(orig_candidate):
            t1_img = nib.load(orig_candidate)
            t1_canon = nib.as_closest_canonical(t1_img)
            t1_data = np.asarray(t1_canon.dataobj, dtype=float)
        else:
            from scipy.ndimage import zoom
            zoom_factors = [t / float(s) for t, s in zip(t1_data.shape, seg_data.shape)]
            seg_data = zoom(seg_data, zoom_factors, order=0)

    return render_overlay_grid(
        t1_data=t1_data,
        seg_data=seg_data,
        out_png_path=out_png_path,
        volumes=volumes,
        scan_id=scan_id or os.path.basename(t1_path),
        dpi=dpi,
    )
