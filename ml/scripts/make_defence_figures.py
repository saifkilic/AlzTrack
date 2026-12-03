"""Generate the figures used by the defence brief.

Every figure is drawn from a saved metric table or from the shipped artifact plus the frozen test
set, so each caption can point at its source file. Nothing here is illustrative.

    ml/.venv311/Scripts/python.exe ml/scripts/make_defence_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_curve

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
OUT = REPORTS / "defence"
OUT.mkdir(parents=True, exist_ok=True)

NAVY, BLUE, RED, GREEN, GREY = "#1f3b57", "#4f81bd", "#c0504d", "#7f9a4e", "#8c8c8c"
plt.rcParams.update({
    "figure.dpi": 160, "savefig.dpi": 160, "font.size": 9,
    "axes.edgecolor": "#cccccc", "axes.labelcolor": NAVY, "axes.titlecolor": NAVY,
    "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.labelsize": 9,
    "xtick.color": "#555555", "ytick.color": "#555555",
    "axes.spines.top": False, "axes.spines.right": False,
})


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


def fusion_predictions():
    artifact = joblib.load(ROOT / "models" / "fusion_adni_v2.joblib")
    model = artifact["model"] if isinstance(artifact, dict) else artifact
    schema = json.loads((ROOT / "models" / "fusion_adni_v2_schema.json").read_text())
    test = pd.read_csv(ROOT / "data" / "processed" / "adni_test.csv")
    p = model.predict_proba(test[schema["feature_cols"]].astype(float))[:, 1]
    return test["label"].to_numpy(int), p, schema["thresholds"]


def fig_roc() -> None:
    y, p, thresholds = fusion_predictions()
    fpr, tpr, _ = roc_curve(y, p)
    fig, ax = plt.subplots(figsize=(4.6, 3.9))
    ax.plot(fpr, tpr, color=NAVY, lw=2.0, label="fusion_adni_v2 (AUC 82.5%)")
    ax.plot([0, 1], [0, 1], color=GREY, ls="--", lw=1, label="coin flip (AUC 50%)")
    pts = [("0.5", thresholds["default_0.5"], RED, (6, -14)),
           ("0.2664 (shipped)", thresholds["f1_tuned"], BLUE, (10, 10)),
           ("0.1223", thresholds["sensitivity_targeted_85pct"], GREEN, (-58, -16))]
    for label, t, colour, offset in pts:
        pred = p >= t
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        ax.scatter(fp / (fp + tn), tp / (tp + fn), s=42, color=colour, zorder=5,
                   edgecolor="white", linewidth=1)
        ax.annotate(f"threshold {label}", (fp / (fp + tn), tp / (tp + fn)),
                    textcoords="offset points", xytext=offset, fontsize=7.5, color=colour)
    ax.set_xlabel("false-positive rate = 1 − specificity")
    ax.set_ylabel("true-positive rate = sensitivity")
    ax.set_title("Held-out ROC and the three stored thresholds")
    ax.legend(frameon=False, loc="lower right", fontsize=7.5)
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
    fig.text(0.01, -0.02, "888 test pairs, 184 positive · source: fusion artifact + adni_test.csv",
             fontsize=6.6, color=GREY)
    save(fig, "fig_roc.svg")


def fig_thresholds() -> None:
    y, p, thresholds = fusion_predictions()
    grid = np.linspace(0.02, 0.9, 240)
    prec, sens, spec = [], [], []
    for t in grid:
        pred = p >= t
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        prec.append(tp / (tp + fp) if tp + fp else np.nan)
        sens.append(tp / (tp + fn))
        spec.append(tn / (tn + fp))
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(grid, sens, color=BLUE, lw=2, label="sensitivity (find the progressors)")
    ax.plot(grid, spec, color=GREEN, lw=2, label="specificity (spare the stable)")
    ax.plot(grid, prec, color=RED, lw=2, label="precision (flag is right)")
    for t, label, style in [(thresholds["default_0.5"], "0.5", ":"),
                            (thresholds["f1_tuned"], "0.2664 shipped", "-"),
                            (thresholds["sensitivity_targeted_85pct"], "0.1223", ":")]:
        ax.axvline(t, color=GREY if style == ":" else NAVY, ls=style, lw=1 if style == ":" else 1.4)
        ax.text(t, 1.03, label, rotation=90, fontsize=7, color=NAVY, ha="right", va="bottom")
    ax.set_xlabel("decision threshold on the predicted probability")
    ax.set_ylabel("percent")
    ax.set_ylim(0, 1.0); ax.set_xlim(0.02, 0.9)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v * 100:.0f}")
    ax.set_title("Every threshold buys sensitivity with precision")
    ax.legend(frameon=False, fontsize=7.5, loc="center right")
    fig.text(0.01, -0.04, "same artifact, same 888 test pairs; vertical lines are the stored thresholds",
             fontsize=6.6, color=GREY)
    save(fig, "fig_thresholds.svg")


def fig_fusion_confusion() -> None:
    y, p, thresholds = fusion_predictions()
    t = thresholds["f1_tuned"]
    cm = confusion_matrix(y, p >= t, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.2, 3.5))
    ax.imshow(cm, cmap="Blues", vmin=0)
    labels = ["stable", "progressed"]
    for i in range(2):
        for j in range(2):
            n = cm[i, j]
            share = n / cm[i].sum()
            ax.text(j, i, f"{n}\n{share * 100:.1f}% of row", ha="center", va="center",
                    color="white" if n > cm.max() * 0.55 else NAVY, fontsize=10)
    ax.set_xticks([0, 1], ["flagged stable", "flagged progressed"])
    ax.set_yticks([0, 1], labels)
    ax.set_ylabel("what actually happened")
    ax.set_xlabel("what the model said")
    ax.set_title("Interval head at 0.2664: 110 hits, 101 false alarms")
    ax.grid(False)
    fig.text(0.01, -0.06, "TP 110 · FP 101 · TN 603 · FN 74 · sensitivity 59.8% · precision 52.1%",
             fontsize=6.8, color=GREY)
    save(fig, "fig_fusion_confusion.svg")


def fig_stage_confusion() -> None:
    cm = pd.read_csv(REPORTS / "cross_sectional_confusion_matrix.csv", index_col=0)
    metrics = pd.read_csv(REPORTS / "cross_sectional_test_metrics.csv", index_col=0)["value"]
    names = list(cm.index)
    m = cm.to_numpy()
    fig, ax = plt.subplots(figsize=(4.8, 4.0))
    ax.imshow(m, cmap="Blues", vmin=0)
    for i in range(3):
        for j in range(3):
            n = m[i, j]
            ax.text(j, i, f"{n}\n{100 * n / m[i].sum():.0f}%", ha="center", va="center",
                    color="white" if n > m.max() * 0.55 else NAVY, fontsize=9)
    ax.set_xticks(range(3), [n.replace("Alzheimer's-consistent", "AD-consistent") for n in names], fontsize=8)
    ax.set_yticks(range(3), names, fontsize=8)
    ax.set_ylabel("clinician's CDR-derived stage")
    ax.set_xlabel("model's argmax stage")
    ax.set_title("Stage model, 1,951 held-out visits")
    ax.grid(False)
    fig.text(0.01, -0.06, f"row % shown; accuracy {100 * metrics['accuracy']:.1f}% · "
                          f"macro-F1 {metrics['macro_f1']:.3f} · "
                          f"macro-AUC {metrics['macro_roc_auc_ovr']:.3f}",
             fontsize=6.8, color=GREY)
    save(fig, "fig_stage_confusion.svg")


def fig_stage_recall() -> None:
    r = pd.read_csv(REPORTS / "cross_sectional_per_class_recall.csv", index_col=0)["recall"] * 100
    fig, ax = plt.subplots(figsize=(5.2, 2.9))
    bars = ax.barh([n.replace("Alzheimer's-consistent", "AD-consistent") for n in r.index],
                   r.values, color=[GREEN, RED, BLUE], height=0.55)
    for bar, v in zip(bars, r.values):
        ax.text(v + 1.5, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontsize=9, color=NAVY)
    ax.set_xlim(0, 100); ax.set_xlabel("recall (share of that class found)")
    ax.set_title("Per-class recall: the MCI class weight tilts the model")
    ax.invert_yaxis()
    fig.text(0.01, -0.09, "756 Normal / 933 MCI / 262 AD-consistent test visits",
             fontsize=6.8, color=GREY)
    save(fig, "fig_stage_recall.svg")


def fig_ablation() -> None:
    d = pd.read_csv(REPORTS / "ablation_ladder.csv")
    fig, ax = plt.subplots(figsize=(6.2, 3.5))
    for model, colour in [("LogReg", NAVY), ("GBM", BLUE)]:
        sub = d[d.model == model]
        x = np.arange(len(sub))
        ax.errorbar(x, sub.auc, yerr=[sub.auc - sub.ci_low, sub.ci_high - sub.auc],
                    marker="o", color=colour, capsize=3, lw=1.8, label=model)
        for xi, row in zip(x, sub.itertuples()):
            ax.annotate(f"{row.auc:.3f}", (xi, row.auc), textcoords="offset points",
                        xytext=(0, 8), ha="center", fontsize=7, color=colour)
    ax.set_xticks(range(4), ["MMSE\nonly", "+ demographics\n(4)", "+ baseline volumes\n(7)",
                             "+ deltas / rates\n/ interval (16)"], fontsize=7.5)
    ax.set_ylabel("ROC-AUC")
    ax.set_ylim(0.54, 0.86)
    ax.set_title("Ablation ladder: the MRI volumes earn their place")
    ax.legend(frameon=False, fontsize=8)
    fig.text(0.01, -0.12, "error bars are 95% bootstrap CIs; ADNI pairs, group-aware CV · ablation_ladder.csv",
             fontsize=6.6, color=GREY)
    save(fig, "fig_ablation.svg")


def fig_leakage() -> None:
    d = pd.read_csv(REPORTS / "leakage_demo.csv")
    adni = d[(d.dataset == "ADNI") & (d.model == "GBM")]
    oasis = d[(d.dataset == "OASIS-2") & (d.model == "LogReg")]
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    groups = [
        ("ADNI\nrow split", adni[adni.split == "random"].auc_mean.iloc[0], RED),
        ("ADNI\ngrouped", adni[adni.split == "group"].auc_mean.iloc[0], NAVY),
        ("ADNI\nlabels shuffled", adni[adni.condition.str.contains("SHUFFLED")].auc_mean.iloc[0], GREY),
        ("OASIS-2\nrow split", oasis[oasis.split == "random"].auc_mean.iloc[0], RED),
        ("OASIS-2\ngrouped", oasis[oasis.split == "group"].auc_mean.iloc[0], NAVY),
        ("OASIS-2\nfollow-up CDR in", oasis[oasis.condition.str.contains("label leak")].auc_mean.iloc[0], "#7b3f3f"),
    ]
    bars = ax.bar([g[0] for g in groups], [g[1] for g in groups], color=[g[2] for g in groups], width=0.62)
    for bar, g in zip(bars, groups):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015, f"{g[1]:.2f}",
                ha="center", fontsize=8.5, color=NAVY)
    ax.axhline(0.5, color=GREY, ls="--", lw=1)
    ax.text(5.35, 0.515, "chance", fontsize=7, color=GREY, ha="right")
    ax.set_ylim(0, 1.05); ax.set_ylabel("ROC-AUC")
    ax.set_title("Same model, different split: what leakage buys you")
    fig.text(0.01, -0.1, "ADNI: 0.839 → 0.789 when subjects stop crossing folds; shuffled labels fall to 0.514. "
                         "OASIS-2 follow-up CDR is the label itself, included only to show the blow-up.",
             fontsize=6.4, color=GREY)
    save(fig, "fig_leakage.svg")


def fig_survival() -> None:
    cv = pd.read_csv(REPORTS / "survival_cv_summary.csv", header=[0, 1], index_col=0)
    cv = cv.dropna(axis=0, how="all")
    test = pd.read_csv(REPORTS / "survival_test_results.csv").iloc[0]
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.2, 3.3), gridspec_kw={"width_ratios": [1, 1.15]})
    names = ["CoxPH\n(ridge)", "GradientBoosting\nSurvival", "Random\nSurvival Forest"]
    means = cv[("c_index", "mean")].astype(float).values
    stds = cv[("c_index", "std")].astype(float).values
    a.bar(names, means, yerr=stds, color=[NAVY, BLUE, GREEN], capsize=4, width=0.6)
    for i, (m, s) in enumerate(zip(means, stds)):
        a.text(i, m + s + 0.012, f"{m:.3f}", ha="center", fontsize=8, color=NAVY)
    a.set_ylim(0.6, 0.8); a.set_ylabel("C-index (group-aware CV)")
    a.set_title("Model selection was a near-tie")
    a.tick_params(axis="x", labelsize=7.5)

    x = np.arange(3)
    auc = [test.auc_1y, test.auc_2y, test.auc_3y]
    brier = [test.brier_skill_1y, test.brier_skill_2y, test.brier_skill_3y]
    b.bar(x - 0.18, auc, width=0.34, color=NAVY, label="time-dependent AUC")
    b.bar(x + 0.18, brier, width=0.34, color=GREEN, label="Brier skill vs KM null")
    for xi, (u, s) in enumerate(zip(auc, brier)):
        b.text(xi - 0.18, u + 0.02, f"{u:.2f}", ha="center", fontsize=8, color=NAVY)
        b.text(xi + 0.18, s + 0.02, f"{s:.2f}", ha="center", fontsize=8, color=GREEN)
    b.set_xticks(x, ["1 year", "2 years", "3 years"])
    b.set_ylim(0, 1.0); b.set_ylabel("score")
    b.set_title(f"Held-out test: C-index {test.c_index:.3f} (95% CI {test.c_index_ci_low:.3f}–{test.c_index_ci_high:.3f})")
    b.legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.text(0.01, -0.06, "2,150 subjects, 779 events, 446 held out · survival_cv_summary.csv / survival_test_results.csv",
             fontsize=6.6, color=GREY)
    save(fig, "fig_survival.svg")


def fig_icv() -> None:
    d = pd.read_csv(REPORTS / "icv_sensitivity_cross.csv")
    rnd = d[d.kind == "random"].copy()
    fig, ax = plt.subplots(figsize=(5.6, 3.1))
    ax.plot(rnd["size"] * 100, (1 - rnd["stage_unchanged"]) * 100, marker="o", color=RED,
            label="stage predictions changed")
    ax.plot(rnd["size"] * 100, -rnd["delta_macro_auc"] * 100, marker="s", color=NAVY,
            label="macro-AUC lost (points ×100)")
    ax.axvline(9.42, color=GREY, ls=":", lw=1)
    ax.text(9.42, 0.4, " worst LOO\n proxy error", fontsize=7, color=GREY)
    ax.set_xlabel("random ICV error (% standard deviation)")
    ax.set_ylabel("percent")
    ax.set_title("A wrong ICV barely moves the stage model")
    ax.legend(frameon=False, fontsize=7.5)
    fig.text(0.01, -0.1, "no retraining; held-out rows rescored · icv_sensitivity_cross.csv",
             fontsize=6.6, color=GREY)
    save(fig, "fig_icv.svg")


if __name__ == "__main__":
    fig_roc()
    fig_thresholds()
    fig_fusion_confusion()
    fig_stage_confusion()
    fig_stage_recall()
    fig_ablation()
    fig_leakage()
    fig_survival()
    fig_icv()
