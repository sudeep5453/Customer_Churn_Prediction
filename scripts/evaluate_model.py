"""Generate evaluation plots (ROC, PR, Confusion Matrix, Calibration, Learning Curve, Comparison)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.config import ARTIFACTS_DIR, EVAL_REPORTS_DIR, ensure_directories

BG = "#0B1120"
PANEL = "#111827"
TEXT = "#F8FAFC"
MUTED = "#94A3B8"
PALETTE = ["#3B82F6", "#06B6D4", "#8B5CF6", "#10B981", "#F59E0B", "#EF4444", "#EC4899", "#A855F7", "#22D3EE"]


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=MUTED, labelsize=8.5)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.title.set_color(TEXT)
    for spine in ax.spines.values():
        spine.set_color("#1F2937")
    ax.grid(color="#1F2937", linestyle="--", linewidth=0.5, alpha=0.6)


def _save(fig: plt.Figure, path: Path) -> None:
    fig.patch.set_facecolor(BG)
    fig.tight_layout()
    fig.savefig(path, dpi=140, facecolor=BG, bbox_inches="tight")
    plt.close(fig)


def evaluate_artifacts(dataset_id: str) -> None:
    ensure_directories()
    m_path = ARTIFACTS_DIR / dataset_id / "metrics.json"
    if not m_path.exists():
        raise FileNotFoundError(f"Metrics file not found: {m_path}. Run training first.")
    metrics = json.loads(m_path.read_text(encoding="utf-8"))
    out_dir = EVAL_REPORTS_DIR / dataset_id
    out_dir.mkdir(parents=True, exist_ok=True)
    models = metrics["models"]
    selected_key = metrics["selected_model_key"]

    # 1. ROC Curves
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    _style_ax(ax)
    ax.plot([0, 1], [0, 1], "--", color=MUTED, linewidth=1, label="Random (AUC=0.50)")
    for idx, (k, info) in enumerate(models.items()):
        pts = info["curves"]["roc_curve"]
        fpr = [p["fpr"] for p in pts]
        tpr = [p["tpr"] for p in pts]
        auc = info["test_metrics"]["roc_auc"]
        lw = 2.6 if k == selected_key else 1.4
        ax.plot(fpr, tpr, color=PALETTE[idx % len(PALETTE)], linewidth=lw, label=f"{info['display_name']} ({auc:.3f})")
    ax.set_title(f"{metrics['display_name']} — ROC Curves (Untouched Test Set)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(facecolor=PANEL, edgecolor="#374151", labelcolor=TEXT, fontsize=8, loc="lower right")
    _save(fig, out_dir / "roc_curves.png")

    # 2. Precision-Recall Curves
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    _style_ax(ax)
    for idx, (k, info) in enumerate(models.items()):
        pts = info["curves"]["pr_curve"]
        rec = [p["recall"] for p in pts]
        prec = [p["precision"] for p in pts]
        ap = info["test_metrics"]["pr_auc"]
        lw = 2.6 if k == selected_key else 1.4
        ax.plot(rec, prec, color=PALETTE[idx % len(PALETTE)], linewidth=lw, label=f"{info['display_name']} (AP={ap:.3f})")
    ax.set_title(f"{metrics['display_name']} — Precision-Recall Curves (Untouched Test Set)")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(facecolor=PANEL, edgecolor="#374151", labelcolor=TEXT, fontsize=8, loc="lower left")
    _save(fig, out_dir / "pr_curves.png")

    # 3. Confusion Matrix (Selected Model)
    cm = np.array(models[selected_key]["test_metrics"]["confusion_matrix"]["matrix"])
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Pred Retain", "Pred Churn"],
        yticklabels=["Actual Retain", "Actual Churn"],
        ax=ax,
        annot_kws={"size": 14, "weight": "bold"},
    )
    ax.set_title(f"Confusion Matrix — {models[selected_key]['display_name']}\n(Test Set, thr={models[selected_key]['test_metrics']['threshold']:.3f})", color=TEXT, pad=10)
    ax.tick_params(colors=TEXT)
    _save(fig, out_dir / "confusion_matrix.png")

    # 4. Model Comparison Bar Chart
    names = [info["display_name"] for info in models.values()]
    accs = [info["test_metrics"]["accuracy"] for info in models.values()]
    f1s = [info["test_metrics"]["f1_score"] for info in models.values()]
    rocs = [info["test_metrics"]["roc_auc"] for info in models.values()]
    prs = [info["test_metrics"]["pr_auc"] for info in models.values()]
    x = np.arange(len(names))
    w = 0.2
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    _style_ax(ax)
    ax.bar(x - 1.5 * w, accs, width=w, label="Accuracy", color="#3B82F6")
    ax.bar(x - 0.5 * w, f1s, width=w, label="F1 (Churn)", color="#8B5CF6")
    ax.bar(x + 0.5 * w, rocs, width=w, label="ROC-AUC", color="#06B6D4")
    ax.bar(x + 1.5 * w, prs, width=w, label="PR-AUC", color="#10B981")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right", color=TEXT, fontsize=8.5)
    ax.set_ylim(0, 1.08)
    ax.set_title(f"{metrics['display_name']} — Model Comparison (Untouched 30% Test Set)")
    ax.legend(facecolor=PANEL, edgecolor="#374151", labelcolor=TEXT, fontsize=8.5, ncol=4)
    _save(fig, out_dir / "model_comparison.png")

    # 5. Calibration Curve
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    _style_ax(ax)
    ax.plot([0, 1], [0, 1], "--", color=MUTED, label="Perfect calibration")
    for idx, (k, info) in enumerate(models.items()):
        cal = info["curves"]["calibration_curve"]
        if not cal:
            continue
        ax.plot(
            [p["mean_predicted"] for p in cal],
            [p["fraction_positive"] for p in cal],
            marker="o",
            markersize=4,
            linewidth=2.2 if k == selected_key else 1.2,
            color=PALETTE[idx % len(PALETTE)],
            label=f"{info['display_name']} (Brier={info['test_metrics']['brier_score']:.3f})",
        )
    ax.set_title(f"{metrics['display_name']} — Probability Calibration Curves")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Fraction of Positives")
    ax.legend(facecolor=PANEL, edgecolor="#374151", labelcolor=TEXT, fontsize=8)
    _save(fig, out_dir / "calibration_curve.png")

    # 6. Learning Curve
    lc = metrics.get("learning_curve", [])
    if lc:
        fig, ax = plt.subplots(figsize=(7.2, 4.6))
        _style_ax(ax)
        sizes = [p["train_size"] for p in lc]
        tr = [p["train_f1_mean"] for p in lc]
        va = np.array([p["val_f1_mean"] for p in lc])
        vs = np.array([p["val_f1_std"] for p in lc])
        ax.plot(sizes, tr, "o-", color="#3B82F6", label="Training F1")
        ax.plot(sizes, va, "o-", color="#10B981", label="CV Validation F1")
        ax.fill_between(sizes, va - vs, va + vs, color="#10B981", alpha=0.18)
        ax.set_title(f"Learning Curve — {models[selected_key]['display_name']}")
        ax.set_xlabel("Training Examples")
        ax.set_ylabel("Churn F1-Score")
        ax.legend(facecolor=PANEL, edgecolor="#374151", labelcolor=TEXT)
        _save(fig, out_dir / "learning_curve.png")

    # 7. Feature Importance
    fi = models[selected_key].get("feature_importance", [])[:15]
    if fi:
        fig, ax = plt.subplots(figsize=(8.2, 5.5))
        _style_ax(ax)
        labels = [f["feature"] for f in reversed(fi)]
        vals = [f["importance"] for f in reversed(fi)]
        ax.barh(labels, vals, color="#06B6D4", height=0.65)
        ax.set_title(f"Top Feature Importances — {models[selected_key]['display_name']}")
        ax.set_xlabel("Importance Score")
        _save(fig, out_dir / "feature_importance.png")

    print(f"[{dataset_id}] Evaluation plots saved to {out_dir}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate evaluation charts from saved model metrics.")
    parser.add_argument("--dataset", choices=["all", "telecom", "ibm_telco"], default="all")
    args = parser.parse_args()
    targets = ["telecom", "ibm_telco"] if args.dataset == "all" else [args.dataset]
    for ds in targets:
        evaluate_artifacts(ds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
