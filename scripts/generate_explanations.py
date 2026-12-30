"""Generate global SHAP, permutation importance, and PDP/ICE artifacts and plots."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.config import XAI_REPORTS_DIR, ensure_directories
from ml.explainability.explainer import compute_global_explainability

BG = "#0B1120"
PANEL = "#111827"
TEXT = "#F8FAFC"
MUTED = "#94A3B8"


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=MUTED, labelsize=8.5)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.title.set_color(TEXT)
    for spine in ax.spines.values():
        spine.set_color("#1F2937")
    ax.grid(color="#1F2937", linestyle="--", linewidth=0.5, alpha=0.5)


def _save(fig: plt.Figure, path: Path) -> None:
    fig.patch.set_facecolor(BG)
    fig.tight_layout()
    fig.savefig(path, dpi=140, facecolor=BG, bbox_inches="tight")
    plt.close(fig)


def generate_explanations(dataset_id: str, sample_size: int = 200) -> None:
    ensure_directories()
    payload = compute_global_explainability(dataset_id, sample_size=sample_size, save_json=True)
    out_dir = XAI_REPORTS_DIR / dataset_id
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Global SHAP Importance Bar Chart
    gi = payload["global_importance"][:15]
    if gi:
        fig, ax = plt.subplots(figsize=(8.6, 5.5))
        _style_ax(ax)
        labels = [g["label"] for g in reversed(gi)]
        vals = [g["mean_abs_shap"] for g in reversed(gi)]
        ax.barh(labels, vals, color="#3B82F6", height=0.65)
        ax.set_title(f"Global SHAP Feature Importance — {dataset_id} ({payload['output_space']})")
        ax.set_xlabel("mean(|SHAP value|)")
        _save(fig, out_dir / "shap_global_bar.png")

    # 2. Beeswarm plot
    bs = payload["beeswarm"][:12]
    if bs:
        fig, ax = plt.subplots(figsize=(9.2, 5.8))
        _style_ax(ax)
        rng = np.random.default_rng(42)
        for row_idx, item in enumerate(reversed(bs)):
            xs = [p["shap"] for p in item["points"]]
            cs = [p["norm_value"] for p in item["points"]]
            ys = row_idx + rng.uniform(-0.22, 0.22, size=len(xs))
            sc = ax.scatter(xs, ys, c=cs, cmap="coolwarm", s=16, alpha=0.8)
        ax.axvline(0.0, color=MUTED, linewidth=1.0, linestyle="--")
        ax.set_yticks(range(len(bs)))
        ax.set_yticklabels([b["label"] for b in reversed(bs)], color=TEXT, fontsize=8.5)
        ax.set_xlabel(f"SHAP Value ({payload['output_space']})")
        ax.set_title(f"SHAP Beeswarm Summary — {dataset_id}")
        cbar = fig.colorbar(sc, ax=ax, shrink=0.75)
        cbar.set_label("Normalized Feature Value (Low -> High)", color=TEXT, fontsize=8)
        cbar.ax.tick_params(colors=MUTED)
        _save(fig, out_dir / "shap_beeswarm.png")

    # 3. PDP + ICE Plot
    pdp_ice = payload.get("pdp_ice", [])
    if pdp_ice:
        fig, axes = plt.subplots(1, len(pdp_ice), figsize=(4.5 * len(pdp_ice), 4.0))
        axes_arr = np.atleast_1d(axes).ravel()
        for ax, item in zip(axes_arr, pdp_ice):
            _style_ax(ax)
            grid = item["grid"]
            for line in item["ice_lines"]:
                ax.plot(grid, line, color="#3B82F6", alpha=0.22, linewidth=1.0)
            ax.plot(grid, item["pdp"], color="#F59E0B", linewidth=2.5, label="PDP Mean")
            ax.set_title(item["label"], fontsize=9.5)
            ax.set_xlabel("Standardized Feature Value")
            ax.set_ylabel("Predicted Churn Prob")
            ax.legend(facecolor=PANEL, edgecolor="#374151", labelcolor=TEXT, fontsize=7.5)
        _save(fig, out_dir / "pdp_ice.png")

    print(
        f"[{dataset_id}] Global explainability saved: {payload['explainer_type']} ({payload['output_space']}), "
        f"top feature={gi[0]['label'] if gi else 'N/A'}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate global explainability artifacts and plots.")
    parser.add_argument("--dataset", choices=["all", "telecom", "ibm_telco"], default="all")
    parser.add_argument("--samples", type=int, default=200)
    args = parser.parse_args()
    targets = ["telecom", "ibm_telco"] if args.dataset == "all" else [args.dataset]
    for ds in targets:
        generate_explanations(ds, sample_size=args.samples)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
