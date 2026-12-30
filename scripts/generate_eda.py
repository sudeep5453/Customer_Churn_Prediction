"""Automated Exploratory Data Analysis (EDA) for Telecom and IBM Telco datasets."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.config import DATASET_SPECS, EDA_REPORTS_DIR, ensure_directories
from ml.preprocessing.pipeline import load_processed_dataset

# Dark SaaS theme aligned with ChurnInsight AI design tokens
BG = "#0B1120"
PANEL = "#111827"
TEXT = "#F8FAFC"
MUTED = "#94A3B8"
BLUE = "#3B82F6"
CYAN = "#06B6D4"
VIOLET = "#8B5CF6"
GREEN = "#10B981"
AMBER = "#F59E0B"
RED = "#EF4444"


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.title.set_color(TEXT)
    for spine in ax.spines.values():
        spine.set_color("#1F2937")
    ax.grid(color="#1F2937", linestyle="--", linewidth=0.5, alpha=0.6)


def _save_fig(fig: plt.Figure, path: Path) -> None:
    fig.patch.set_facecolor(BG)
    fig.tight_layout()
    fig.savefig(path, dpi=140, facecolor=BG, bbox_inches="tight")
    plt.close(fig)


def run_eda(dataset_id: str) -> dict[str, Any]:
    ensure_directories()
    spec = DATASET_SPECS[dataset_id]
    df = load_processed_dataset(dataset_id)
    out_dir = EDA_REPORTS_DIR / dataset_id
    out_dir.mkdir(parents=True, exist_ok=True)
    target = spec["target_col"]

    # Overview stats
    num_cols = [c for c in spec["numeric_features"] if c in df.columns]
    cat_cols = [c for c in spec["categorical_features"] if c in df.columns]
    missing = {c: int(df[c].isna().sum()) for c in df.columns}
    dups = int(df.duplicated().sum())
    churn_count = int((df[target] == 1).sum())
    stay_count = int((df[target] == 0).sum())
    churn_rate = round(churn_count / max(len(df), 1), 6)

    # Outlier counts via IQR
    outliers: dict[str, dict[str, Any]] = {}
    for col in num_cols:
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        cnt = int(((s < lo) | (s > hi)).sum())
        outliers[col] = {
            "q1": round(q1, 3),
            "q3": round(q3, 3),
            "iqr": round(iqr, 3),
            "lower_fence": round(lo, 3),
            "upper_fence": round(hi, 3),
            "outlier_count": cnt,
            "outlier_pct": round(cnt / max(len(s), 1) * 100, 2),
        }

    # Numeric summary
    num_summary = {}
    for col in num_cols:
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        num_summary[col] = {
            "count": int(len(s)),
            "mean": round(float(s.mean()), 3),
            "std": round(float(s.std()), 3),
            "min": round(float(s.min()), 3),
            "median": round(float(s.median()), 3),
            "max": round(float(s.max()), 3),
            "skew": round(float(s.skew()), 3),
        }

    # Categorical churn rates
    cat_churn_rates: dict[str, list[dict[str, Any]]] = {}
    for col in cat_cols:
        grp = (
            df.groupby(df[col].astype(str))[target]
            .agg(["count", "mean"])
            .sort_values("count", ascending=False)
            .head(15)
        )
        cat_churn_rates[col] = [
            {"category": str(k), "count": int(row["count"]), "churn_rate": round(float(row["mean"]), 4)}
            for k, row in grp.iterrows()
        ]

    # 1. Target class distribution plot
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    _style_ax(ax)
    bars = ax.bar(["Retained (0)", "Churned (1)"], [stay_count, churn_count], color=[GREEN, RED], width=0.55)
    for b, cnt in zip(bars, [stay_count, churn_count]):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + len(df) * 0.015, f"{cnt:,}\n({cnt/len(df):.1%})", ha="center", color=TEXT, fontsize=10, fontweight="bold")
    ax.set_title(f"{spec['display_name']} — Target Class Distribution")
    ax.set_ylabel("Customer Count")
    ax.set_ylim(0, max(stay_count, churn_count) * 1.18)
    _save_fig(fig, out_dir / "target_distribution.png")

    # 2. Correlation heatmap (numeric features + churn)
    corr_cols = num_cols + [target]
    corr_df = df[corr_cols].apply(pd.to_numeric, errors="coerce").corr()
    fig, ax = plt.subplots(figsize=(10, 8) if len(corr_cols) > 8 else (6.5, 5.2))
    sns.heatmap(
        corr_df,
        cmap="coolwarm",
        center=0,
        annot=len(corr_cols) <= 8,
        fmt=".2f",
        linewidths=0.4,
        linecolor=BG,
        ax=ax,
        cbar_kws={"shrink": 0.8},
    )
    ax.set_title(f"{spec['display_name']} — Numeric Feature Correlation Heatmap", color=TEXT, pad=12)
    ax.tick_params(colors=TEXT, labelsize=8)
    _save_fig(fig, out_dir / "correlation_heatmap.png")

    # 3. Numeric feature distributions
    plot_nums = num_cols[:9]
    n_rows = int(np.ceil(len(plot_nums) / 3))
    fig, axes = plt.subplots(n_rows, 3, figsize=(13, 3.3 * n_rows))
    axes_flat = np.atleast_1d(axes).ravel()
    for i, col in enumerate(plot_nums):
        ax = axes_flat[i]
        _style_ax(ax)
        s0 = pd.to_numeric(df.loc[df[target] == 0, col], errors="coerce").dropna()
        s1 = pd.to_numeric(df.loc[df[target] == 1, col], errors="coerce").dropna()
        ax.hist(s0, bins=25, alpha=0.65, color=CYAN, label="Retain", density=True)
        ax.hist(s1, bins=25, alpha=0.65, color=RED, label="Churn", density=True)
        ax.set_title(col.replace("_", " ").title(), fontsize=10)
        if i == 0:
            ax.legend(facecolor=PANEL, edgecolor="#374151", labelcolor=TEXT, fontsize=8)
    for j in range(len(plot_nums), len(axes_flat)):
        axes_flat[j].set_visible(False)
    fig.suptitle(f"{spec['display_name']} — Numeric Distributions by Churn Status", color=TEXT, fontsize=12, y=1.01)
    _save_fig(fig, out_dir / "numeric_distributions.png")

    # 4. Outlier boxplots
    fig, axes = plt.subplots(n_rows, 3, figsize=(13, 2.8 * n_rows))
    axes_flat = np.atleast_1d(axes).ravel()
    for i, col in enumerate(plot_nums):
        ax = axes_flat[i]
        _style_ax(ax)
        vals = pd.to_numeric(df[col], errors="coerce").dropna()
        bp = ax.boxplot(vals, vert=False, patch_artist=True, boxprops=dict(facecolor=BLUE, alpha=0.65, color=CYAN), medianprops=dict(color=TEXT), flierprops=dict(marker="o", markersize=2, markerfacecolor=AMBER, alpha=0.5))
        ax.set_title(f"{col.replace('_', ' ').title()} ({outliers[col]['outlier_pct']}% IQR outliers)", fontsize=9)
        ax.set_yticks([])
    for j in range(len(plot_nums), len(axes_flat)):
        axes_flat[j].set_visible(False)
    fig.suptitle(f"{spec['display_name']} — Outlier Boxplots (IQR Rule)", color=TEXT, fontsize=12, y=1.01)
    _save_fig(fig, out_dir / "outlier_boxplots.png")

    # 5. Dataset-specific domain analyses
    generated_plots = [
        "target_distribution.png",
        "correlation_heatmap.png",
        "numeric_distributions.png",
        "outlier_boxplots.png",
    ]
    if dataset_id == "telecom":
        # Customer service calls vs churn
        fig, ax = plt.subplots(figsize=(8, 4.5))
        _style_ax(ax)
        cs = df.groupby("customer_service_calls")[target].agg(["count", "mean"]).reset_index()
        ax.bar(cs["customer_service_calls"], cs["mean"] * 100, color=AMBER, alpha=0.85, width=0.65)
        for _, r in cs.iterrows():
            ax.text(r["customer_service_calls"], r["mean"] * 100 + 1.5, f"{r['mean']:.0%}\n(n={int(r['count'])})", ha="center", color=TEXT, fontsize=7.5)
        ax.set_title("Churn Rate by Customer Service Calls (Telecom)")
        ax.set_xlabel("Number of Customer Service Calls")
        ax.set_ylabel("Observed Churn Rate (%)")
        _save_fig(fig, out_dir / "service_calls_vs_churn.png")
        generated_plots.append("service_calls_vs_churn.png")

        # Subscription plans (international_plan & voice_mail_plan) vs churn
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
        for ax, col in zip(axes, ["international_plan", "voice_mail_plan"]):
            _style_ax(ax)
            g = df.groupby(col)[target].agg(["count", "mean"]).reset_index()
            bars = ax.bar(g[col].astype(str), g["mean"] * 100, color=[BLUE, RED], width=0.5)
            for b, _, cnt, rate in zip(bars, g[col], g["count"], g["mean"]):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{rate:.1%}\n(n={cnt})", ha="center", color=TEXT, fontsize=9)
            ax.set_title(f"Churn Rate by {col.replace('_', ' ').title()}")
            ax.set_ylabel("Churn Rate (%)")
            ax.set_ylim(0, max(g["mean"].max() * 125, 20))
        _save_fig(fig, out_dir / "plans_vs_churn.png")
        generated_plots.append("plans_vs_churn.png")

    elif dataset_id == "ibm_telco":
        # Tenure vs churn
        df_tmp = df.copy()
        df_tmp["tenure_bin"] = pd.cut(df_tmp["tenure"], bins=[-1, 12, 24, 36, 48, 60, 72], labels=["0-12m", "13-24m", "25-36m", "37-48m", "49-60m", "61-72m"])
        fig, ax = plt.subplots(figsize=(8, 4.4))
        _style_ax(ax)
        tg = df_tmp.groupby("tenure_bin", observed=False)[target].agg(["count", "mean"]).reset_index()
        ax.bar(tg["tenure_bin"].astype(str), tg["mean"] * 100, color=VIOLET, width=0.55)
        for i, r in tg.iterrows():
            ax.text(i, r["mean"] * 100 + 1.2, f"{r['mean']:.1%}\n(n={int(r['count'])})", ha="center", color=TEXT, fontsize=8.5)
        ax.set_title("Churn Rate by Tenure Band (IBM Telco)")
        ax.set_ylabel("Observed Churn Rate (%)")
        ax.set_ylim(0, max(tg["mean"].max() * 125, 20))
        _save_fig(fig, out_dir / "tenure_vs_churn.png")
        generated_plots.append("tenure_vs_churn.png")

        # Contract & Internet Service vs churn
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
        for ax, col in zip(axes, ["contract", "internet_service"]):
            _style_ax(ax)
            g = df.groupby(col)[target].agg(["count", "mean"]).reset_index()
            bars = ax.bar(g[col].astype(str), g["mean"] * 100, color=[RED, AMBER, GREEN][: len(g)], width=0.55)
            for b, cnt, rate in zip(bars, g["count"], g["mean"]):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{rate:.1%}\n(n={cnt})", ha="center", color=TEXT, fontsize=8.5)
            ax.set_title(f"Churn Rate by {col.replace('_', ' ').title()}")
            ax.set_ylabel("Churn Rate (%)")
            ax.set_ylim(0, max(g["mean"].max() * 125, 20))
        _save_fig(fig, out_dir / "contract_and_internet_vs_churn.png")
        generated_plots.append("contract_and_internet_vs_churn.png")

        # Monthly charges vs churn
        fig, ax = plt.subplots(figsize=(8, 4.3))
        _style_ax(ax)
        ax.hist(df.loc[df[target] == 0, "monthly_charges"], bins=30, alpha=0.65, color=CYAN, label="Retain")
        ax.hist(df.loc[df[target] == 1, "monthly_charges"], bins=30, alpha=0.65, color=RED, label="Churn")
        ax.set_title("Monthly Charges Distribution by Churn Status (IBM Telco)")
        ax.set_xlabel("Monthly Charges ($)")
        ax.set_ylabel("Customer Count")
        ax.legend(facecolor=PANEL, edgecolor="#374151", labelcolor=TEXT)
        _save_fig(fig, out_dir / "monthly_charges_vs_churn.png")
        generated_plots.append("monthly_charges_vs_churn.png")

    # Save structured statistics JSON for API & frontend
    stats: dict[str, Any] = {
        "dataset_id": dataset_id,
        "display_name": spec["display_name"],
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "duplicate_rows": dups,
        "missing_values": missing,
        "missing_total": int(sum(missing.values())),
        "target_distribution": {
            "retain_0": stay_count,
            "churn_1": churn_count,
            "churn_rate": churn_rate,
            "imbalance_ratio": round(stay_count / max(churn_count, 1), 3),
        },
        "numeric_summary": num_summary,
        "outlier_summary_iqr": outliers,
        "categorical_churn_rates": cat_churn_rates,
        "correlation_with_target": {
            c: round(float(corr_df.loc[c, target]), 4)
            for c in num_cols
            if pd.notna(corr_df.loc[c, target])
        },
        "plots": generated_plots,
    }
    stats_path = out_dir / "eda_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"[{dataset_id}] EDA complete: {len(generated_plots)} plots + eda_stats.json saved to {out_dir}")
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Run EDA and generate plots for ChurnInsight AI.")
    parser.add_argument("--dataset", choices=["all", "telecom", "ibm_telco"], default="all")
    args = parser.parse_args()
    targets = ["telecom", "ibm_telco"] if args.dataset == "all" else [args.dataset]
    for ds in targets:
        run_eda(ds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
