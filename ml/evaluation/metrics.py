"""Comprehensive binary classification evaluation, calibration (ECE), threshold sweep, and fairness metrics."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        v = float(value)
        return default if (math.isnan(v) or math.isinf(v)) else round(v, 6)
    except Exception:
        return default


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) using equal-width bins over [0, 1]."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    if len(y_true) == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        acc = float(np.mean(y_true[mask]))
        conf = float(np.mean(y_prob[mask]))
        ece += (cnt / n) * abs(acc - conf)
    return _safe_float(ece)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute exhaustive classification, error-rate, and calibration metrics."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 1e-7, 1.0 - 1e-7)
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    rec = recall_score(y_true, y_pred, zero_division=0)

    try:
        roc_auc = roc_auc_score(y_true, y_prob)
    except Exception:
        roc_auc = 0.0
    try:
        pr_auc = average_precision_score(y_true, y_prob)
    except Exception:
        pr_auc = 0.0
    try:
        ll = log_loss(y_true, y_prob, labels=[0, 1])
    except Exception:
        ll = 0.0
    try:
        kappa = cohen_kappa_score(y_true, y_pred)
    except Exception:
        kappa = 0.0

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Not Churn", "Churn"],
        output_dict=True,
        zero_division=0,
    )

    return {
        "threshold": _safe_float(threshold, 0.5),
        "accuracy": _safe_float(accuracy_score(y_true, y_pred)),
        "precision": _safe_float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": _safe_float(rec),
        "sensitivity": _safe_float(rec),
        "f1_score": _safe_float(f1_score(y_true, y_pred, zero_division=0)),
        "macro_f1": _safe_float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": _safe_float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "roc_auc": _safe_float(roc_auc),
        "pr_auc": _safe_float(pr_auc),
        "balanced_accuracy": _safe_float(balanced_accuracy_score(y_true, y_pred)),
        "specificity": _safe_float(specificity),
        "fpr": _safe_float(fpr),
        "fnr": _safe_float(fnr),
        "mcc": _safe_float(matthews_corrcoef(y_true, y_pred)),
        "cohens_kappa": _safe_float(kappa),
        "brier_score": _safe_float(brier_score_loss(y_true, y_prob)),
        "log_loss": _safe_float(ll),
        "ece": expected_calibration_error(y_true, y_prob, n_bins=10),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
            "matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        },
        "classification_report": report_dict,
    }


def optimize_threshold_on_validation(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric: str = "f1",
    min_recall: float = 0.0,
) -> dict[str, float]:
    """Select the optimal probability decision threshold strictly using validation/OOF predictions."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    candidates = np.linspace(0.10, 0.90, 161)

    best_thr = 0.5
    best_score = -1.0
    best_f1 = 0.0
    best_prec = 0.0
    best_rec = 0.0

    for thr in candidates:
        y_pred = (y_prob >= thr).astype(int)
        rec = float(recall_score(y_true, y_pred, zero_division=0))
        prec = float(precision_score(y_true, y_pred, zero_division=0))
        f1 = float(f1_score(y_true, y_pred, zero_division=0))
        bal_acc = float(balanced_accuracy_score(y_true, y_pred))

        if rec < min_recall:
            continue
        if metric == "f1":
            score = f1
        elif metric == "balanced_accuracy":
            score = bal_acc
        elif metric == "recall_focused":
            score = 0.60 * rec + 0.40 * prec
        else:
            score = f1

        if score > best_score:
            best_score = score
            best_thr = float(thr)
            best_f1 = f1
            best_prec = prec
            best_rec = rec

    return {
        "threshold": round(best_thr, 4),
        "val_objective": metric,
        "val_f1_at_threshold": round(best_f1, 6),
        "val_precision_at_threshold": round(best_prec, 6),
        "val_recall_at_threshold": round(best_rec, 6),
    }


def compute_threshold_sweep(y_true: np.ndarray, y_prob: np.ndarray, n_points: int = 33) -> list[dict[str, float]]:
    """Compute precision, recall, F1, balanced accuracy, and accuracy across decision thresholds."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    rows: list[dict[str, float]] = []
    for thr in np.linspace(0.10, 0.90, n_points):
        y_pred = (y_prob >= thr).astype(int)
        rows.append({
            "threshold": round(float(thr), 3),
            "accuracy": _safe_float(accuracy_score(y_true, y_pred)),
            "precision": _safe_float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": _safe_float(recall_score(y_true, y_pred, zero_division=0)),
            "f1_score": _safe_float(f1_score(y_true, y_pred, zero_division=0)),
            "balanced_accuracy": _safe_float(balanced_accuracy_score(y_true, y_pred)),
        })
    return rows


def compute_curve_points(y_true: np.ndarray, y_prob: np.ndarray, max_points: int = 80) -> dict[str, Any]:
    """Compute downsampled ROC, Precision-Recall, Calibration, and Threshold Sweep curves."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 1e-7, 1.0 - 1e-7)

    fpr, tpr, roc_thr = roc_curve(y_true, y_prob)
    roc_idx = np.linspace(0, len(fpr) - 1, min(max_points, len(fpr)), dtype=int)
    roc_points = [
        {"fpr": _safe_float(fpr[i]), "tpr": _safe_float(tpr[i]), "threshold": _safe_float(roc_thr[i])}
        for i in roc_idx
    ]

    prec, rec, pr_thr = precision_recall_curve(y_true, y_prob)
    pr_idx = np.linspace(0, len(rec) - 1, min(max_points, len(rec)), dtype=int)
    pr_points = [
        {
            "recall": _safe_float(rec[i]),
            "precision": _safe_float(prec[i]),
            "threshold": _safe_float(pr_thr[i]) if i < len(pr_thr) else 1.0,
        }
        for i in pr_idx
    ]

    try:
        prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=10, strategy="quantile")
        cal_points = [
            {"mean_predicted": _safe_float(p), "fraction_positive": _safe_float(t)}
            for p, t in zip(prob_pred, prob_true)
        ]
    except Exception:
        cal_points = []

    return {
        "roc_curve": roc_points,
        "pr_curve": pr_points,
        "calibration_curve": cal_points,
        "threshold_sweep": compute_threshold_sweep(y_true, y_prob),
    }


def compute_majority_baseline(y_train: np.ndarray, y_test: np.ndarray) -> dict[str, Any]:
    majority_class = int(pd.Series(y_train).mode().iloc[0])
    y_prob = np.full(len(y_test), float(np.mean(y_train)), dtype=float)
    metrics = compute_classification_metrics(y_test, y_prob, threshold=0.5)
    y_pred = np.full(len(y_test), majority_class, dtype=int)
    metrics["accuracy"] = _safe_float(accuracy_score(y_test, y_pred))
    metrics["precision"] = _safe_float(precision_score(y_test, y_pred, zero_division=0))
    metrics["recall"] = _safe_float(recall_score(y_test, y_pred, zero_division=0))
    metrics["f1_score"] = _safe_float(f1_score(y_test, y_pred, zero_division=0))
    metrics["majority_class"] = majority_class
    return metrics


def compute_fairness_slices(
    df_meta: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    sensitive_cols: list[str],
    min_group_size: int = 20,
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    y_true = np.asarray(y_true, dtype=int)
    y_pred = (np.asarray(y_prob, dtype=float) >= threshold).astype(int)

    for col in sensitive_cols:
        if col not in df_meta.columns:
            continue
        series = df_meta[col].astype(str).reset_index(drop=True)
        groups: list[dict[str, Any]] = []
        for grp_val, idxs in series.groupby(series).groups.items():
            idx_arr = np.array(list(idxs), dtype=int)
            n = int(len(idx_arr))
            if n < min_group_size:
                groups.append({"group": str(grp_val), "count": n, "skipped": True, "reason": "sample_size_below_threshold"})
                continue
            yt = y_true[idx_arr]
            yp = y_pred[idx_arr]
            tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
            fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            groups.append({
                "group": str(grp_val),
                "count": n,
                "actual_churn_rate": _safe_float(np.mean(yt)),
                "predicted_positive_rate": _safe_float(np.mean(yp)),
                "recall": _safe_float(rec),
                "precision": _safe_float(prec),
                "fpr": _safe_float(fpr),
                "fnr": _safe_float(fnr),
                "skipped": False,
            })

        valid = [g for g in groups if not g.get("skipped")]
        gaps = {}
        if len(valid) >= 2:
            gaps = {
                "recall_gap": _safe_float(max(g["recall"] for g in valid) - min(g["recall"] for g in valid)),
                "fpr_gap": _safe_float(max(g["fpr"] for g in valid) - min(g["fpr"] for g in valid)),
                "fnr_gap": _safe_float(max(g["fnr"] for g in valid) - min(g["fnr"] for g in valid)),
                "selection_rate_gap": _safe_float(
                    max(g["predicted_positive_rate"] for g in valid) - min(g["predicted_positive_rate"] for g in valid)
                ),
            }
        results[col] = {"groups": groups, "disparity_gaps": gaps}
    return results


def bootstrap_confidence_interval(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    n_bootstrap: int = 300,
    seed: int = 42,
) -> dict[str, list[float]]:
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    n = len(y_true)
    accs, f1s, rocs, prs = [], [], [], []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if yt.min() == yt.max():
            continue
        yp = y_prob[idx]
        yhat = (yp >= threshold).astype(int)
        accs.append(accuracy_score(yt, yhat))
        f1s.append(f1_score(yt, yhat, zero_division=0))
        rocs.append(roc_auc_score(yt, yp))
        prs.append(average_precision_score(yt, yp))

    def _ci(arr: list[float]) -> list[float]:
        if not arr:
            return [0.0, 0.0]
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return [round(float(lo), 4), round(float(hi), 4)]

    return {
        "accuracy_95ci": _ci(accs),
        "f1_95ci": _ci(f1s),
        "roc_auc_95ci": _ci(rocs),
        "pr_auc_95ci": _ci(prs),
    }


def compute_dataset_quality_metrics(df: pd.DataFrame, numeric_cols: list[str], target_col: str, id_cols: list[str]) -> dict[str, Any]:
    """Comprehensive data quality metrics for the Dataset Quality Dashboard."""
    rows = len(df)
    cols = len(df.columns)
    total_cells = max(rows * cols, 1)
    missing_cells = int(df.isna().sum().sum())
    dup_rows = int(df.duplicated().sum())
    dup_ids = {c: int(df[c].duplicated().sum()) for c in id_cols if c in df.columns}
    missing_by_col = {c: int(df[c].isna().sum()) for c in df.columns if df[c].isna().sum() > 0}
    outlier_counts = {}
    for col in numeric_cols:
        if col not in df.columns:
            continue
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(s) < 4:
            continue
        q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
        iqr = q3 - q1
        cnt = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
        outlier_counts[col] = cnt
    return {
        "row_count": rows,
        "column_count": cols,
        "missing_cells": missing_cells,
        "missing_pct": round(missing_cells / total_cells * 100.0, 3),
        "completeness_pct": round((1.0 - missing_cells / total_cells) * 100.0, 3),
        "missing_by_column": missing_by_col,
        "duplicate_rows": dup_rows,
        "duplicate_ids": dup_ids,
        "iqr_outlier_counts": outlier_counts,
        "churn_rate": round(float(pd.to_numeric(df[target_col], errors="coerce").mean()), 4) if target_col in df.columns else None,
    }
