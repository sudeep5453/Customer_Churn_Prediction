"""Data quality, PSI drift, Jensen-Shannon divergence, KS test, and OOD input detection."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp


def population_stability_index(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    exp = np.asarray(expected, dtype=float)
    act = np.asarray(actual, dtype=float)
    exp = exp[np.isfinite(exp)]
    act = act[np.isfinite(act)]
    if len(exp) < 10 or len(act) < 10:
        return 0.0

    quantiles = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.percentile(exp, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp, bins=edges)
    act_counts, _ = np.histogram(act, bins=edges)
    exp_pct = np.clip(exp_counts / max(len(exp), 1), 1e-4, 1.0)
    act_pct = np.clip(act_counts / max(len(act), 1), 1e-4, 1.0)
    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return round(max(0.0, psi), 5)


def jensen_shannon_divergence(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Compute bounded Jensen-Shannon divergence [0, 1] between two numeric distributions."""
    exp = np.asarray(expected, dtype=float)
    act = np.asarray(actual, dtype=float)
    exp = exp[np.isfinite(exp)]
    act = act[np.isfinite(act)]
    if len(exp) < 10 or len(act) < 10:
        return 0.0
    edges = np.unique(np.percentile(exp, np.linspace(0, 100, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    p, _ = np.histogram(exp, bins=edges)
    q, _ = np.histogram(act, bins=edges)
    p = np.clip(p.astype(float) / max(p.sum(), 1.0), 1e-6, 1.0)
    q = np.clip(q.astype(float) / max(q.sum(), 1.0), 1e-6, 1.0)
    dist = float(jensenshannon(p, q, base=2.0))
    if not np.isfinite(dist):
        return 0.0
    return round(dist * dist, 5)


def compute_feature_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    numeric_cols: list[str],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for col in numeric_cols:
        if col not in reference_df.columns or col not in current_df.columns:
            continue
        ref_vals = pd.to_numeric(reference_df[col], errors="coerce").dropna().to_numpy()
        cur_vals = pd.to_numeric(current_df[col], errors="coerce").dropna().to_numpy()
        missing_rate = float(pd.to_numeric(current_df[col], errors="coerce").isna().mean()) if len(current_df) else 0.0

        if len(ref_vals) < 10 or len(cur_vals) < 10:
            out.append({
                "feature": col,
                "psi": 0.0,
                "js_divergence": 0.0,
                "ks_stat": 0.0,
                "ks_p_value": 1.0,
                "status": "insufficient_data",
                "ref_mean": round(float(np.mean(ref_vals)), 3) if len(ref_vals) else None,
                "cur_mean": round(float(np.mean(cur_vals)), 3) if len(cur_vals) else None,
                "missing_rate": round(missing_rate, 4),
            })
            continue

        psi = population_stability_index(ref_vals, cur_vals)
        jsd = jensen_shannon_divergence(ref_vals, cur_vals)
        ks = ks_2samp(ref_vals, cur_vals)
        status = "stable" if (psi < 0.10 and jsd < 0.05) else ("moderate_drift" if psi < 0.25 else "significant_drift")
        out.append({
            "feature": col,
            "psi": psi,
            "js_divergence": jsd,
            "ks_stat": round(float(ks.statistic), 4),
            "ks_p_value": round(float(ks.pvalue), 6),
            "status": status,
            "ref_mean": round(float(np.mean(ref_vals)), 3),
            "cur_mean": round(float(np.mean(cur_vals)), 3),
            "missing_rate": round(missing_rate, 4),
        })
    out.sort(key=lambda r: (r["psi"], r["js_divergence"]), reverse=True)
    return out


def build_ood_profile(X_train_raw: pd.DataFrame, numeric_cols: list[str], categorical_cols: list[str]) -> dict[str, Any]:
    """Fit simple, interpretable training-domain bounds for out-of-distribution (OOD) detection."""
    numeric_stats: dict[str, dict[str, float]] = {}
    for col in numeric_cols:
        if col not in X_train_raw.columns:
            continue
        s = pd.to_numeric(X_train_raw[col], errors="coerce").dropna()
        if len(s) == 0:
            continue
        numeric_stats[col] = {
            "mean": float(s.mean()),
            "std": float(max(s.std(), 1e-6)),
            "min": float(s.min()),
            "max": float(s.max()),
            "p01": float(s.quantile(0.01)),
            "p99": float(s.quantile(0.99)),
        }
    cat_allowed: dict[str, list[str]] = {}
    for col in categorical_cols:
        if col not in X_train_raw.columns:
            continue
        cat_allowed[col] = sorted([str(v) for v in X_train_raw[col].dropna().unique().tolist()])
    return {"numeric_stats": numeric_stats, "categorical_allowed": cat_allowed}


def assess_ood_instance(features: dict[str, Any], ood_profile: dict[str, Any] | None) -> dict[str, Any]:
    """Flag unusual, extreme, unseen-category, or missing inputs relative to training distribution."""
    if not ood_profile:
        return {"is_ood": False, "data_quality_status": "unknown", "warnings": [], "flagged_features": [], "missing_features": []}

    warnings: list[str] = []
    flagged: list[str] = []
    missing: list[str] = []

    for col, st in ood_profile.get("numeric_stats", {}).items():
        val = features.get(col)
        if val is None or (isinstance(val, float) and np.isnan(val)) or str(val).strip() == "":
            missing.append(col)
            continue
        try:
            fval = float(val)
        except (TypeError, ValueError):
            flagged.append(col)
            warnings.append(f"{col} has non-numeric value '{val}'.")
            continue
        z = abs(fval - st["mean"]) / max(st["std"], 1e-6)
        if fval < st["min"] or fval > st["max"]:
            flagged.append(col)
            warnings.append(f"{col}={fval:.2f} is outside training range [{st['min']:.2f}, {st['max']:.2f}].")
        elif z > 3.5:
            flagged.append(col)
            warnings.append(f"{col}={fval:.2f} is an extreme outlier (|z|={z:.1f} vs train).")

    for col, allowed in ood_profile.get("categorical_allowed", {}).items():
        val = features.get(col)
        if val is None or str(val).strip() == "":
            missing.append(col)
            continue
        sval = str(val).strip()
        if allowed and sval not in allowed:
            flagged.append(col)
            warnings.append(f"{col}='{sval}' was unseen during model training.")

    is_ood = len(flagged) >= 1
    if missing:
        warnings.append(f"Missing inputs imputed by training pipeline: {', '.join(missing[:5])}.")
    status = "warning_ood" if is_ood else ("warning_missing" if missing else "good")
    return {
        "is_ood": is_ood,
        "data_quality_status": status,
        "warnings": warnings[:8],
        "flagged_features": sorted(set(flagged)),
        "missing_features": sorted(set(missing)),
    }
