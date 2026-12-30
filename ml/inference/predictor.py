"""Calibrated inference service with bootstrap disagreement uncertainty & OOD detection."""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timezone
from typing import Any

import joblib
import numpy as np
import pandas as pd

from ml.config import ARTIFACTS_DIR, DATASET_SPECS, classify_risk_band
from ml.explainability.explainer import clear_explainer_cache
from ml.monitoring.drift import assess_ood_instance
from ml.preprocessing.pipeline import normalize_dataframe

_MODEL_CACHE: dict[str, dict[str, Any]] = {}
_CACHE_LOCK = threading.Lock()


def clear_model_cache(dataset_id: str | None = None) -> None:
    with _CACHE_LOCK:
        if dataset_id is None:
            _MODEL_CACHE.clear()
        else:
            _MODEL_CACHE.pop(dataset_id, None)
    clear_explainer_cache(dataset_id)


def is_model_trained(dataset_id: str) -> bool:
    art = ARTIFACTS_DIR / dataset_id
    return (art / "model.joblib").exists() and (art / "preprocessor.joblib").exists() and (art / "model_metadata.json").exists()


def load_active_artifact(dataset_id: str) -> dict[str, Any]:
    art = ARTIFACTS_DIR / dataset_id
    meta_path = art / "model_metadata.json"
    if not is_model_trained(dataset_id):
        raise FileNotFoundError(f"Model not trained for dataset '{dataset_id}'. Run training first.")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    signature = f"{meta.get('model_version')}:{meta.get('active_model_key')}:{meta.get('activated_at_utc', '')}"

    with _CACHE_LOCK:
        cached = _MODEL_CACHE.get(dataset_id)
        if cached and cached.get("signature") == signature:
            return cached

        model = joblib.load(art / "model.joblib")
        preprocessor = joblib.load(art / "preprocessor.joblib")
        schema = json.loads((art / "feature_schema.json").read_text(encoding="utf-8"))
        thr_cfg = json.loads((art / "threshold.json").read_text(encoding="utf-8"))
        unc_models = joblib.load(art / "uncertainty_models.joblib") if (art / "uncertainty_models.joblib").exists() else None
        ood_profile = joblib.load(art / "ood_profile.joblib") if (art / "ood_profile.joblib").exists() else None
        entry = {
            "signature": signature, "dataset_id": dataset_id,
            "model": model, "preprocessor": preprocessor, "schema": schema,
            "metadata": meta, "threshold": float(thr_cfg["decision_threshold"]),
            "uncertainty_models": unc_models, "ood_profile": ood_profile,
        }
        _MODEL_CACHE[dataset_id] = entry
        return entry


def _compute_uncertainty(art: dict[str, Any], X_t: np.ndarray, primary_prob: float) -> dict[str, Any]:
    unc_models = art.get("uncertainty_models")
    if not unc_models:
        return {"available": False, "uncertainty_std": None, "disagreement_range": None, "reliability_status": "standard"}
    preds = [float(np.clip(m.predict_proba(X_t)[0, 1], 0.0, 1.0)) for m in unc_models]
    std = float(np.std(preds))
    lo, hi = float(np.min(preds)), float(np.max(preds))
    rel = "high_agreement" if std < 0.05 else ("moderate_agreement" if std < 0.12 else "high_disagreement")
    return {
        "available": True,
        "method": "5-member bootstrap ensemble disagreement (not guaranteed confidence bounds)",
        "uncertainty_std": round(std, 4),
        "disagreement_range": [round(lo, 4), round(hi, 4)],
        "primary_probability": round(primary_prob, 4),
        "reliability_status": rel,
    }


def predict_single(dataset_id: str, features: dict[str, Any], customer_id: str | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    art = load_active_artifact(dataset_id)
    schema = art["schema"]
    raw_cols = schema["raw_input_columns"]

    row_dict = {col: features.get(col, np.nan) for col in raw_cols}
    if customer_id:
        row_dict["customer_id"] = customer_id

    df_in = normalize_dataframe(pd.DataFrame([row_dict]), dataset_id=dataset_id, require_target=False)
    for col in raw_cols:
        if col not in df_in.columns:
            df_in[col] = np.nan

    X_t = art["preprocessor"].transform(df_in[raw_cols])
    prob = float(np.clip(art["model"].predict_proba(X_t)[0, 1], 0.0, 1.0))
    thr = float(art["threshold"])
    pred_class = 1 if prob >= thr else 0
    uncertainty = _compute_uncertainty(art, X_t, prob)
    ood = assess_ood_instance(row_dict, art.get("ood_profile"))

    reliability_warnings = list(ood["warnings"])
    if uncertainty.get("reliability_status") == "high_disagreement":
        reliability_warnings.append("Bootstrap ensemble shows notable disagreement on this profile — review carefully.")
    if not art["metadata"].get("calibrated", False):
        reliability_warnings.append("Active model uses uncalibrated probabilities (selected because calibration did not improve OOF Brier+ECE).")

    overall_reliability = (
        "Caution" if (ood["is_ood"] or uncertainty.get("reliability_status") == "high_disagreement")
        else ("Moderate" if (ood["missing_features"] or uncertainty.get("reliability_status") == "moderate_agreement") else "High")
    )
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    return {
        "dataset_id": dataset_id,
        "customer_id": customer_id or str(features.get("customer_id") or "CUST-ADHOC"),
        "churn_probability": round(prob, 6),
        "retention_probability": round(1.0 - prob, 6),
        "predicted_class": pred_class,
        "predicted_label": "Churn" if pred_class == 1 else "Retain",
        "risk_band": classify_risk_band(prob),
        "decision_threshold": thr,
        "calibrated": bool(art["metadata"].get("calibrated", False)),
        "calibration_method": art["metadata"].get("calibration_method", "uncalibrated"),
        "uncertainty": uncertainty,
        "data_quality": ood,
        "reliability_status": overall_reliability,
        "reliability_warnings": reliability_warnings,
        "model_key": art["metadata"]["active_model_key"],
        "model_name": art["metadata"]["active_model_name"],
        "model_version": art["metadata"]["model_version"],
        "prediction_timestamp": datetime.now(timezone.utc).isoformat(),
        "latency_ms": latency_ms,
    }


def predict_batch_dataframe(
    dataset_id: str,
    df: pd.DataFrame,
    chunk_size: int = 500,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    t0 = time.perf_counter()
    art = load_active_artifact(dataset_id)
    schema = art["schema"]
    raw_cols = schema["raw_input_columns"]
    thr = float(art["threshold"])

    norm_df = normalize_dataframe(df.copy(), dataset_id=dataset_id, require_target=False)
    for col in raw_cols:
        if col not in norm_df.columns:
            norm_df[col] = np.nan

    probs_all: list[np.ndarray] = []
    chunks_processed = 0
    for start in range(0, len(norm_df), chunk_size):
        chunk = norm_df.iloc[start: start + chunk_size][raw_cols]
        X_t = art["preprocessor"].transform(chunk)
        probs = np.clip(art["model"].predict_proba(X_t)[:, 1], 0.0, 1.0)
        probs_all.append(probs)
        chunks_processed += 1

    all_probs = np.concatenate(probs_all) if probs_all else np.array([], dtype=float)
    pred_classes = (all_probs >= thr).astype(int)
    risk_bands = [classify_risk_band(p) for p in all_probs]

    out = norm_df.copy()
    out["churn_probability"] = np.round(all_probs, 6)
    out["retention_probability"] = np.round(1.0 - all_probs, 6)
    out["predicted_class"] = pred_classes
    out["predicted_label"] = ["Churn" if c == 1 else "Retain" for c in pred_classes]
    out["risk_band"] = risk_bands
    out["model_version"] = art["metadata"]["model_version"]

    total_ms = (time.perf_counter() - t0) * 1000.0
    spec = DATASET_SPECS[dataset_id]
    has_monthly = bool(spec["has_monthly_charges"]) and "monthly_charges" in out.columns
    monthly_exposure = None
    total_mrr = None
    if has_monthly:
        mc = pd.to_numeric(out["monthly_charges"], errors="coerce").fillna(0.0)
        out["monthly_billing_exposure"] = np.round(all_probs * mc.to_numpy(), 2)
        total_mrr = round(float(mc.sum()), 2)
        monthly_exposure = round(float(np.sum(all_probs * mc.to_numpy())), 2)

    summary = {
        "total_records": int(len(out)),
        "chunks_processed": chunks_processed,
        "chunk_size": chunk_size,
        "last_chunk_size": int(len(norm_df) - (chunks_processed - 1) * chunk_size) if chunks_processed else 0,
        "predicted_churners": int(np.sum(pred_classes == 1)),
        "predicted_retainers": int(np.sum(pred_classes == 0)),
        "avg_churn_probability": round(float(np.mean(all_probs)), 6) if len(all_probs) else 0.0,
        "risk_distribution": {
            "Low": int(sum(1 for b in risk_bands if b == "Low")),
            "Moderate": int(sum(1 for b in risk_bands if b == "Moderate")),
            "High": int(sum(1 for b in risk_bands if b == "High")),
            "Critical": int(sum(1 for b in risk_bands if b == "Critical")),
        },
        "total_monthly_charges": total_mrr,
        "estimated_monthly_revenue_exposure": monthly_exposure,
        "has_monthly_charges": has_monthly,
        "decision_threshold": thr,
        "calibrated": bool(art["metadata"].get("calibrated", False)),
        "calibration_method": art["metadata"].get("calibration_method", "uncalibrated"),
        "model_key": art["metadata"]["active_model_key"],
        "model_version": art["metadata"]["model_version"],
        "inference_total_ms": round(total_ms, 2),
        "has_ground_truth_labels": spec["target_col"] in df.columns or any(c.lower() in ("churn", "class") for c in df.columns),
        "accuracy_note": "Classification accuracy is intentionally NOT computed on unlabeled batch uploads.",
    }
    return out, summary
