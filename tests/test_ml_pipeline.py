"""Unit tests for data validation, preprocessing, zero-leakage guarantees, inference, SHAP, and LIME."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml.config import DATASET_SPECS, PROCESSED_DATA_DIR, classify_risk_band
from ml.evaluation.metrics import compute_classification_metrics, optimize_threshold_on_validation
from ml.explainability.explainer import compare_shap_and_lime, explain_instance_lime, explain_instance_shap
from ml.inference.predictor import is_model_trained, predict_single
from ml.inference.recommendations import generate_retention_recommendations
from ml.preprocessing.pipeline import (
    build_preprocessor,
    get_feature_columns,
    load_processed_dataset,
)


def test_risk_bands_distinct_boundaries():
    assert classify_risk_band(0.0) == "Low"
    assert classify_risk_band(0.299) == "Low"
    assert classify_risk_band(0.30) == "Moderate"
    assert classify_risk_band(0.599) == "Moderate"
    assert classify_risk_band(0.60) == "High"
    assert classify_risk_band(0.799) == "High"
    assert classify_risk_band(0.80) == "Critical"
    assert classify_risk_band(0.99) == "Critical"


@pytest.mark.parametrize("dataset_id", ["telecom", "ibm_telco"])
def test_processed_dataset_exists_and_clean(dataset_id: str):
    path = PROCESSED_DATA_DIR / DATASET_SPECS[dataset_id]["processed_filename"]
    assert path.exists(), f"Missing processed file for {dataset_id}"
    df = load_processed_dataset(dataset_id)
    assert len(df) > 4000
    assert set(df["churn"].unique()).issubset({0, 1})
    assert "phone_number" not in df.columns


def test_sensitive_attributes_excluded_by_default():
    info = get_feature_columns("ibm_telco", include_sensitive=False)
    for sens in ("gender", "senior_citizen", "partner", "dependents"):
        assert sens not in info["raw_input_columns"]
        assert sens in info["sensitive_excluded"]


def test_preprocessing_no_leakage_fit_transform_separation():
    df = load_processed_dataset("ibm_telco").head(400)
    col_info = get_feature_columns("ibm_telco", include_sensitive=False, include_engineered=True)
    X = df[col_info["raw_input_columns"]]
    y = df["churn"].to_numpy()
    prep = build_preprocessor("ibm_telco", include_sensitive=False, include_engineered=True)

    X_train_t = prep.fit_transform(X.iloc[:300], y[:300])
    # Unseen category in test row should be gracefully ignored without crashing
    X_test_mod = X.iloc[300:].copy()
    X_test_mod.iloc[0, X_test_mod.columns.get_loc("contract")] = "Unseen-New-Contract"
    X_test_t = prep.transform(X_test_mod)

    assert X_train_t.shape[1] == X_test_t.shape[1]
    assert np.isfinite(X_train_t).all()
    assert np.isfinite(X_test_t).all()


def test_metrics_and_validation_threshold_optimizer():
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_prob = np.array([0.05, 0.15, 0.25, 0.35, 0.65, 0.75, 0.85, 0.95])
    thr_info = optimize_threshold_on_validation(y_true, y_prob, metric="f1")
    assert 0.35 <= thr_info["threshold"] <= 0.65
    m = compute_classification_metrics(y_true, y_prob, threshold=thr_info["threshold"])
    assert m["accuracy"] == 1.0
    assert m["f1_score"] == 1.0
    assert m["roc_auc"] == 1.0


@pytest.mark.parametrize("dataset_id", ["telecom", "ibm_telco"])
def test_inference_shap_lime_when_trained(dataset_id: str):
    if not is_model_trained(dataset_id):
        pytest.skip(f"Model not trained yet for {dataset_id}")
    df = load_processed_dataset(dataset_id)
    sample = df.drop(columns=["churn", "customer_id"], errors="ignore").iloc[0].to_dict()

    pred = predict_single(dataset_id, sample, customer_id="TEST-001")
    assert 0.0 <= pred["churn_probability"] <= 1.0
    assert abs((pred["churn_probability"] + pred["retention_probability"]) - 1.0) < 1e-4

    shap_out = explain_instance_shap(dataset_id, sample, top_k=6)
    assert len(shap_out["top_factors"]) == 6
    assert "human_explanation" in shap_out and len(shap_out["human_explanation"]) > 20

    lime_out = explain_instance_lime(dataset_id, sample, num_features=6, num_samples=300)
    assert len(lime_out["top_factors"]) > 0
    assert "fidelity_r2" in lime_out

    cmp = compare_shap_and_lime(shap_out, lime_out)
    assert 0.0 <= cmp["jaccard_overlap"] <= 1.0

    recs = generate_retention_recommendations(
        dataset_id, sample, pred["churn_probability"], pred["risk_band"], shap_out["top_factors"]
    )
    assert len(recs) >= 1
