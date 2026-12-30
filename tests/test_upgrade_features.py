"""Comprehensive tests for all upgraded ChurnInsight AI features (calibration, ECE, JSD, OOD, 5001-row batch, PDF, ROI, CRUD, workflows)."""

from __future__ import annotations

import io
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from ml.evaluation.metrics import compute_classification_metrics, expected_calibration_error
from ml.monitoring.drift import assess_ood_instance, jensen_shannon_divergence, population_stability_index

FIX_DIR = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def _admin_headers(client: TestClient) -> dict[str, str]:
    r = client.post("/api/auth/login", json={"email": "admin@churninsight.ai", "password": "ChangeMe!Admin2026"})
    assert r.status_code == 200
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def test_calibration_ece_and_extended_metrics():
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_prob = np.array([0.05, 0.1, 0.2, 0.8, 0.9, 0.95])
    ece = expected_calibration_error(y_true, y_prob, n_bins=5)
    assert 0.0 <= ece < 0.2
    m = compute_classification_metrics(y_true, y_prob, threshold=0.5)
    for k in ("ece", "cohens_kappa", "fpr", "fnr", "sensitivity", "specificity", "balanced_accuracy", "mcc", "brier_score"):
        assert k in m
    assert m["fpr"] == 0.0 and m["fnr"] == 0.0 and m["cohens_kappa"] == 1.0


def test_drift_jsd_and_ood_detection():
    rng = np.random.default_rng(42)
    ref = rng.normal(50, 10, size=500)
    same = rng.normal(50, 10, size=500)
    shifted = rng.normal(90, 10, size=500)
    assert jensen_shannon_divergence(ref, same) < jensen_shannon_divergence(ref, shifted)
    assert population_stability_index(ref, shifted) > 0.25

    profile = {
        "numeric_stats": {"monthly_charges": {"mean": 65.0, "std": 25.0, "min": 18.0, "max": 120.0, "p01": 19.0, "p99": 115.0}},
        "categorical_allowed": {"contract": ["Month-to-month", "One year", "Two year"]},
    }
    res_ok = assess_ood_instance({"monthly_charges": 70.0, "contract": "One year"}, profile)
    assert not res_ok["is_ood"] and res_ok["data_quality_status"] == "good"

    res_ood = assess_ood_instance({"monthly_charges": 450.0, "contract": "Five year"}, profile)
    assert res_ood["is_ood"] and len(res_ood["flagged_features"]) == 2


def test_financial_roi_simulator_and_zero_cost_safety(client: TestClient):
    r1 = client.post("/api/revenue/simulate", json={
        "monthly_revenue": 100.0, "baseline_churn_probability": 0.70, "scenario_churn_probability": 0.40,
        "intervention_cost": 20.0, "targeted_customers": 10, "campaign_budget": 5000.0,
        "discount_amount": 5.0, "period_months": 1, "cost_type": "one_time", "assumed_effectiveness_pct": 100.0, "currency": "USD",
    })
    assert r1.status_code == 200
    b1 = r1.json()
    assert b1["potential_retained_monthly"] == 300.0
    assert b1["total_investment"] == 250.0  # 200 intervention + 50 discount (no double-counting!)
    assert b1["net_retention_benefit"] == 50.0
    assert b1["scenario_roi_pct"] == 20.0

    # Zero cost must NOT throw ZeroDivisionError
    r0 = client.post("/api/revenue/simulate", json={
        "monthly_revenue": 80.0, "baseline_churn_probability": 0.5, "scenario_churn_probability": 0.3,
        "intervention_cost": 0.0, "targeted_customers": 5, "discount_amount": 0.0, "currency": "EUR",
    })
    assert r0.status_code == 200
    assert r0.json()["scenario_roi_pct"] is None


def test_batch_fixtures_including_5001_rows_and_invalid(client: TestClient):
    # 1. Supplied ibm_telco_batch_20.csv
    f20 = FIX_DIR / "ibm_telco_batch_20.csv"
    assert f20.exists()
    r20 = client.post("/api/predict/batch", data={"dataset_id": "ibm_telco"}, files={"file": (f20.name, f20.read_bytes(), "text/csv")})
    assert r20.status_code == 200
    assert r20.json()["summary"]["total_records"] == 20

    # 2. ibm_telco_batch_20.xlsx
    fx = FIX_DIR / "ibm_telco_batch_20.xlsx"
    rx = client.post("/api/predict/batch", data={"dataset_id": "ibm_telco"}, files={"file": (fx.name, fx.read_bytes(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")})
    assert rx.status_code == 200
    assert rx.json()["summary"]["total_records"] == 20

    # 3. Supplied telecom_usage_batch_20.csv
    ft = FIX_DIR / "telecom_usage_batch_20.csv"
    rt = client.post("/api/predict/batch", data={"dataset_id": "telecom"}, files={"file": (ft.name, ft.read_bytes(), "text/csv")})
    assert rt.status_code == 200
    assert rt.json()["summary"]["total_records"] == 20

    # 4. Stress-test 5,001 rows verifying 11 chunks (10 x 500 + final chunk of 1 row!)
    f5001 = FIX_DIR / "ibm_telco_batch_5001.csv"
    t0 = time.perf_counter()
    r5k = client.post("/api/predict/batch", data={"dataset_id": "ibm_telco"}, files={"file": (f5001.name, f5001.read_bytes(), "text/csv")})
    elapsed = time.perf_counter() - t0
    assert r5k.status_code == 200
    b5k = r5k.json()
    assert b5k["summary"]["total_records"] == 5001
    assert b5k["summary"]["chunks_processed"] == 11
    assert b5k["summary"]["last_chunk_size"] == 1
    assert elapsed < 30.0

    # Check specialized exports
    for key in ("high_risk_csv", "critical_risk_csv", "recommendations_csv", "full_xlsx"):
        exp = client.get(b5k["exports"][key])
        assert exp.status_code == 200

    # 5. Invalid batch partial-failure handling
    fbad = FIX_DIR / "ibm_telco_batch_invalid.csv"
    rb = client.post("/api/predict/batch", data={"dataset_id": "ibm_telco"}, files={"file": (fbad.name, fbad.read_bytes(), "text/csv")})
    assert rb.status_code == 200
    assert rb.json()["invalid_rows_skipped"] == 3
    assert rb.json()["summary"]["total_records"] == 2
    fail_exp = client.get(rb.json()["exports"]["failed_csv"])
    assert fail_exp.status_code == 200


def test_pdf_reports_global_search_strategy_and_customer_crud(client: TestClient):
    headers = _admin_headers(client)

    # PDF reports
    for rtype in ("executive", "evaluation", "revenue"):
        rp = client.get(f"/api/reports/pdf?dataset_id=ibm_telco&report_type={rtype}")
        assert rp.status_code == 200
        assert rp.headers["content-type"] == "application/pdf"
        assert rp.content[:4] == b"%PDF"

    # Global search
    sr = client.get("/api/search?q=TEL")
    assert sr.status_code == 200
    assert len(sr.json()["customers"]) > 0

    # Strategy config update
    sc = client.put("/api/strategy/config", json={"currency": "USD", "max_discount_pct": 20.0, "default_contact_cost": 15.0, "max_intervention_cost": 80.0, "retention_budget": 20000.0, "campaign_duration_days": 30, "assumed_effectiveness_pct": 25.0, "offer_costs": {}}, headers=headers)
    assert sc.status_code == 200
    assert sc.json()["max_discount_pct"] == 20.0

    # Customer Create -> Update -> Delete
    code = f"QA-CRUD-{uuid.uuid4().hex[:6]}"
    cr = client.post("/api/customers", json={
        "dataset_id": "ibm_telco", "customer_code": code,
        "features": {"tenure": 3, "monthly_charges": 95.0, "total_charges": 285.0, "contract": "Month-to-month", "internet_service": "Fiber optic", "phone_service": "Yes", "multiple_lines": "No", "online_security": "No", "online_backup": "No", "device_protection": "No", "tech_support": "No", "streaming_tv": "Yes", "streaming_movies": "Yes", "paperless_billing": "Yes", "payment_method": "Electronic check"},
    }, headers=headers)
    assert cr.status_code == 201
    up = client.patch(f"/api/customers/{code}?dataset_id=ibm_telco", json={"features": {"contract": "Two year"}}, headers=headers)
    assert up.status_code == 200
    dl = client.delete(f"/api/customers/{code}?dataset_id=ibm_telco", headers=headers)
    assert dl.status_code == 200 and dl.json()["deleted"] is True


def test_dashboard_filters_and_revenue_horizon_disclaimer(client: TestClient):
    ov = client.get("/api/dashboard/overview?dataset_id=ibm_telco&risk_band=Critical")
    assert ov.status_code == 200
    assert ov.json()["kpis"]["total_customers"] == ov.json()["kpis"]["critical_risk_customers"]

    rev = client.get("/api/analytics/revenue?dataset_id=ibm_telco")
    assert rev.status_code == 200
    assert "Prediction horizon is not established" in rev.json()["horizon_disclaimer"]
