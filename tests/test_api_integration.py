"""FastAPI integration tests covering health, auth, RBAC, predictions, XAI, batch, campaigns, and exports."""

from __future__ import annotations

import io
import uuid

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from ml.inference.predictor import is_model_trained
from ml.preprocessing.pipeline import load_processed_dataset


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health_endpoint(client: TestClient):
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "healthy"
    assert "models_ready" in body


def test_auth_register_login_and_rbac(client: TestClient):
    email = f"test_{uuid.uuid4().hex[:8]}@example.com"
    reg = client.post(
        "/api/auth/register",
        json={"email": email, "full_name": "QA Tester", "password": "StrongPassword!123"},
    )
    assert reg.status_code == 201
    token = reg.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    me = client.get("/api/auth/me", headers=headers)
    assert me.status_code == 200
    assert me.json()["role"] == "analyst"

    # Analyst cannot start admin-only training job
    denied = client.post("/api/training/start", json={"dataset_id": "telecom"}, headers=headers)
    assert denied.status_code == 403

    # Invalid login returns 401
    bad_login = client.post("/api/auth/login", json={"email": email, "password": "wrong-password"})
    assert bad_login.status_code == 401

    # Admin login succeeds with seeded dev credentials
    admin_login = client.post(
        "/api/auth/login",
        json={"email": "admin@churninsight.ai", "password": "ChangeMe!Admin2026"},
    )
    assert admin_login.status_code == 200
    assert admin_login.json()["user"]["role"] == "admin"


def test_datasets_and_dashboard_overview(client: TestClient):
    ds = client.get("/api/datasets")
    assert ds.status_code == 200
    ids = {d["id"] for d in ds.json()["datasets"]}
    assert "telecom" in ids and "ibm_telco" in ids

    ov = client.get("/api/dashboard/overview?dataset_id=telecom")
    assert ov.status_code == 200
    assert ov.json()["kpis"]["total_customers"] >= 5000

    # Revenue exposure must NOT be fabricated for telecom
    rev_tel = client.get("/api/analytics/revenue?dataset_id=telecom")
    assert rev_tel.status_code == 200
    assert rev_tel.json()["has_monthly_charges"] is False
    assert rev_tel.json()["estimated_monthly_revenue_exposure"] is None


def test_prediction_explain_simulate_batch_and_export(client: TestClient):
    if not is_model_trained("ibm_telco"):
        pytest.skip("ibm_telco model not trained yet")

    df = load_processed_dataset("ibm_telco").head(5)
    sample = df.drop(columns=["churn", "customer_id"], errors="ignore").iloc[0].to_dict()

    pred = client.post(
        "/api/predict",
        json={
            "dataset_id": "ibm_telco",
            "customer_id": "QA-IBM-001",
            "features": sample,
            "save_prediction": True,
            "include_shap": True,
            "include_lime": False,
        },
    )
    assert pred.status_code == 200
    body = pred.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["shap"] is not None
    assert len(body["recommendations"]) >= 1

    # Compare SHAP vs LIME
    cmp = client.post(
        "/api/explain/compare",
        json={"dataset_id": "ibm_telco", "features": sample, "top_k": 6, "num_samples": 300},
    )
    assert cmp.status_code == 200
    assert "comparison" in cmp.json()

    # What-if simulation
    mod = dict(sample)
    mod["contract"] = "Two year"
    mod["monthly_charges"] = max(20.0, float(sample.get("monthly_charges", 70)) - 20.0)
    sim = client.post(
        "/api/simulate",
        json={
            "dataset_id": "ibm_telco",
            "original_features": sample,
            "modified_features": mod,
            "include_explanations": False,
        },
    )
    assert sim.status_code == 200
    assert "probability_delta" in sim.json()

    # Batch upload CSV
    buf = io.BytesIO()
    df.drop(columns=["churn"]).to_csv(buf, index=False)
    buf.seek(0)
    batch = client.post(
        "/api/predict/batch",
        data={"dataset_id": "ibm_telco"},
        files={"file": ("qa_batch.csv", buf.getvalue(), "text/csv")},
    )
    assert batch.status_code == 200
    b_body = batch.json()
    assert b_body["summary"]["total_records"] == 5

    # Export Excel
    exp = client.get("/api/reports/export?dataset_id=ibm_telco&report_type=customers&fmt=xlsx")
    assert exp.status_code == 200
    assert len(exp.content) > 1000

    # Revenue analytics present for IBM Telco
    rev_ibm = client.get("/api/analytics/revenue?dataset_id=ibm_telco")
    assert rev_ibm.status_code == 200
    assert rev_ibm.json()["has_monthly_charges"] is True
    assert rev_ibm.json()["estimated_monthly_revenue_exposure"] > 0


def test_campaign_crud_requires_auth(client: TestClient):
    unauth = client.post("/api/campaigns", json={"name": "Unauthorized Camp", "dataset_id": "telecom"})
    assert unauth.status_code == 401

    login = client.post("/api/auth/login", json={"email": "analyst@churninsight.ai", "password": "ChangeMe!Analyst2026"})
    headers = {"Authorization": f"Bearer {login.json()['access_token']}"}
    created = client.post(
        "/api/campaigns",
        json={"name": "QA Retention Drive", "dataset_id": "telecom", "target_risk_band": "Critical", "channel": "Phone Call"},
        headers=headers,
    )
    assert created.status_code == 201
    camp_id = created.json()["id"]

    updated = client.patch(f"/api/campaigns/{camp_id}", json={"status": "active"}, headers=headers)
    assert updated.status_code == 200
    assert updated.json()["status"] == "active"
