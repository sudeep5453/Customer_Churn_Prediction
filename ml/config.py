"""Central configuration and dataset registries for ChurnInsight AI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
METADATA_DATA_DIR = DATA_DIR / "metadata"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
REPORTS_DIR = PROJECT_ROOT / "reports"
EDA_REPORTS_DIR = REPORTS_DIR / "eda"
EVAL_REPORTS_DIR = REPORTS_DIR / "evaluation"
XAI_REPORTS_DIR = REPORTS_DIR / "explainability"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

RANDOM_STATE = 42
TEST_SIZE = 0.30  # 70% train / 30% untouched test per Maan & Maan (2023)

RISK_BANDS = [
    {"name": "Low", "min": 0.0, "max": 0.30, "color": "#10B981"},
    {"name": "Moderate", "min": 0.30, "max": 0.60, "color": "#F59E0B"},
    {"name": "High", "min": 0.60, "max": 0.80, "color": "#F97316"},
    {"name": "Critical", "min": 0.80, "max": 1.01, "color": "#EF4444"},
]


def classify_risk_band(probability: float) -> str:
    """Map a churn probability [0, 1] into a configurable operational risk band."""
    p = max(0.0, min(1.0, float(probability)))
    if p < 0.30:
        return "Low"
    if p < 0.60:
        return "Moderate"
    if p < 0.80:
        return "High"
    return "Critical"


PAPER_BENCHMARKS: dict[str, Any] = {
    "citation": (
        "Maan, J., & Maan, H. (2023). Customer Churn Prediction Model using "
        "Explainable Machine learning. International Journal of Computer Science "
        "Trends and Technology (IJCST), 11(1), 33-38. arXiv:2303.00960v1."
    ),
    "split": "70% train / 30% test",
    "table_2_metrics": {
        "logistic_regression": {"accuracy": 0.878, "f1_score": 0.153},
        "decision_tree": {"accuracy": 0.922, "f1_score": 0.614},
        "random_forest": {"accuracy": 0.954, "f1_score": 0.796},
        "xgboost": {"accuracy": 0.962, "f1_score": 0.836},
    },
    "paper_xgboost_prose_notes": {
        "auc": 0.79,
        "recall": 0.83,
        "precision": 0.54,
        "note": (
            "The paper prose below Table 2 reports AUC=0.79, Recall=0.83, Precision=0.54 "
            "while Table 1 shows a separate classification report on support=1000 "
            "(accuracy=0.88, churn precision=0.55, recall=0.22, F1=0.32). These are "
            "original paper figures and are clearly separated from our reproduced results."
        ),
    },
    "baseline_xgboost_params": {
        "objective": "binary:logistic",
        "n_estimators": 50,
        "max_depth": 4,
        "learning_rate": 0.15,
        "gamma": 1,
        "colsample_bylevel": 0.7,
        "colsample_bytree": 0.8,
        "max_delta_step": 3,
        "min_child_weight": 1,
        "reg_lambda": 10,
        "scale_pos_weight": 1.5,
        "subsample": 0.9,
        "n_jobs": 4,
        "random_state": 42,
        "eval_metric": "logloss",
    },
}

DATASET_SPECS: dict[str, dict[str, Any]] = {
    "telecom": {
        "id": "telecom",
        "display_name": "Telecom Customer Churn (OpenML 40701)",
        "source_name": "OpenML Dataset 40701",
        "source_url": "https://www.openml.org/search?type=data&id=40701",
        "license_info": "Public benchmark dataset distributed via OpenML (CC-BY / public research use; verify dataset page terms).",
        "expected_rows": 5000,
        "raw_filename": "telecom_churn.csv",
        "processed_filename": "telecom_processed.csv",
        "target_col": "churn",
        "id_cols": ["customer_id", "phone_number", "phone"],
        "sensitive_cols": [],
        "has_monthly_charges": False,
        "monthly_charge_note": (
            "Dataset contains per-period call charges (day, evening, night, international), "
            "not a verified contractual monthly recurring fee. Revenue exposure is therefore "
            "reported as unavailable or labeled separately only when billing charges are summed "
            "as observed call charges — never fabricated as subscription MRR."
        ),
        "raw_column_aliases": {
            "state": "state",
            "account length": "account_length",
            "account_length": "account_length",
            "area code": "area_code",
            "area_code": "area_code",
            "phone number": "phone_number",
            "phone_number": "phone_number",
            "phone": "phone_number",
            "international plan": "international_plan",
            "international_plan": "international_plan",
            "int'l plan": "international_plan",
            "voice mail plan": "voice_mail_plan",
            "voice_mail_plan": "voice_mail_plan",
            "vmail plan": "voice_mail_plan",
            "number vmail messages": "number_vmail_messages",
            "number_vmail_messages": "number_vmail_messages",
            "vmail message": "number_vmail_messages",
            "total day minutes": "total_day_minutes",
            "total_day_minutes": "total_day_minutes",
            "day mins": "total_day_minutes",
            "total day calls": "total_day_calls",
            "total_day_calls": "total_day_calls",
            "day calls": "total_day_calls",
            "total day charge": "total_day_charge",
            "total_day_charge": "total_day_charge",
            "day charge": "total_day_charge",
            "total eve minutes": "total_eve_minutes",
            "total_eve_minutes": "total_eve_minutes",
            "eve mins": "total_eve_minutes",
            "total eve calls": "total_eve_calls",
            "total_eve_calls": "total_eve_calls",
            "eve calls": "total_eve_calls",
            "total eve charge": "total_eve_charge",
            "total_eve_charge": "total_eve_charge",
            "eve charge": "total_eve_charge",
            "total night minutes": "total_night_minutes",
            "total_night_minutes": "total_night_minutes",
            "night mins": "total_night_minutes",
            "total night calls": "total_night_calls",
            "total_night_calls": "total_night_calls",
            "night calls": "total_night_calls",
            "total night charge": "total_night_charge",
            "total_night_charge": "total_night_charge",
            "night charge": "total_night_charge",
            "total intl minutes": "total_intl_minutes",
            "total_intl_minutes": "total_intl_minutes",
            "intl mins": "total_intl_minutes",
            "total intl calls": "total_intl_calls",
            "total_intl_calls": "total_intl_calls",
            "intl calls": "total_intl_calls",
            "total intl charge": "total_intl_charge",
            "total_intl_charge": "total_intl_charge",
            "intl charge": "total_intl_charge",
            "number customer service calls": "customer_service_calls",
            "number_customer_service_calls": "customer_service_calls",
            "customer service calls": "customer_service_calls",
            "customer_service_calls": "customer_service_calls",
            "custserv calls": "customer_service_calls",
            "class": "churn",
            "churn": "churn",
            "churn?": "churn",
        },
        "required_columns": [
            "account_length",
            "international_plan",
            "voice_mail_plan",
            "number_vmail_messages",
            "total_day_minutes",
            "total_day_calls",
            "total_day_charge",
            "total_eve_minutes",
            "total_eve_calls",
            "total_eve_charge",
            "total_night_minutes",
            "total_night_calls",
            "total_night_charge",
            "total_intl_minutes",
            "total_intl_calls",
            "total_intl_charge",
            "customer_service_calls",
            "churn",
        ],
        "numeric_features": [
            "account_length",
            "number_vmail_messages",
            "total_day_minutes",
            "total_day_calls",
            "total_day_charge",
            "total_eve_minutes",
            "total_eve_calls",
            "total_eve_charge",
            "total_night_minutes",
            "total_night_calls",
            "total_night_charge",
            "total_intl_minutes",
            "total_intl_calls",
            "total_intl_charge",
            "customer_service_calls",
        ],
        "categorical_features": [
            "state",
            "area_code",
            "international_plan",
            "voice_mail_plan",
        ],
        "editable_features": [
            "international_plan",
            "voice_mail_plan",
            "number_vmail_messages",
            "total_day_minutes",
            "total_day_calls",
            "total_day_charge",
            "total_eve_minutes",
            "total_eve_calls",
            "total_eve_charge",
            "total_night_minutes",
            "total_night_calls",
            "total_night_charge",
            "total_intl_minutes",
            "total_intl_calls",
            "total_intl_charge",
            "customer_service_calls",
        ],
    },
    "ibm_telco": {
        "id": "ibm_telco",
        "display_name": "IBM Telco Customer Churn",
        "source_name": "IBM Telco Customer Churn (Public Sample / Kaggle blastchar)",
        "source_url": "https://www.kaggle.com/datasets/blastchar/telco-customer-churn",
        "download_urls": [
            "https://raw.githubusercontent.com/IBM-Labs/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv",
            "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv",
        ],
        "license_info": "IBM Sample Data Sets (public educational/research usage; verify Kaggle/GitHub source terms).",
        "expected_rows": 7043,
        "raw_filename": "ibm_telco_churn.csv",
        "processed_filename": "ibm_telco_processed.csv",
        "target_col": "churn",
        "id_cols": ["customer_id", "customerid"],
        "sensitive_cols": ["gender", "senior_citizen", "partner", "dependents"],
        "has_monthly_charges": True,
        "monthly_charge_note": (
            "Estimated monthly revenue exposure = sum(predicted_churn_probability * monthly_charges). "
            "Assumes current monthly charges represent recurring monthly billing and ignores "
            "contract termination fees, retention offer costs, or partial-month billing."
        ),
        "raw_column_aliases": {
            "customerid": "customer_id",
            "customer_id": "customer_id",
            "gender": "gender",
            "seniorcitizen": "senior_citizen",
            "senior_citizen": "senior_citizen",
            "partner": "partner",
            "dependents": "dependents",
            "tenure": "tenure",
            "phoneservice": "phone_service",
            "phone_service": "phone_service",
            "multiplelines": "multiple_lines",
            "multiple_lines": "multiple_lines",
            "internetservice": "internet_service",
            "internet_service": "internet_service",
            "onlinesecurity": "online_security",
            "online_security": "online_security",
            "onlinebackup": "online_backup",
            "online_backup": "online_backup",
            "deviceprotection": "device_protection",
            "device_protection": "device_protection",
            "techsupport": "tech_support",
            "tech_support": "tech_support",
            "streamingtv": "streaming_tv",
            "streaming_tv": "streaming_tv",
            "streamingmovies": "streaming_movies",
            "streaming_movies": "streaming_movies",
            "contract": "contract",
            "paperlessbilling": "paperless_billing",
            "paperless_billing": "paperless_billing",
            "paymentmethod": "payment_method",
            "payment_method": "payment_method",
            "monthlycharges": "monthly_charges",
            "monthly_charges": "monthly_charges",
            "totalcharges": "total_charges",
            "total_charges": "total_charges",
            "churn": "churn",
        },
        "required_columns": [
            "tenure",
            "phone_service",
            "multiple_lines",
            "internet_service",
            "online_security",
            "online_backup",
            "device_protection",
            "tech_support",
            "streaming_tv",
            "streaming_movies",
            "contract",
            "paperless_billing",
            "payment_method",
            "monthly_charges",
            "total_charges",
            "churn",
        ],
        "numeric_features": [
            "tenure",
            "monthly_charges",
            "total_charges",
        ],
        "categorical_features": [
            "gender",
            "senior_citizen",
            "partner",
            "dependents",
            "phone_service",
            "multiple_lines",
            "internet_service",
            "online_security",
            "online_backup",
            "device_protection",
            "tech_support",
            "streaming_tv",
            "streaming_movies",
            "contract",
            "paperless_billing",
            "payment_method",
        ],
        "editable_features": [
            "phone_service",
            "multiple_lines",
            "internet_service",
            "online_security",
            "online_backup",
            "device_protection",
            "tech_support",
            "streaming_tv",
            "streaming_movies",
            "contract",
            "paperless_billing",
            "payment_method",
            "monthly_charges",
        ],
    },
}


def ensure_directories() -> None:
    for path in (
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        METADATA_DATA_DIR,
        ARTIFACTS_DIR / "telecom",
        ARTIFACTS_DIR / "ibm_telco",
        EDA_REPORTS_DIR,
        EVAL_REPORTS_DIR,
        XAI_REPORTS_DIR,
        NOTEBOOKS_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)
