"""Idempotent database initialization, safe SQLite column migration, seeding & customer sync."""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
from sqlalchemy import text
from sqlalchemy.orm import Session

from backend.app.config import get_settings
from backend.app.database.session import Base, SessionLocal, engine
from backend.app.models.entities import (
    AuditLog,
    Customer,
    DatasetRecord,
    DatasetVersion,
    ModelMetric,
    ModelVersion,
    Role,
    StrategyConfig,
    User,
)
from backend.app.security.auth import hash_password
from ml.config import (
    ARTIFACTS_DIR,
    DATASET_SPECS,
    METADATA_DATA_DIR,
    PROCESSED_DATA_DIR,
    classify_risk_band,
)
from ml.inference.predictor import is_model_trained, load_active_artifact
from ml.inference.recommendations import DEFAULT_STRATEGY_CONFIG

logger = logging.getLogger(__name__)


def _ensure_sqlite_upgrade_columns() -> None:
    """Safely add new upgrade columns to existing SQLite tables without destroying data."""
    if not str(engine.url).startswith("sqlite"):
        return
    migrations = {
        "retention_recommendations": [
            ("supporting_feature_value", "VARCHAR(255) DEFAULT ''"),
            ("supporting_shap_value", "FLOAT"),
            ("department", "VARCHAR(100) DEFAULT 'Retention Strategy'"),
            ("timeframe", "VARCHAR(100) DEFAULT 'Within 7 days'"),
            ("estimated_cost", "FLOAT DEFAULT 0.0"),
            ("owner", "VARCHAR(120) DEFAULT 'Unassigned'"),
            ("follow_up_schedule", "VARCHAR(120) DEFAULT ''"),
            ("updated_at", "DATETIME"),
        ],
        "retention_campaigns": [
            ("budget", "FLOAT DEFAULT 0.0"),
        ],
    }
    with engine.begin() as conn:
        for table, cols in migrations.items():
            existing = {row[1] for row in conn.execute(text(f"PRAGMA table_info({table})")).fetchall()}
            if not existing:
                continue
            for col_name, col_def in cols:
                if col_name not in existing:
                    conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {col_name} {col_def}"))


def init_db_and_seed() -> None:
    Base.metadata.create_all(bind=engine)
    _ensure_sqlite_upgrade_columns()
    db = SessionLocal()
    try:
        _seed_roles_and_users(db)
        _seed_strategy_config(db)
        _sync_datasets(db)
        _sync_models(db)
        _sync_customers_if_empty(db)
        db.commit()
    except Exception as exc:
        db.rollback()
        logger.exception("Database initialization warning: %s", exc)
    finally:
        db.close()


def _seed_strategy_config(db: Session) -> None:
    if not db.query(StrategyConfig).filter(StrategyConfig.config_key == "default").first():
        db.add(StrategyConfig(config_key="default", config_json=DEFAULT_STRATEGY_CONFIG, updated_by_email="system"))
        db.flush()


def _seed_roles_and_users(db: Session) -> None:
    settings = get_settings()
    for role_name, desc in (
        ("admin", "Full administrative access including training, model activation, and rollback."),
        ("analyst", "Standard analyst access for predictions, explainability, analytics, and campaigns."),
    ):
        if not db.query(Role).filter(Role.name == role_name).first():
            db.add(Role(name=role_name, description=desc))
    db.flush()

    admin_role = db.query(Role).filter(Role.name == "admin").first()
    analyst_role = db.query(Role).filter(Role.name == "analyst").first()

    if settings.SEED_ADMIN_EMAIL and settings.SEED_ADMIN_PASSWORD and admin_role:
        if not db.query(User).filter(User.email == settings.SEED_ADMIN_EMAIL).first():
            db.add(User(
                email=settings.SEED_ADMIN_EMAIL, full_name="ChurnInsight Administrator",
                password_hash=hash_password(settings.SEED_ADMIN_PASSWORD), role_id=admin_role.id, is_active=True,
            ))
    if settings.SEED_ANALYST_EMAIL and settings.SEED_ANALYST_PASSWORD and analyst_role:
        if not db.query(User).filter(User.email == settings.SEED_ANALYST_EMAIL).first():
            db.add(User(
                email=settings.SEED_ANALYST_EMAIL, full_name="Retention Analyst",
                password_hash=hash_password(settings.SEED_ANALYST_PASSWORD), role_id=analyst_role.id, is_active=True,
            ))
    db.flush()


def _sync_datasets(db: Session) -> None:
    for ds_id, spec in DATASET_SPECS.items():
        proc_path = PROCESSED_DATA_DIR / spec["processed_filename"]
        meta_path = METADATA_DATA_DIR / f"{ds_id}_prepared.json"
        rec = db.query(DatasetRecord).filter(DatasetRecord.dataset_key == ds_id).first()
        if not rec:
            rec = DatasetRecord(
                dataset_key=ds_id, display_name=spec["display_name"],
                source_name=spec["source_name"], source_url=spec["source_url"],
                file_path=str(proc_path), is_builtin=True, has_monthly_charges=bool(spec["has_monthly_charges"]),
            )
            db.add(rec)
            db.flush()
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            sha = meta.get("processed_sha256", "")
            if not db.query(DatasetVersion).filter(DatasetVersion.dataset_id == rec.id, DatasetVersion.sha256 == sha).first():
                db.add(DatasetVersion(
                    dataset_id=rec.id, version_tag="v1.0-prepared", sha256=sha,
                    row_count=int(meta.get("final_rows", 0)), column_count=len(meta.get("columns", [])),
                    churn_rate=float(meta.get("target_distribution", {}).get("churn_rate", 0.0)), summary_json=meta,
                ))
    db.flush()


def _sync_models(db: Session) -> None:
    for ds_id in ("telecom", "ibm_telco"):
        m_path = ARTIFACTS_DIR / ds_id / "metrics.json"
        meta_path = ARTIFACTS_DIR / ds_id / "model_metadata.json"
        if not (m_path.exists() and meta_path.exists()):
            continue
        metrics_data = json.loads(m_path.read_text(encoding="utf-8"))
        meta_data = json.loads(meta_path.read_text(encoding="utf-8"))
        version_tag = metrics_data.get("model_version", "unknown")
        active_key = meta_data.get("active_model_key")

        # Mark prior versions inactive so only current active version has is_active=True
        db.query(ModelVersion).filter(ModelVersion.dataset_key == ds_id).update({"is_active": False})

        for m_key, m_info in metrics_data.get("models", {}).items():
            mv = db.query(ModelVersion).filter(
                ModelVersion.dataset_key == ds_id, ModelVersion.model_key == m_key, ModelVersion.version_tag == version_tag
            ).first()
            tm = m_info["test_metrics"]
            if not mv:
                mv = ModelVersion(
                    dataset_key=ds_id, model_key=m_key, display_name=m_info["display_name"],
                    version_tag=version_tag, is_active=(m_key == active_key),
                    decision_threshold=float(tm["threshold"]), artifact_path=m_info.get("artifact_path", ""),
                    dataset_sha256=meta_data.get("dataset_sha256", ""),
                    metadata_json={
                        "calibrated": m_info.get("calibrated", False),
                        "calibration_method": m_info.get("calibration_method", "uncalibrated"),
                        "training_duration_s": m_info.get("training_duration_s", 0.0),
                        "latency_ms": m_info.get("prediction_latency_ms_per_record", 0.0),
                        "model_size_mb": m_info.get("model_size_mb", 0.0),
                        "cv_summary": m_info.get("cv_summary", {}),
                        "overfit_f1_gap": m_info.get("overfit_f1_gap", 0.0),
                    },
                )
                db.add(mv)
                db.flush()
                db.add(ModelMetric(
                    model_version_id=mv.id, split_name="test",
                    accuracy=float(tm["accuracy"]), precision=float(tm["precision"]),
                    recall=float(tm["recall"]), f1_score=float(tm["f1_score"]),
                    roc_auc=float(tm["roc_auc"]), pr_auc=float(tm["pr_auc"]),
                    brier_score=float(tm["brier_score"]), mcc=float(tm["mcc"]), metrics_json=tm,
                ))
            else:
                mv.is_active = (m_key == active_key)
    db.flush()


def assign_segment(ds_id: str, row: dict, prob: float) -> str:
    if ds_id == "ibm_telco":
        tenure = float(row.get("tenure", 0) or 0)
        monthly = float(row.get("monthly_charges", 0) or 0)
        contract = str(row.get("contract", ""))
        if contract == "Month-to-month" and monthly >= 70:
            return "High-Value Flexible"
        if tenure <= 12:
            return "New Onboarding"
        if tenure >= 48:
            return "Long-Term Loyal"
        if prob >= 0.60:
            return "At-Risk Mid-Tenure"
        return "Core Standard"
    cs = float(row.get("customer_service_calls", 0) or 0)
    intl = str(row.get("international_plan", "")).lower() == "yes"
    day_m = float(row.get("total_day_minutes", 0) or 0)
    if cs >= 4:
        return "Service-Friction Critical"
    if intl:
        return "International Plan Tier"
    if day_m >= 230:
        return "Heavy Daytime User"
    if prob < 0.30:
        return "Stable Core"
    return "Moderate-Usage Watch"


def _sync_customers_if_empty(db: Session, force_refresh: bool = False) -> None:
    for ds_id, spec in DATASET_SPECS.items():
        proc_path = PROCESSED_DATA_DIR / spec["processed_filename"]
        if not proc_path.exists():
            continue
        existing = db.query(Customer).filter(Customer.dataset_key == ds_id).count()
        if existing > 0 and not force_refresh:
            continue
        df = pd.read_csv(proc_path)
        if "area_code" in df.columns:
            df["area_code"] = df["area_code"].astype(str).str.replace(".0", "", regex=False)
        if "customer_id" in df.columns:
            df["customer_id"] = df["customer_id"].astype(str)

        probs = preds = None
        if is_model_trained(ds_id):
            try:
                art = load_active_artifact(ds_id)
                raw_cols = art["schema"]["raw_input_columns"]
                X_t = art["preprocessor"].transform(df[raw_cols])
                probs = np.clip(art["model"].predict_proba(X_t)[:, 1], 0.0, 1.0)
                preds = (probs >= float(art["threshold"])).astype(int)
            except Exception as exc:
                logger.warning("Could not batch score %s customers: %s", ds_id, exc)

        if force_refresh and existing > 0:
            db.query(Customer).filter(Customer.dataset_key == ds_id).delete()
            db.flush()

        records: list[Customer] = []
        has_mc = bool(spec["has_monthly_charges"])
        target_col = spec["target_col"]
        for i, row in df.iterrows():
            rd = {k: (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v)) for k, v in row.to_dict().items()}
            p_val = float(probs[i]) if probs is not None else None
            c_val = int(preds[i]) if preds is not None else None
            band = classify_risk_band(p_val) if p_val is not None else None
            mc = float(rd["monthly_charges"]) if (has_mc and rd.get("monthly_charges") is not None) else None
            seg = assign_segment(ds_id, rd, p_val or 0.0)
            records.append(Customer(
                dataset_key=ds_id,
                customer_code=str(rd.get("customer_id", f"{ds_id.upper()}-{i + 1:05d}")),
                features_json={k: v for k, v in rd.items() if k != target_col},
                actual_churn=int(rd[target_col]) if rd.get(target_col) is not None else None,
                latest_churn_probability=round(p_val, 6) if p_val is not None else None,
                latest_predicted_class=c_val, latest_risk_band=band,
                monthly_charges=mc, segment_label=seg,
            ))
        db.bulk_save_objects(records)
        db.flush()


def resync_after_training(dataset_id: str) -> None:
    db = SessionLocal()
    try:
        _sync_models(db)
        _sync_customers_if_empty(db, force_refresh=True)
        db.commit()
    except Exception:
        db.rollback()
    finally:
        db.close()


def write_audit_log(db: Session, action: str, resource: str, user: User | None = None, details: dict | None = None) -> None:
    db.add(AuditLog(
        user_id=user.id if user else None,
        user_email=user.email if user else "anonymous",
        action=action, resource=resource, details_json=details or {},
    ))
    db.commit()
