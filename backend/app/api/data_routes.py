"""Upgraded dashboard overview (12 KPIs + dynamic filters), datasets quality dashboard & media."""

from __future__ import annotations

import hashlib
import io
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from fastapi.responses import FileResponse, StreamingResponse
from sqlalchemy import desc, func
from sqlalchemy.orm import Session

from backend.app.config import get_settings
from backend.app.database.session import get_db
from backend.app.models.entities import (
    Customer,
    DatasetRecord,
    DatasetVersion,
    Prediction,
    RetentionCampaign,
    RetentionRecommendation,
    StrategyConfig,
    User,
)
from backend.app.security.auth import require_admin
from backend.app.services.bootstrap_service import write_audit_log
from ml.config import (
    ARTIFACTS_DIR,
    DATASET_SPECS,
    EDA_REPORTS_DIR,
    EVAL_REPORTS_DIR,
    METADATA_DATA_DIR,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    RISK_BANDS,
    XAI_REPORTS_DIR,
)
from ml.evaluation.metrics import compute_dataset_quality_metrics
from ml.inference.predictor import is_model_trained
from ml.inference.recommendations import DEFAULT_STRATEGY_CONFIG

router = APIRouter(tags=["Dashboard & Datasets"])


def _safe_filename(name: str) -> str:
    if not re.match(r"^[a-zA-Z0-9._-]+\.(png|jpg|jpeg|svg|json|csv)$", name):
        raise HTTPException(status_code=400, detail="Invalid filename.")
    return name


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


@router.get("/dashboard/overview")
def dashboard_overview(
    dataset_id: str = Query(default="telecom", pattern="^(telecom|ibm_telco)$"),
    segment: str | None = Query(default=None),
    risk_band: str | None = Query(default=None),
    contract: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    spec = DATASET_SPECS[dataset_id]
    strat_row = db.query(StrategyConfig).filter(StrategyConfig.config_key == "default").first()
    currency = (strat_row.config_json or {}).get("currency", "USD") if strat_row else "USD"

    all_customers = db.query(Customer).filter(Customer.dataset_key == dataset_id).all()
    available_segments = sorted({str(c.segment_label or "Unassigned") for c in all_customers})
    available_contracts = sorted({str(c.features_json.get("contract")) for c in all_customers if c.features_json.get("contract")}) if spec["has_monthly_charges"] else []

    filtered = all_customers
    if segment:
        filtered = [c for c in filtered if (c.segment_label or "Unassigned") == segment]
    if risk_band:
        filtered = [c for c in filtered if (c.latest_risk_band or "") == risk_band]
    if contract:
        filtered = [c for c in filtered if str(c.features_json.get("contract", "")) == contract]

    total_customers = len(filtered)
    scored = [c for c in filtered if c.latest_churn_probability is not None]
    predicted_churners = sum(1 for c in scored if c.latest_predicted_class == 1)
    predicted_retainers = len(scored) - predicted_churners
    observed_churners = sum(1 for c in filtered if c.actual_churn == 1)
    avg_prob = float(np.mean([c.latest_churn_probability for c in scored])) if scored else 0.0

    risk_counts = {b: 0 for b in ("Low", "Moderate", "High", "Critical")}
    for c in scored:
        if c.latest_risk_band in risk_counts:
            risk_counts[c.latest_risk_band] += 1

    # Histogram (10 bins)
    hist_bins = []
    if scored:
        probs = [float(c.latest_churn_probability) for c in scored]
        counts, edges = np.histogram(probs, bins=10, range=(0.0, 1.0))
        hist_bins = [{"range": f"{int(edges[i]*100)}–{int(edges[i+1]*100)}%", "count": int(counts[i])} for i in range(len(counts))]

    # Revenue exposure (probability-weighted ONLY when monthly_charges exists)
    revenue_exposure = None
    total_mrr = None
    if spec["has_monthly_charges"] and scored:
        total_mrr = round(sum(float(c.monthly_charges or 0.0) for c in scored), 2)
        revenue_exposure = round(sum(float(c.latest_churn_probability) * float(c.monthly_charges or 0.0) for c in scored), 2)

    # Segmentation with revenue exposure
    seg_map: dict[str, dict[str, float]] = {}
    for c in scored:
        s = str(c.segment_label or "Unassigned")
        entry = seg_map.setdefault(s, {"count": 0, "prob_sum": 0.0, "obs_sum": 0.0, "exposure": 0.0})
        entry["count"] += 1
        entry["prob_sum"] += float(c.latest_churn_probability or 0.0)
        entry["obs_sum"] += float(c.actual_churn or 0)
        if spec["has_monthly_charges"]:
            entry["exposure"] += float(c.latest_churn_probability or 0.0) * float(c.monthly_charges or 0.0)
    segments = sorted(
        [
            {
                "segment": s,
                "count": int(v["count"]),
                "avg_churn_probability": round(v["prob_sum"] / max(v["count"], 1), 4),
                "observed_churn_rate": round(v["obs_sum"] / max(v["count"], 1), 4),
                "revenue_exposure": round(v["exposure"], 2) if spec["has_monthly_charges"] else None,
            }
            for s, v in seg_map.items()
        ],
        key=lambda x: x["avg_churn_probability"], reverse=True,
    )

    # Contract / Plan / Tenure breakdowns
    contract_risk = []
    tenure_risk = []
    plan_risk = []
    if dataset_id == "ibm_telco":
        c_grp: dict[str, list[float]] = {}
        t_grp: dict[str, list[float]] = {}
        p_grp: dict[str, list[float]] = {}
        for c in scored:
            f = c.features_json
            c_grp.setdefault(str(f.get("contract", "Unknown")), []).append(float(c.latest_churn_probability))
            p_grp.setdefault(str(f.get("internet_service", "Unknown")), []).append(float(c.latest_churn_probability))
            tn = float(f.get("tenure", 0) or 0)
            tb = "0-12m" if tn <= 12 else ("13-24m" if tn <= 24 else ("25-48m" if tn <= 48 else "49-72m"))
            t_grp.setdefault(tb, []).append(float(c.latest_churn_probability))
        contract_risk = [{"group": k, "count": len(v), "avg_prob": round(float(np.mean(v)), 4)} for k, v in c_grp.items()]
        plan_risk = [{"group": k, "count": len(v), "avg_prob": round(float(np.mean(v)), 4)} for k, v in p_grp.items()]
        tenure_risk = [{"group": k, "count": len(t_grp[k]), "avg_prob": round(float(np.mean(t_grp[k])), 4)} for k in ("0-12m", "13-24m", "25-48m", "49-72m") if k in t_grp]
    else:
        cs_grp: dict[str, list[float]] = {}
        ip_grp: dict[str, list[float]] = {}
        al_grp: dict[str, list[float]] = {}
        for c in scored:
            f = c.features_json
            ip_grp.setdefault(f"Intl: {f.get('international_plan', 'No')}", []).append(float(c.latest_churn_probability))
            cs_n = int(float(f.get("customer_service_calls", 0) or 0))
            cs_b = "0-1" if cs_n <= 1 else ("2-3" if cs_n <= 3 else "4+")
            cs_grp.setdefault(f"{cs_b} calls", []).append(float(c.latest_churn_probability))
            al = float(f.get("account_length", 0) or 0)
            ab = "0-60d" if al <= 60 else ("61-120d" if al <= 120 else ("121-180d" if al <= 180 else "180d+"))
            al_grp.setdefault(ab, []).append(float(c.latest_churn_probability))
        contract_risk = [{"group": k, "count": len(v), "avg_prob": round(float(np.mean(v)), 4)} for k, v in ip_grp.items()]
        plan_risk = [{"group": k, "count": len(cs_grp[k]), "avg_prob": round(float(np.mean(cs_grp[k])), 4)} for k in ("0-1 calls", "2-3 calls", "4+ calls") if k in cs_grp]
        tenure_risk = [{"group": k, "count": len(al_grp[k]), "avg_prob": round(float(np.mean(al_grp[k])), 4)} for k in ("0-60d", "61-120d", "121-180d", "180d+") if k in al_grp]

    priority_customers = [
        {
            "id": c.id, "customer_code": c.customer_code,
            "churn_probability": round(float(c.latest_churn_probability or 0.0), 4),
            "risk_band": c.latest_risk_band, "segment_label": c.segment_label,
            "monthly_charges": c.monthly_charges, "actual_churn": c.actual_churn,
        }
        for c in sorted(scored, key=lambda x: float(x.latest_churn_probability or 0), reverse=True)[:8]
    ]

    trained = is_model_trained(dataset_id)
    meta = _load_json(ARTIFACTS_DIR / dataset_id / "model_metadata.json") if trained else None
    metrics = _load_json(ARTIFACTS_DIR / dataset_id / "metrics.json") if trained else None
    global_xai = _load_json(ARTIFACTS_DIR / dataset_id / "global_explainability.json")

    top_factors = []
    if global_xai and global_xai.get("aggregated_global_importance"):
        top_factors = global_xai["aggregated_global_importance"][:8]
    elif global_xai and global_xai.get("global_importance"):
        top_factors = global_xai["global_importance"][:8]

    recent_preds = db.query(Prediction).filter(Prediction.dataset_key == dataset_id).order_by(desc(Prediction.created_at)).limit(6).all()
    campaigns_count = db.query(func.count(RetentionCampaign.id)).filter(RetentionCampaign.dataset_key == dataset_id, RetentionCampaign.status == "active").scalar() or 0
    total_campaigns = db.query(func.count(RetentionCampaign.id)).filter(RetentionCampaign.dataset_key == dataset_id).scalar() or 0
    recs_tracked = db.query(func.count(RetentionRecommendation.id)).filter(RetentionRecommendation.dataset_key == dataset_id).scalar() or 0

    return {
        "dataset_id": dataset_id,
        "display_name": spec["display_name"],
        "currency": currency,
        "model_trained": trained,
        "model_status": "trained" if trained else "Model not trained",
        "filters_available": {
            "segments": available_segments,
            "contracts": available_contracts,
            "risk_bands": ["Low", "Moderate", "High", "Critical"],
            "has_timestamps": False,
        },
        "kpis": {
            "total_customers": total_customers,
            "scored_customers": len(scored),
            "predicted_churners": predicted_churners,
            "predicted_retainers": predicted_retainers,
            "predicted_churn_rate": round(predicted_churners / max(len(scored), 1), 4) if scored else 0.0,
            "high_risk_customers": risk_counts["High"] + risk_counts["Critical"],
            "high_risk_customers_only": risk_counts["High"],
            "critical_risk_customers": risk_counts["Critical"],
            "avg_churn_probability": round(avg_prob, 4),
            "observed_churners": observed_churners,
            "observed_churn_rate": round(observed_churners / max(total_customers, 1), 4) if total_customers else 0.0,
            "has_monthly_charges": bool(spec["has_monthly_charges"]),
            "total_monthly_revenue": total_mrr,
            "estimated_monthly_revenue_exposure": revenue_exposure,
            "revenue_exposure_note": "Probability-weighted monthly billing exposure. Prediction horizon is not established." if spec["has_monthly_charges"] else spec["monthly_charge_note"],
        },
        "active_model": {
            "model_key": meta["active_model_key"],
            "model_name": meta["active_model_name"],
            "model_version": meta["model_version"],
            "decision_threshold": meta["decision_threshold"],
            "calibrated": meta.get("calibrated", False),
            "calibration_method": meta.get("calibration_method", "uncalibrated"),
            "trained_at_utc": meta.get("trained_at_utc"),
            "test_metrics": meta.get("test_metrics_summary", {}),
        } if meta else None,
        "risk_bands_config": RISK_BANDS,
        "risk_distribution": [{"band": b, "count": risk_counts[b]} for b in ("Low", "Moderate", "High", "Critical")],
        "probability_histogram": hist_bins,
        "segments": segments,
        "contract_risk": contract_risk,
        "plan_risk": plan_risk,
        "tenure_risk": tenure_risk,
        "top_factors": top_factors,
        "priority_customers": priority_customers,
        "recent_activity": [
            {
                "id": p.id, "customer_code": p.customer_code, "prediction_type": p.prediction_type,
                "churn_probability": round(float(p.churn_probability), 4),
                "risk_band": p.risk_band, "model_key": p.model_key, "created_at": p.created_at.isoformat(),
            }
            for p in recent_preds
        ],
        "retention_summary": {
            "active_campaigns": int(campaigns_count),
            "total_campaigns": int(total_campaigns),
            "tracked_recommendations": int(recs_tracked),
        },
        "model_overview": [
            {
                "model_key": k, "name": info["display_name"],
                "accuracy": info["test_metrics"]["accuracy"], "precision": info["test_metrics"]["precision"],
                "recall": info["test_metrics"]["recall"], "f1_score": info["test_metrics"]["f1_score"],
                "roc_auc": info["test_metrics"]["roc_auc"], "pr_auc": info["test_metrics"]["pr_auc"],
                "brier_score": info["test_metrics"]["brier_score"], "ece": info["test_metrics"].get("ece", 0.0),
                "is_selected": k == metrics.get("selected_model_key"),
            }
            for k, info in (metrics.get("models", {}).items() if metrics else [])
        ],
    }


@router.get("/datasets")
def list_datasets(db: Session = Depends(get_db)) -> dict[str, Any]:
    rows = db.query(DatasetRecord).order_by(DatasetRecord.id.asc()).all()
    items = []
    for rec in rows:
        latest_ver = db.query(DatasetVersion).filter(DatasetVersion.dataset_id == rec.id).order_by(desc(DatasetVersion.created_at)).first()
        items.append({
            "id": rec.dataset_key, "db_id": rec.id, "display_name": rec.display_name,
            "source_name": rec.source_name, "source_url": rec.source_url,
            "is_builtin": rec.is_builtin, "has_monthly_charges": rec.has_monthly_charges,
            "model_trained": is_model_trained(rec.dataset_key) if rec.dataset_key in DATASET_SPECS else False,
            "latest_version": {
                "version_tag": latest_ver.version_tag, "sha256": latest_ver.sha256,
                "row_count": latest_ver.row_count, "column_count": latest_ver.column_count,
                "churn_rate": latest_ver.churn_rate, "created_at": latest_ver.created_at.isoformat(),
            } if latest_ver else None,
        })
    return {"datasets": items}


@router.get("/datasets/{dataset_id}/statistics")
def dataset_statistics(dataset_id: str) -> dict[str, Any]:
    if dataset_id not in DATASET_SPECS:
        raise HTTPException(status_code=404, detail=f"Unknown dataset: {dataset_id}")
    spec = DATASET_SPECS[dataset_id]
    eda = _load_json(EDA_REPORTS_DIR / dataset_id / "eda_stats.json")
    val = _load_json(METADATA_DATA_DIR / f"{dataset_id}_validation.json")
    meta = _load_json(METADATA_DATA_DIR / f"{dataset_id}_metadata.json")
    prep = _load_json(METADATA_DATA_DIR / f"{dataset_id}_prepared.json")
    quality = None
    proc_path = PROCESSED_DATA_DIR / spec["processed_filename"]
    if proc_path.exists():
        df = pd.read_csv(proc_path)
        quality = compute_dataset_quality_metrics(df, spec["numeric_features"], spec["target_col"], spec["id_cols"])
    return {
        "dataset_id": dataset_id, "metadata": meta, "validation": val,
        "prepared": prep, "eda": eda, "quality": quality,
        "preprocessing_operations": [
            "Column name canonical normalization & target encoding (0/1)",
            "Exact feature-level duplicate detection & removal prior to splitting",
            "Identifier removal (phone_number / customer_id) before feature transforms",
            "Sensitive attribute exclusion by default (retained strictly for fairness slices)",
            "Row-wise domain feature engineering inside sklearn Pipeline",
            "In-fold median imputation (numeric) & most-frequent imputation (categorical)",
            "In-fold StandardScaler & OneHotEncoder(handle_unknown='ignore')",
        ],
    }


@router.get("/datasets/{dataset_id}/schema")
def dataset_schema(dataset_id: str) -> dict[str, Any]:
    if dataset_id not in DATASET_SPECS:
        raise HTTPException(status_code=404, detail=f"Unknown dataset: {dataset_id}")
    schema_path = ARTIFACTS_DIR / dataset_id / "feature_schema.json"
    schema = _load_json(schema_path)
    if schema:
        return schema
    spec = DATASET_SPECS[dataset_id]
    return {"dataset_id": dataset_id, "display_name": spec["display_name"], "fields": [], "model_trained": False}


@router.get("/datasets/{dataset_id}/template")
def download_csv_template(dataset_id: str) -> StreamingResponse:
    if dataset_id not in DATASET_SPECS:
        raise HTTPException(status_code=404, detail=f"Unknown dataset: {dataset_id}")
    spec = DATASET_SPECS[dataset_id]
    proc = PROCESSED_DATA_DIR / spec["processed_filename"]
    sample = pd.read_csv(proc, nrows=5).drop(columns=[spec["target_col"]], errors="ignore") if proc.exists() else pd.DataFrame()
    buf = io.StringIO()
    sample.to_csv(buf, index=False)
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]), media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{dataset_id}_batch_template.csv"'},
    )


@router.post("/datasets/upload", status_code=status.HTTP_201_CREATED)
async def upload_dataset(
    file: UploadFile = File(...),
    dataset_name: str = Form(...),
    target_column: str = Form(default="churn"),
    db: Session = Depends(get_db),
    user: User = Depends(require_admin),
) -> dict[str, Any]:
    settings = get_settings()
    if not file.filename or not file.filename.lower().endswith((".csv", ".xlsx")):
        raise HTTPException(status_code=400, detail="Only .csv and .xlsx files are accepted.")
    content = await file.read()
    if len(content) > settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"File exceeds {settings.MAX_UPLOAD_SIZE_MB} MB limit.")
    try:
        df = pd.read_csv(io.BytesIO(content)) if file.filename.lower().endswith(".csv") else pd.read_excel(io.BytesIO(content))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse uploaded file: {exc}")
    if len(df) == 0:
        raise HTTPException(status_code=400, detail="Uploaded dataset contains no rows.")

    slug = re.sub(r"[^a-z0-9_]+", "_", dataset_name.strip().lower()).strip("_")[:60] or "custom_dataset"
    upload_dir = PROJECT_ROOT / "datasets" / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    sha = hashlib.sha256(content).hexdigest()
    out_path = upload_dir / f"{slug}_{sha[:8]}.csv"
    df.to_csv(out_path, index=False)

    rec = db.query(DatasetRecord).filter(DatasetRecord.dataset_key == slug).first()
    if not rec:
        rec = DatasetRecord(
            dataset_key=slug, display_name=dataset_name.strip(),
            source_name="Administrator Upload", source_url="", file_path=str(out_path),
            is_builtin=False, has_monthly_charges=any(c.lower().replace("_", "") == "monthlycharges" for c in df.columns),
        )
        db.add(rec)
        db.flush()
    ver = DatasetVersion(
        dataset_id=rec.id, version_tag=f"upload-{sha[:8]}", sha256=sha,
        row_count=int(len(df)), column_count=int(len(df.columns)), churn_rate=None,
        summary_json={"columns": list(df.columns), "filename": file.filename, "target_column": target_column},
    )
    db.add(ver)
    db.commit()
    write_audit_log(db, "DATASET_UPLOAD", f"dataset:{slug}", user=user, details={"rows": len(df), "filename": file.filename})
    return {"dataset_id": slug, "display_name": rec.display_name, "version_tag": ver.version_tag, "sha256": sha, "row_count": int(len(df)), "column_count": int(len(df.columns)), "columns": list(df.columns)}


@router.get("/reports/media/{category}/{dataset_id}/{filename}")
def get_report_image(category: str, dataset_id: str, filename: str) -> FileResponse:
    if dataset_id not in DATASET_SPECS:
        raise HTTPException(status_code=404, detail="Unknown dataset.")
    safe = _safe_filename(filename)
    roots = {"eda": EDA_REPORTS_DIR, "evaluation": EVAL_REPORTS_DIR, "explainability": XAI_REPORTS_DIR}
    if category not in roots:
        raise HTTPException(status_code=400, detail="Invalid report category.")
    target = (roots[category] / dataset_id / safe).resolve()
    if not str(target).startswith(str(roots[category].resolve())) or not target.exists():
        raise HTTPException(status_code=404, detail="Report image not found.")
    return FileResponse(target)
