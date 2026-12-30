"""Models listing, metrics, comparison, calibration, activation, rollback, and training endpoints."""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse
from sqlalchemy import desc
from sqlalchemy.orm import Session

from backend.app.database.session import get_db
from backend.app.models.entities import ModelVersion, TrainingJob, TrainingLog, User
from backend.app.schemas.api_schemas import TrainingStartRequest
from backend.app.security.auth import require_admin
from backend.app.services.bootstrap_service import resync_after_training, write_audit_log
from backend.app.services.training_worker import request_job_cancel, start_training_job
from ml.config import ARTIFACTS_DIR, DATASET_SPECS, PAPER_BENCHMARKS
from ml.inference.predictor import clear_model_cache
from ml.training.trainer import activate_candidate_model, rollback_previous_model

router = APIRouter(tags=["Models & Training"])


@router.get("/models")
def list_models(dataset_id: str | None = Query(default=None), db: Session = Depends(get_db)) -> dict[str, Any]:
    q = db.query(ModelVersion)
    if dataset_id:
        q = q.filter(ModelVersion.dataset_key == dataset_id)
    rows = q.order_by(desc(ModelVersion.is_active), desc(ModelVersion.created_at)).all()
    items = []
    for mv in rows:
        test_m = next((m for m in mv.metrics if m.split_name == "test"), None)
        items.append({
            "id": mv.id, "dataset_id": mv.dataset_key, "model_key": mv.model_key,
            "display_name": mv.display_name, "version_tag": mv.version_tag,
            "is_active": mv.is_active, "decision_threshold": mv.decision_threshold,
            "dataset_sha256": mv.dataset_sha256, "metadata": mv.metadata_json,
            "created_at": mv.created_at.isoformat(),
            "test_metrics": {
                "accuracy": test_m.accuracy, "precision": test_m.precision,
                "recall": test_m.recall, "f1_score": test_m.f1_score,
                "roc_auc": test_m.roc_auc, "pr_auc": test_m.pr_auc,
                "brier_score": test_m.brier_score, "mcc": test_m.mcc,
            } if test_m else None,
        })
    return {"models": items}


@router.get("/models/metrics")
def get_model_metrics(dataset_id: str = Query(default="telecom", pattern="^(telecom|ibm_telco)$")) -> dict[str, Any]:
    m_path = ARTIFACTS_DIR / dataset_id / "metrics.json"
    if not m_path.exists():
        return {"dataset_id": dataset_id, "model_trained": False, "status": "Model not trained"}
    data = json.loads(m_path.read_text(encoding="utf-8"))
    data["model_trained"] = True
    hist_dir = ARTIFACTS_DIR / dataset_id / "model_history"
    data["rollback_available"] = hist_dir.exists() and any(p.is_dir() for p in hist_dir.iterdir())
    return data


@router.get("/models/comparison")
def get_model_comparison(dataset_id: str | None = Query(default=None)) -> dict[str, Any]:
    datasets = [dataset_id] if dataset_id in DATASET_SPECS else ["telecom", "ibm_telco"]
    out: dict[str, Any] = {"paper_benchmarks": PAPER_BENCHMARKS, "datasets": {}}
    for ds in datasets:
        m_path = ARTIFACTS_DIR / ds / "metrics.json"
        if not m_path.exists():
            out["datasets"][ds] = {"model_trained": False, "models": []}
            continue
        m = json.loads(m_path.read_text(encoding="utf-8"))
        sel = m["selected_model_key"]
        rows = []
        for k, info in m["models"].items():
            tm = info["test_metrics"]
            vm = info["validation_metrics"]
            rows.append({
                "model_key": k, "display_name": info["display_name"],
                "is_selected": k == sel, "is_mandatory": info.get("is_mandatory", True),
                "calibrated": info.get("calibrated", False),
                "calibration_method": info.get("calibration_method", "uncalibrated"),
                "threshold": tm["threshold"], "accuracy": tm["accuracy"], "precision": tm["precision"],
                "recall": tm["recall"], "specificity": tm["specificity"], "f1_score": tm["f1_score"],
                "macro_f1": tm["macro_f1"], "weighted_f1": tm["weighted_f1"],
                "roc_auc": tm["roc_auc"], "pr_auc": tm["pr_auc"],
                "balanced_accuracy": tm["balanced_accuracy"], "mcc": tm["mcc"],
                "cohens_kappa": tm.get("cohens_kappa", 0.0), "fpr": tm.get("fpr", 0.0), "fnr": tm.get("fnr", 0.0),
                "brier_score": tm["brier_score"], "log_loss": tm["log_loss"], "ece": tm.get("ece", 0.0),
                "val_f1": vm["f1_score"], "val_pr_auc": vm["pr_auc"],
                "cv_summary": info["cv_summary"], "overfit_f1_gap": info.get("overfit_f1_gap", 0.0),
                "training_duration_s": info["training_duration_s"],
                "latency_ms_per_record": info["prediction_latency_ms_per_record"],
                "model_size_mb": info["model_size_mb"], "bootstrap_95ci": info.get("bootstrap_95ci"),
            })
        out["datasets"][ds] = {
            "model_trained": True, "selected_model_key": sel, "selected_model_name": m["selected_model_name"],
            "selection_rationale": m["selection_rationale"], "majority_class_baseline": m["majority_class_baseline"],
            "previous_comparison": m.get("previous_comparison"), "models": rows,
        }
    return out


@router.post("/models/{model_id}/activate")
def activate_model(model_id: int, db: Session = Depends(get_db), admin: User = Depends(require_admin)) -> dict[str, Any]:
    mv = db.get(ModelVersion, model_id)
    if not mv:
        raise HTTPException(status_code=404, detail="Model version record not found.")
    try:
        new_meta = activate_candidate_model(mv.dataset_key, mv.model_key)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    db.query(ModelVersion).filter(ModelVersion.dataset_key == mv.dataset_key).update({"is_active": False})
    mv.is_active = True
    db.commit()
    clear_model_cache(mv.dataset_key)
    resync_after_training(mv.dataset_key)
    write_audit_log(db, "MODEL_ACTIVATE", f"{mv.dataset_key}:{mv.model_key}", user=admin, details={"model_version_id": mv.id})
    return {"status": "activated", "metadata": new_meta}


@router.post("/models/{dataset_id}/rollback")
def rollback_model(dataset_id: str, db: Session = Depends(get_db), admin: User = Depends(require_admin)) -> dict[str, Any]:
    if dataset_id not in DATASET_SPECS:
        raise HTTPException(status_code=404, detail="Unknown dataset.")
    try:
        meta = rollback_previous_model(dataset_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    clear_model_cache(dataset_id)
    resync_after_training(dataset_id)
    write_audit_log(db, "MODEL_ROLLBACK", f"{dataset_id}:{meta.get('active_model_key')}", user=admin)
    return {"status": "rolled_back", "metadata": meta}


@router.get("/models/{dataset_id}/download")
def download_active_model(dataset_id: str, _admin: User = Depends(require_admin)) -> FileResponse:
    if dataset_id not in DATASET_SPECS:
        raise HTTPException(status_code=404, detail="Unknown dataset.")
    path = ARTIFACTS_DIR / dataset_id / "model.joblib"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Model artifact not found.")
    return FileResponse(path, filename=f"{dataset_id}_model.joblib", media_type="application/octet-stream")


@router.post("/training/start", status_code=202)
def start_training(payload: TrainingStartRequest, admin: User = Depends(require_admin), db: Session = Depends(get_db)) -> dict[str, Any]:
    cfg = payload.model_dump()
    job_uid = start_training_job(cfg, user_id=admin.id)
    write_audit_log(db, "TRAINING_START", f"job:{job_uid}", user=admin, details=cfg)
    return {"job_id": job_uid, "status": "queued", "dataset_id": payload.dataset_id}


@router.get("/training/jobs")
def list_training_jobs(db: Session = Depends(get_db)) -> dict[str, Any]:
    jobs = db.query(TrainingJob).order_by(desc(TrainingJob.created_at)).limit(30).all()
    return {
        "jobs": [
            {
                "job_id": j.job_uid, "dataset_id": j.dataset_key, "status": j.status,
                "progress": j.progress, "current_message": j.current_message,
                "config": j.config_json, "result_summary": j.result_summary_json,
                "error_message": j.error_message, "created_at": j.created_at.isoformat(),
                "started_at": j.started_at.isoformat() if j.started_at else None,
                "completed_at": j.completed_at.isoformat() if j.completed_at else None,
            }
            for j in jobs
        ]
    }


@router.get("/training/{job_id}/status")
def training_status(job_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    job = db.query(TrainingJob).filter(TrainingJob.job_uid == job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Training job not found.")
    return {
        "job_id": job.job_uid, "dataset_id": job.dataset_key, "status": job.status,
        "progress": job.progress, "current_message": job.current_message,
        "config": job.config_json, "result_summary": job.result_summary_json,
        "error_message": job.error_message, "cancel_requested": job.cancel_requested,
        "created_at": job.created_at.isoformat(),
        "started_at": job.started_at.isoformat() if job.started_at else None,
        "completed_at": job.completed_at.isoformat() if job.completed_at else None,
    }


@router.get("/training/{job_id}/logs")
def training_logs(job_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    job = db.query(TrainingJob).filter(TrainingJob.job_uid == job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Training job not found.")
    logs = db.query(TrainingLog).filter(TrainingLog.job_id == job.id).order_by(TrainingLog.id.asc()).all()
    return {"job_id": job.job_uid, "status": job.status, "logs": [{"id": lg.id, "level": lg.level, "message": lg.message, "created_at": lg.created_at.isoformat()} for lg in logs]}


@router.post("/training/{job_id}/cancel")
def cancel_training(job_id: str, admin: User = Depends(require_admin), db: Session = Depends(get_db)) -> dict[str, Any]:
    ok = request_job_cancel(job_id)
    if not ok:
        raise HTTPException(status_code=400, detail="Job not found or already finished.")
    write_audit_log(db, "TRAINING_CANCEL", f"job:{job_id}", user=admin)
    return {"job_id": job_id, "cancel_requested": True}
