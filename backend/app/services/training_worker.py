"""Background worker thread manager for Training Center jobs."""

from __future__ import annotations

import threading
import uuid
from datetime import datetime, timezone
from typing import Any

from backend.app.database.session import SessionLocal
from backend.app.models.entities import TrainingJob, TrainingLog
from backend.app.services.bootstrap_service import resync_after_training
from ml.inference.predictor import clear_model_cache
from ml.training.trainer import train_dataset_models

_ACTIVE_CANCELS: dict[str, threading.Event] = {}
_LOCK = threading.Lock()


def start_training_job(config: dict[str, Any], user_id: int | None) -> str:
    """Create a persistent TrainingJob row and launch background training thread."""
    job_uid = f"job-{uuid.uuid4().hex[:12]}"
    cancel_evt = threading.Event()

    db = SessionLocal()
    try:
        job = TrainingJob(
            job_uid=job_uid,
            dataset_key=config["dataset_id"],
            status="queued",
            progress=0.0,
            current_message="Queued for background worker...",
            config_json=config,
            started_by_user_id=user_id,
        )
        db.add(job)
        db.flush()
        db.add(TrainingLog(job_id=job.id, level="INFO", message=f"Job {job_uid} created with config: {config}"))
        db.commit()
        job_db_id = job.id
    finally:
        db.close()

    with _LOCK:
        _ACTIVE_CANCELS[job_uid] = cancel_evt

    thread = threading.Thread(
        target=_run_job,
        args=(job_db_id, job_uid, config, cancel_evt),
        daemon=True,
    )
    thread.start()
    return job_uid


def request_job_cancel(job_uid: str) -> bool:
    with _LOCK:
        evt = _ACTIVE_CANCELS.get(job_uid)
        if evt is not None:
            evt.set()
    db = SessionLocal()
    try:
        job = db.query(TrainingJob).filter(TrainingJob.job_uid == job_uid).first()
        if not job:
            return False
        if job.status in ("queued", "running"):
            job.cancel_requested = True
            job.current_message = "Cancellation requested..."
            db.add(TrainingLog(job_id=job.id, level="WARN", message="Cancellation requested by administrator."))
            db.commit()
            return True
        return False
    finally:
        db.close()


def _run_job(job_db_id: int, job_uid: str, config: dict[str, Any], cancel_evt: threading.Event) -> None:
    def _update(status: str | None = None, progress: float | None = None, message: str | None = None, log_msg: str | None = None, level: str = "INFO", summary: dict | None = None, err: str | None = None) -> None:
        db = SessionLocal()
        try:
            job = db.get(TrainingJob, job_db_id)
            if not job:
                return
            if status:
                job.status = status
                if status == "running" and not job.started_at:
                    job.started_at = datetime.now(timezone.utc)
                if status in ("completed", "failed", "cancelled"):
                    job.completed_at = datetime.now(timezone.utc)
            if progress is not None:
                job.progress = round(max(0.0, min(1.0, float(progress))), 4)
            if message is not None:
                job.current_message = message[:255]
            if summary is not None:
                job.result_summary_json = summary
            if err is not None:
                job.error_message = err
            if log_msg:
                db.add(TrainingLog(job_id=job.id, level=level, message=log_msg))
            db.commit()
        finally:
            db.close()

    try:
        _update(status="running", progress=0.02, message="Starting training pipeline...", log_msg="Background worker started.")
        metrics_payload = train_dataset_models(
            dataset_id=config["dataset_id"],
            model_keys=config.get("models"),
            mode=config.get("mode", "fast"),
            n_trials=config.get("n_trials"),
            cv_splits=config.get("cv_splits", 5),
            imbalance_strategy=config.get("imbalance_strategy", "class_weight"),
            include_sensitive=config.get("include_sensitive", False),
            include_engineered=config.get("include_engineered", True),
            random_state=config.get("random_state", 42),
            progress_cb=lambda p, msg: _update(progress=p, message=msg),
            log_cb=lambda msg: _update(log_msg=msg),
            cancel_check=lambda: cancel_evt.is_set(),
        )
        clear_model_cache(config["dataset_id"])
        resync_after_training(config["dataset_id"])

        sel = metrics_payload["selected_model_key"]
        tm = metrics_payload["models"][sel]["test_metrics"]
        summary = {
            "model_version": metrics_payload["model_version"],
            "selected_model_key": sel,
            "selected_model_name": metrics_payload["selected_model_name"],
            "accuracy": tm["accuracy"],
            "precision": tm["precision"],
            "recall": tm["recall"],
            "f1_score": tm["f1_score"],
            "roc_auc": tm["roc_auc"],
            "pr_auc": tm["pr_auc"],
            "brier_score": tm["brier_score"],
        }
        _update(
            status="completed",
            progress=1.0,
            message=f"Completed. Active model: {summary['selected_model_name']}",
            log_msg=f"Training completed cleanly. Active={sel} | F1={tm['f1_score']:.4f} | ROC-AUC={tm['roc_auc']:.4f}",
            summary=summary,
        )
    except Exception as exc:
        if cancel_evt.is_set():
            _update(status="cancelled", message="Training cancelled.", log_msg="Job cancelled by user.", level="WARN")
        else:
            _update(status="failed", message=f"Failed: {str(exc)[:180]}", log_msg=str(exc), level="ERROR", err=str(exc))
    finally:
        with _LOCK:
            _ACTIVE_CANCELS.pop(job_uid, None)
