"""Predictions, chunked batch inference (with failed-row tracking & rich exports), SHAP/LIME, and What-If."""

from __future__ import annotations

import io
import json
import uuid
from typing import Any

import pandas as pd
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from sqlalchemy import desc
from sqlalchemy.orm import Session

from backend.app.config import get_settings
from backend.app.database.session import get_db
from backend.app.models.entities import BatchJob, Customer, Explanation, Prediction, StrategyConfig, User
from backend.app.schemas.api_schemas import ExplainRequest, PredictRequest, SimulateRequest
from backend.app.security.auth import get_optional_user
from ml.config import ARTIFACTS_DIR, DATASET_SPECS
from ml.explainability.explainer import (
    compare_shap_and_lime,
    compute_global_explainability,
    explain_instance_lime,
    explain_instance_shap,
)
from ml.inference.predictor import is_model_trained, predict_batch_dataframe, predict_single
from ml.inference.recommendations import DEFAULT_STRATEGY_CONFIG, generate_retention_recommendations

router = APIRouter(tags=["Predictions & Explainable AI"])


def _ensure_trained(dataset_id: str) -> None:
    if not is_model_trained(dataset_id):
        raise HTTPException(status_code=503, detail=f"Model not trained for dataset '{dataset_id}'.")


def _get_strategy_cfg(db: Session) -> dict[str, Any]:
    row = db.query(StrategyConfig).filter(StrategyConfig.config_key == "default").first()
    return {**DEFAULT_STRATEGY_CONFIG, **(row.config_json or {})} if row else dict(DEFAULT_STRATEGY_CONFIG)


def _resolve_features_for_explain(req: ExplainRequest, db: Session) -> tuple[dict[str, Any], int | None]:
    if req.features:
        return dict(req.features), req.prediction_id
    if req.prediction_id is not None:
        pred = db.get(Prediction, req.prediction_id)
        if not pred:
            raise HTTPException(status_code=404, detail="Prediction record not found.")
        return dict(pred.input_features_json), pred.id
    if req.customer_id:
        cust = db.query(Customer).filter(Customer.dataset_key == req.dataset_id, Customer.customer_code == req.customer_id).first()
        if not cust:
            raise HTTPException(status_code=404, detail="Customer not found.")
        return dict(cust.features_json), None
    raise HTTPException(status_code=400, detail="Provide features, prediction_id, or customer_id.")


@router.post("/predict")
def predict_customer(
    payload: PredictRequest,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_optional_user),
) -> dict[str, Any]:
    _ensure_trained(payload.dataset_id)
    try:
        res = predict_single(payload.dataset_id, payload.features, customer_id=payload.customer_id)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Prediction input error: {exc}")

    shap_res = explain_instance_shap(payload.dataset_id, payload.features, top_k=10) if payload.include_shap else None
    lime_res = explain_instance_lime(payload.dataset_id, payload.features, num_features=10, num_samples=600) if payload.include_lime else None

    top_factors = shap_res["top_factors"] if shap_res else (lime_res["top_factors"] if lime_res else None)
    cfg = _get_strategy_cfg(db)
    recommendations = generate_retention_recommendations(
        payload.dataset_id, payload.features, res["churn_probability"], res["risk_band"], top_factors, strategy_config=cfg
    )

    monthly_exp = None
    if DATASET_SPECS[payload.dataset_id]["has_monthly_charges"] and payload.features.get("monthly_charges") is not None:
        try:
            monthly_exp = round(res["churn_probability"] * float(payload.features["monthly_charges"]), 2)
        except (TypeError, ValueError):
            monthly_exp = None

    pred_id = None
    if payload.save_prediction:
        cust = db.query(Customer).filter(Customer.dataset_key == payload.dataset_id, Customer.customer_code == res["customer_id"]).first()
        pred_row = Prediction(
            dataset_key=payload.dataset_id, customer_id=cust.id if cust else None,
            customer_code=res["customer_id"], user_id=user.id if user else None,
            prediction_type="single", input_features_json=payload.features,
            churn_probability=res["churn_probability"], retention_probability=res["retention_probability"],
            predicted_class=res["predicted_class"], risk_band=res["risk_band"],
            decision_threshold=res["decision_threshold"], model_key=res["model_key"],
            model_version=res["model_version"], latency_ms=res["latency_ms"],
        )
        db.add(pred_row)
        db.flush()
        if shap_res:
            db.add(Explanation(prediction_id=pred_row.id, method="shap", output_space=shap_res["output_space"], payload_json=shap_res, human_summary=shap_res["human_explanation"]))
        if lime_res:
            db.add(Explanation(prediction_id=pred_row.id, method="lime", output_space=lime_res["output_space"], fidelity_r2=lime_res["fidelity_r2"], payload_json=lime_res, human_summary=lime_res["human_explanation"]))
        db.commit()
        pred_id = pred_row.id

    return {
        **res,
        "prediction_id": pred_id,
        "estimated_monthly_billing_exposure": monthly_exp,
        "currency": cfg.get("currency", "USD"),
        "shap": shap_res,
        "lime": lime_res,
        "recommendations": recommendations,
    }


@router.post("/predict/batch")
async def predict_batch(
    file: UploadFile = File(...),
    dataset_id: str = Form(default="telecom"),
    column_mapping_json: str = Form(default="{}"),
    db: Session = Depends(get_db),
    user: User | None = Depends(get_optional_user),
) -> dict[str, Any]:
    if dataset_id not in DATASET_SPECS:
        raise HTTPException(status_code=400, detail="Invalid dataset_id.")
    _ensure_trained(dataset_id)
    settings = get_settings()
    if not file.filename or not file.filename.lower().endswith((".csv", ".xlsx")):
        raise HTTPException(status_code=400, detail="Upload a .csv or .xlsx file.")
    content = await file.read()
    if len(content) > settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"File exceeds {settings.MAX_UPLOAD_SIZE_MB} MB limit.")
    try:
        df = pd.read_csv(io.BytesIO(content)) if file.filename.lower().endswith(".csv") else pd.read_excel(io.BytesIO(content))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse file: {exc}")
    if len(df) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file contains zero rows.")

    try:
        mapping = json.loads(column_mapping_json) if column_mapping_json else {}
        if isinstance(mapping, dict) and mapping:
            df = df.rename(columns=mapping)
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Invalid column_mapping_json.")

    total_uploaded = int(len(df))
    spec = DATASET_SPECS[dataset_id]
    aliases = spec["raw_column_aliases"]
    norm_df = df.rename(columns={c: aliases.get(str(c).strip().lower(), aliases.get(str(c).strip().lower().replace("-", "_").replace(".", ""), str(c).strip().lower().replace(" ", "_"))) for c in df.columns})

    # Partial-failure row validation (blank rows + non-numeric values in numeric columns + negative tenure/charges)
    failed_indices: list[int] = []
    failure_reasons: dict[int, str] = {}
    for idx, row in norm_df.iterrows():
        if row.isna().all():
            failed_indices.append(int(idx))
            failure_reasons[int(idx)] = "Empty/blank row"
            continue
        reasons = []
        for ncol in spec["numeric_features"]:
            if ncol not in norm_df.columns:
                continue
            v = row[ncol]
            if pd.isna(v) or str(v).strip() == "":
                continue
            try:
                fv = float(v)
                if fv < 0:
                    reasons.append(f"Negative {ncol}={fv}")
            except (TypeError, ValueError):
                reasons.append(f"Non-numeric {ncol}='{v}'")
        if reasons:
            failed_indices.append(int(idx))
            failure_reasons[int(idx)] = "; ".join(reasons)

    failed_df = norm_df.loc[failed_indices].copy() if failed_indices else pd.DataFrame()
    if not failed_df.empty:
        failed_df["failure_reason"] = [failure_reasons[i] for i in failed_indices]

    valid_mask = ~norm_df.index.isin(failed_indices)
    clean_df = norm_df.loc[valid_mask].reset_index(drop=True)
    if len(clean_df) == 0:
        raise HTTPException(status_code=422, detail=f"All {total_uploaded} rows failed validation. Example: {next(iter(failure_reasons.values()), 'Invalid schema')}")

    scored_df, summary = predict_batch_dataframe(dataset_id=dataset_id, df=clean_df, chunk_size=settings.BATCH_CHUNK_SIZE)
    batch_job_id = f"batch-{uuid.uuid4().hex[:10]}"

    # Export directory containing full scored CSV, failed rows CSV, and recommendations CSV
    export_dir = ARTIFACTS_DIR / dataset_id / "batch_exports"
    export_dir.mkdir(parents=True, exist_ok=True)
    scored_df.to_csv(export_dir / f"{batch_job_id}.csv", index=False)
    if not failed_df.empty:
        failed_df.to_csv(export_dir / f"{batch_job_id}_failed.csv", index=False)

    # Generate concise recommendation rows for High/Critical accounts (cap 500 for speed)
    cfg = _get_strategy_cfg(db)
    rec_rows = []
    high_sub = scored_df[scored_df["risk_band"].isin(["High", "Critical"])].sort_values("churn_probability", ascending=False).head(500)
    raw_cols = [c for c in spec["numeric_features"] + spec["categorical_features"] if c in scored_df.columns]
    for _, r in high_sub.iterrows():
        feat = {c: (None if pd.isna(r[c]) else (r[c].item() if hasattr(r[c], "item") else r[c])) for c in raw_cols}
        top_rec = generate_retention_recommendations(dataset_id, feat, float(r["churn_probability"]), str(r["risk_band"]), None, strategy_config=cfg)[0]
        rec_rows.append({
            "customer_id": r.get("customer_id"), "churn_probability": r["churn_probability"],
            "risk_band": r["risk_band"], "top_recommendation": top_rec["title"],
            "category": top_rec["category"], "priority": top_rec["priority"],
            "department": top_rec["department"], "timeframe": top_rec["timeframe"],
            "estimated_cost": top_rec["estimated_cost"],
        })
    pd.DataFrame(rec_rows).to_csv(export_dir / f"{batch_job_id}_recs.csv", index=False)

    # Persist BatchJob + top 200 history rows
    db.add(BatchJob(
        batch_job_id=batch_job_id, dataset_key=dataset_id, filename=file.filename,
        total_records=total_uploaded, processed_records=int(len(scored_df)),
        failed_records=len(failed_indices), chunks_processed=int(summary["chunks_processed"]),
        processing_ms=float(summary["inference_total_ms"]), status="completed" if not failed_indices else "partial_success",
        summary_json=summary,
    ))
    to_save = scored_df.sort_values("churn_probability", ascending=False).head(200)
    pred_objs = [
        Prediction(
            dataset_key=dataset_id, customer_code=str(row.get("customer_id", "BATCH-ROW")),
            user_id=user.id if user else None, prediction_type="batch",
            input_features_json={c: (None if pd.isna(row[c]) else (row[c].item() if hasattr(row[c], "item") else row[c])) for c in raw_cols},
            churn_probability=float(row["churn_probability"]), retention_probability=float(row["retention_probability"]),
            predicted_class=int(row["predicted_class"]), risk_band=str(row["risk_band"]),
            decision_threshold=float(summary["decision_threshold"]),
            model_key=str(summary["model_key"]), model_version=str(summary["model_version"]),
            batch_job_id=batch_job_id,
        )
        for _, row in to_save.iterrows()
    ]
    db.bulk_save_objects(pred_objs)
    db.commit()

    preview_df = scored_df.sort_values("churn_probability", ascending=False).head(500)
    return {
        "batch_job_id": batch_job_id, "filename": file.filename,
        "total_uploaded_rows": total_uploaded, "invalid_rows_skipped": len(failed_indices),
        "failed_preview": json.loads(failed_df.head(50).to_json(orient="records")) if not failed_df.empty else [],
        "saved_to_history": len(pred_objs), "summary": summary,
        "results": json.loads(preview_df.to_json(orient="records")),
        "total_preview_returned": len(preview_df),
        "exports": {
            "all_csv": f"/api/reports/export?dataset_id={dataset_id}&report_type=batch&batch_job_id={batch_job_id}&fmt=csv",
            "high_risk_csv": f"/api/reports/export?dataset_id={dataset_id}&report_type=batch_high&batch_job_id={batch_job_id}&fmt=csv",
            "critical_risk_csv": f"/api/reports/export?dataset_id={dataset_id}&report_type=batch_critical&batch_job_id={batch_job_id}&fmt=csv",
            "failed_csv": f"/api/reports/export?dataset_id={dataset_id}&report_type=batch_failed&batch_job_id={batch_job_id}&fmt=csv",
            "recommendations_csv": f"/api/reports/export?dataset_id={dataset_id}&report_type=batch_recs&batch_job_id={batch_job_id}&fmt=csv",
            "revenue_csv": f"/api/reports/export?dataset_id={dataset_id}&report_type=batch&batch_job_id={batch_job_id}&fmt=csv",
            "full_xlsx": f"/api/reports/export?dataset_id={dataset_id}&report_type=batch&batch_job_id={batch_job_id}&fmt=xlsx",
        },
        "download_csv_url": f"/api/reports/export?dataset_id={dataset_id}&report_type=batch&batch_job_id={batch_job_id}&fmt=csv",
        "download_xlsx_url": f"/api/reports/export?dataset_id={dataset_id}&report_type=batch&batch_job_id={batch_job_id}&fmt=xlsx",
    }


@router.get("/predict/batch/history")
def batch_job_history(db: Session = Depends(get_db)) -> dict[str, Any]:
    rows = db.query(BatchJob).order_by(desc(BatchJob.created_at)).limit(30).all()
    return {
        "jobs": [
            {
                "batch_job_id": j.batch_job_id, "dataset_id": j.dataset_key, "filename": j.filename,
                "total_records": j.total_records, "processed_records": j.processed_records,
                "failed_records": j.failed_records, "chunks_processed": j.chunks_processed,
                "processing_ms": j.processing_ms, "status": j.status, "created_at": j.created_at.isoformat(),
            }
            for j in rows
        ]
    }


@router.get("/predictions/history")
def prediction_history(
    dataset_id: str | None = Query(default=None),
    risk_band: str | None = Query(default=None),
    prediction_type: str | None = Query(default=None),
    search: str | None = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=200),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    q = db.query(Prediction)
    if dataset_id:
        q = q.filter(Prediction.dataset_key == dataset_id)
    if risk_band:
        q = q.filter(Prediction.risk_band == risk_band)
    if prediction_type:
        q = q.filter(Prediction.prediction_type == prediction_type)
    if search:
        q = q.filter(Prediction.customer_code.ilike(f"%{search.strip()}%"))
    total = q.count()
    items = q.order_by(desc(Prediction.created_at)).offset((page - 1) * page_size).limit(page_size).all()
    return {
        "total": total, "page": page, "page_size": page_size,
        "items": [
            {
                "id": p.id, "dataset_id": p.dataset_key, "customer_code": p.customer_code,
                "prediction_type": p.prediction_type, "churn_probability": round(float(p.churn_probability), 4),
                "retention_probability": round(float(p.retention_probability), 4),
                "predicted_class": p.predicted_class, "risk_band": p.risk_band,
                "decision_threshold": p.decision_threshold, "model_key": p.model_key,
                "model_version": p.model_version, "latency_ms": p.latency_ms,
                "batch_job_id": p.batch_job_id, "created_at": p.created_at.isoformat(),
            }
            for p in items
        ],
    }


@router.get("/predictions/{prediction_id}")
def get_prediction_detail(prediction_id: int, db: Session = Depends(get_db)) -> dict[str, Any]:
    p = db.get(Prediction, prediction_id)
    if not p:
        raise HTTPException(status_code=404, detail="Prediction not found.")
    return {
        "id": p.id, "dataset_id": p.dataset_key, "customer_code": p.customer_code,
        "prediction_type": p.prediction_type, "input_features": p.input_features_json,
        "churn_probability": round(float(p.churn_probability), 6),
        "retention_probability": round(float(p.retention_probability), 6),
        "predicted_class": p.predicted_class, "risk_band": p.risk_band,
        "decision_threshold": p.decision_threshold, "model_key": p.model_key,
        "model_version": p.model_version, "latency_ms": p.latency_ms,
        "created_at": p.created_at.isoformat(),
        "explanations": {e.method: e.payload_json for e in p.explanations},
    }


@router.post("/explain/shap")
def explain_shap_endpoint(payload: ExplainRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    _ensure_trained(payload.dataset_id)
    features, pred_id = _resolve_features_for_explain(payload, db)
    res = explain_instance_shap(payload.dataset_id, features, top_k=payload.top_k)
    if pred_id is not None and not db.query(Explanation).filter(Explanation.prediction_id == pred_id, Explanation.method == "shap").first():
        db.add(Explanation(prediction_id=pred_id, method="shap", output_space=res["output_space"], payload_json=res, human_summary=res["human_explanation"]))
        db.commit()
    return res


@router.post("/explain/lime")
def explain_lime_endpoint(payload: ExplainRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    _ensure_trained(payload.dataset_id)
    features, pred_id = _resolve_features_for_explain(payload, db)
    res = explain_instance_lime(payload.dataset_id, features, num_features=payload.top_k, num_samples=payload.num_samples)
    if pred_id is not None and not db.query(Explanation).filter(Explanation.prediction_id == pred_id, Explanation.method == "lime").first():
        db.add(Explanation(prediction_id=pred_id, method="lime", output_space=res["output_space"], fidelity_r2=res["fidelity_r2"], payload_json=res, human_summary=res["human_explanation"]))
        db.commit()
    return res


@router.post("/explain/compare")
def explain_compare_endpoint(payload: ExplainRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    _ensure_trained(payload.dataset_id)
    features, _ = _resolve_features_for_explain(payload, db)
    shap_res = explain_instance_shap(payload.dataset_id, features, top_k=payload.top_k)
    lime_res = explain_instance_lime(payload.dataset_id, features, num_features=payload.top_k, num_samples=payload.num_samples)
    return {"dataset_id": payload.dataset_id, "shap": shap_res, "lime": lime_res, "comparison": compare_shap_and_lime(shap_res, lime_res)}


@router.get("/explain/global")
def explain_global_endpoint(dataset_id: str = Query(default="telecom", pattern="^(telecom|ibm_telco)$"), recompute: bool = Query(default=False)) -> dict[str, Any]:
    _ensure_trained(dataset_id)
    cache_path = ARTIFACTS_DIR / dataset_id / "global_explainability.json"
    if cache_path.exists() and not recompute:
        return json.loads(cache_path.read_text(encoding="utf-8"))
    return compute_global_explainability(dataset_id, sample_size=200, save_json=True)


@router.post("/simulate")
def simulate_what_if(payload: SimulateRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    _ensure_trained(payload.dataset_id)
    spec = DATASET_SPECS[payload.dataset_id]
    editable = set(spec["editable_features"])
    orig_pred = predict_single(payload.dataset_id, payload.original_features, customer_id="SIM-ORIG")
    merged = dict(payload.original_features)
    modified_diffs = []
    for k, new_val in payload.modified_features.items():
        if k not in editable:
            continue
        old_val = payload.original_features.get(k)
        if str(old_val) != str(new_val):
            merged[k] = new_val
            modified_diffs.append({"feature": k, "label": k.replace("_", " ").title(), "original": old_val, "simulated": new_val})
    sim_pred = predict_single(payload.dataset_id, merged, customer_id="SIM-SCENARIO")
    prob_delta = round(sim_pred["churn_probability"] - orig_pred["churn_probability"], 6)
    orig_shap = explain_instance_shap(payload.dataset_id, payload.original_features, top_k=8) if payload.include_explanations else None
    sim_shap = explain_instance_shap(payload.dataset_id, merged, top_k=8) if payload.include_explanations else None
    recs = generate_retention_recommendations(payload.dataset_id, merged, sim_pred["churn_probability"], sim_pred["risk_band"], sim_shap["top_factors"] if sim_shap else None, strategy_config=_get_strategy_cfg(db))
    return {
        "dataset_id": payload.dataset_id, "original": orig_pred, "simulated": sim_pred,
        "probability_delta": prob_delta,
        "relative_change_pct": round((prob_delta / max(orig_pred["churn_probability"], 1e-6)) * 100, 2),
        "modified_features": modified_diffs, "original_shap": orig_shap, "simulated_shap": sim_shap,
        "recommendations": recs,
        "disclaimer": "Model-based sensitivity scenario — not a proven causal effect of retention actions.",
    }
