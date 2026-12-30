"""Customers CRUD, Action Plan Workflows, Strategy Config, Revenue Risk + Financial Simulator, Monitoring, PDF/CSV/XLSX Exports, Global Search."""

from __future__ import annotations

import io
import json
from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from sqlalchemy import desc
from sqlalchemy.orm import Session

from backend.app.database.session import get_db
from backend.app.models.entities import (
    AuditLog,
    CampaignCustomer,
    Customer,
    CustomerNote,
    ModelVersion,
    Prediction,
    ReportRecord,
    RetentionCampaign,
    RetentionRecommendation,
    StrategyConfig,
    User,
)
from backend.app.schemas.api_schemas import (
    CampaignCreateRequest,
    CampaignUpdateRequest,
    CustomerCreateRequest,
    CustomerNoteCreateRequest,
    CustomerUpdateRequest,
    FinancialSimulateRequest,
    RecommendationStatusRequest,
    StrategyConfigUpdateRequest,
)
from backend.app.security.auth import get_current_user, get_optional_user
from backend.app.services.bootstrap_service import assign_segment, write_audit_log
from backend.app.services.pdf_service import (
    generate_customer_pdf,
    generate_executive_summary_pdf,
    generate_model_evaluation_pdf,
    generate_revenue_exposure_pdf,
)
from ml.config import ARTIFACTS_DIR, DATASET_SPECS, PROCESSED_DATA_DIR
from ml.explainability.explainer import explain_instance_shap
from ml.inference.predictor import is_model_trained, predict_single
from ml.inference.recommendations import DEFAULT_STRATEGY_CONFIG, generate_retention_recommendations
from ml.monitoring.drift import compute_feature_drift

router = APIRouter(tags=["Business Intelligence & Retention"])

# Live API telemetry ring buffer populated by main.py middleware
API_TELEMETRY: dict[str, Any] = {"total_requests": 0, "error_responses": 0, "latencies_ms": []}


def _get_strategy_cfg(db: Session) -> dict[str, Any]:
    row = db.query(StrategyConfig).filter(StrategyConfig.config_key == "default").first()
    return {**DEFAULT_STRATEGY_CONFIG, **(row.config_json or {})} if row else dict(DEFAULT_STRATEGY_CONFIG)


def _cust_to_dict(c: Customer, include_features: bool = False) -> dict[str, Any]:
    d = {
        "id": c.id, "dataset_id": c.dataset_key, "customer_code": c.customer_code,
        "churn_probability": round(float(c.latest_churn_probability), 4) if c.latest_churn_probability is not None else None,
        "retention_probability": round(1.0 - float(c.latest_churn_probability), 4) if c.latest_churn_probability is not None else None,
        "predicted_class": c.latest_predicted_class, "risk_band": c.latest_risk_band,
        "actual_churn": c.actual_churn, "monthly_charges": c.monthly_charges,
        "monthly_billing_exposure": round(float(c.latest_churn_probability) * float(c.monthly_charges), 2) if (c.latest_churn_probability is not None and c.monthly_charges is not None) else None,
        "segment_label": c.segment_label,
        "updated_at": c.updated_at.isoformat() if c.updated_at else None,
    }
    if include_features:
        d["features"] = c.features_json
    return d


@router.get("/search")
def global_search(q: str = Query(min_length=1, max_length=80), db: Session = Depends(get_db)) -> dict[str, Any]:
    term = f"%{q.strip()}%"
    custs = db.query(Customer).filter(Customer.customer_code.ilike(term)).limit(8).all()
    camps = db.query(RetentionCampaign).filter(RetentionCampaign.name.ilike(term)).limit(5).all()
    models = db.query(ModelVersion).filter(ModelVersion.display_name.ilike(term)).limit(5).all()
    return {
        "customers": [{"customer_code": c.customer_code, "dataset_id": c.dataset_key, "risk_band": c.latest_risk_band} for c in custs],
        "campaigns": [{"id": c.id, "name": c.name, "status": c.status} for c in camps],
        "models": [{"id": m.id, "display_name": m.display_name, "dataset_id": m.dataset_key, "is_active": m.is_active} for m in models],
    }


@router.get("/customers")
def list_customers(
    dataset_id: str = Query(default="telecom", pattern="^(telecom|ibm_telco)$"),
    risk_band: str | None = Query(default=None),
    segment: str | None = Query(default=None),
    search: str | None = Query(default=None),
    sort_by: str = Query(default="risk_desc", pattern="^(risk_desc|risk_asc|code_asc|charges_desc)$"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=200),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    q = db.query(Customer).filter(Customer.dataset_key == dataset_id)
    if risk_band:
        q = q.filter(Customer.latest_risk_band == risk_band)
    if segment:
        q = q.filter(Customer.segment_label == segment)
    if search:
        q = q.filter(Customer.customer_code.ilike(f"%{search.strip()}%"))
    total = q.count()
    if sort_by == "risk_asc":
        q = q.order_by(Customer.latest_churn_probability.asc())
    elif sort_by == "code_asc":
        q = q.order_by(Customer.customer_code.asc())
    elif sort_by == "charges_desc":
        q = q.order_by(desc(Customer.monthly_charges))
    else:
        q = q.order_by(desc(Customer.latest_churn_probability))
    rows = q.offset((page - 1) * page_size).limit(page_size).all()
    return {"total": total, "page": page, "page_size": page_size, "items": [_cust_to_dict(c, include_features=False) for c in rows]}


@router.post("/customers", status_code=201)
def create_customer(payload: CustomerCreateRequest, db: Session = Depends(get_db), user: User = Depends(get_current_user)) -> dict[str, Any]:
    code = payload.customer_code.strip()
    if db.query(Customer).filter(Customer.dataset_key == payload.dataset_id, Customer.customer_code == code).first():
        raise HTTPException(status_code=409, detail="Customer code already exists in this dataset.")
    prob = pred_cls = band = None
    if is_model_trained(payload.dataset_id):
        res = predict_single(payload.dataset_id, payload.features, customer_id=code)
        prob, pred_cls, band = res["churn_probability"], res["predicted_class"], res["risk_band"]
    mc = float(payload.features["monthly_charges"]) if (DATASET_SPECS[payload.dataset_id]["has_monthly_charges"] and payload.features.get("monthly_charges") is not None) else None
    cust = Customer(
        dataset_key=payload.dataset_id, customer_code=code, features_json=payload.features,
        actual_churn=payload.actual_churn, latest_churn_probability=prob,
        latest_predicted_class=pred_cls, latest_risk_band=band, monthly_charges=mc,
        segment_label=assign_segment(payload.dataset_id, payload.features, prob or 0.0),
    )
    db.add(cust)
    db.commit()
    db.refresh(cust)
    write_audit_log(db, "CUSTOMER_CREATE", f"customer:{code}", user=user)
    return _cust_to_dict(cust, include_features=True)


@router.patch("/customers/{customer_id}")
def update_customer(customer_id: str, payload: CustomerUpdateRequest, dataset_id: str = Query(default="telecom"), db: Session = Depends(get_db), user: User = Depends(get_current_user)) -> dict[str, Any]:
    cust = db.get(Customer, int(customer_id)) if customer_id.isdigit() else None
    if not cust:
        cust = db.query(Customer).filter(Customer.dataset_key == dataset_id, Customer.customer_code == customer_id).first()
    if not cust:
        raise HTTPException(status_code=404, detail="Customer not found.")
    merged = {**cust.features_json, **payload.features}
    cust.features_json = merged
    if payload.actual_churn is not None:
        cust.actual_churn = payload.actual_churn
    if is_model_trained(cust.dataset_key):
        res = predict_single(cust.dataset_key, merged, customer_id=cust.customer_code)
        cust.latest_churn_probability = res["churn_probability"]
        cust.latest_predicted_class = res["predicted_class"]
        cust.latest_risk_band = res["risk_band"]
        cust.segment_label = assign_segment(cust.dataset_key, merged, res["churn_probability"])
    if DATASET_SPECS[cust.dataset_key]["has_monthly_charges"] and merged.get("monthly_charges") is not None:
        cust.monthly_charges = float(merged["monthly_charges"])
    db.commit()
    db.refresh(cust)
    write_audit_log(db, "CUSTOMER_UPDATE", f"customer:{cust.customer_code}", user=user)
    return _cust_to_dict(cust, include_features=True)


@router.delete("/customers/{customer_id}")
def delete_customer(customer_id: str, dataset_id: str = Query(default="telecom"), db: Session = Depends(get_db), user: User = Depends(get_current_user)) -> dict[str, Any]:
    cust = db.get(Customer, int(customer_id)) if customer_id.isdigit() else None
    if not cust:
        cust = db.query(Customer).filter(Customer.dataset_key == dataset_id, Customer.customer_code == customer_id).first()
    if not cust:
        raise HTTPException(status_code=404, detail="Customer not found.")
    code = cust.customer_code
    db.delete(cust)
    db.commit()
    write_audit_log(db, "CUSTOMER_DELETE", f"customer:{code}", user=user)
    return {"deleted": True, "customer_code": code}


@router.get("/customers/high-risk")
def high_risk_customers(dataset_id: str = Query(default="telecom", pattern="^(telecom|ibm_telco)$"), limit: int = Query(default=50, ge=1, le=200), db: Session = Depends(get_db)) -> dict[str, Any]:
    rows = db.query(Customer).filter(Customer.dataset_key == dataset_id, Customer.latest_risk_band.in_(["High", "Critical"])).order_by(desc(Customer.latest_churn_probability)).limit(limit).all()
    return {"dataset_id": dataset_id, "count": len(rows), "items": [_cust_to_dict(c, include_features=True) for c in rows]}


@router.get("/customers/{customer_id}")
def get_customer_detail(customer_id: str, dataset_id: str = Query(default="telecom", pattern="^(telecom|ibm_telco)$"), db: Session = Depends(get_db)) -> dict[str, Any]:
    cust = db.get(Customer, int(customer_id)) if customer_id.isdigit() else None
    if cust is None:
        cust = db.query(Customer).filter(Customer.dataset_key == dataset_id, Customer.customer_code == customer_id).first()
    if cust is None:
        raise HTTPException(status_code=404, detail="Customer not found.")
    notes = db.query(CustomerNote).filter(CustomerNote.customer_id == cust.id).order_by(desc(CustomerNote.created_at)).all()
    preds = db.query(Prediction).filter(Prediction.customer_code == cust.customer_code, Prediction.dataset_key == cust.dataset_key).order_by(desc(Prediction.created_at)).limit(10).all()
    return {
        **_cust_to_dict(cust, include_features=True),
        "notes": [{"id": n.id, "author_email": n.author_email, "note": n.note, "created_at": n.created_at.isoformat()} for n in notes],
        "prediction_history": [{"id": p.id, "prediction_type": p.prediction_type, "churn_probability": round(float(p.churn_probability), 4), "risk_band": p.risk_band, "model_version": p.model_version, "created_at": p.created_at.isoformat()} for p in preds],
    }


@router.post("/customers/{customer_id}/notes", status_code=201)
def add_customer_note(customer_id: str, payload: CustomerNoteCreateRequest, dataset_id: str = Query(default="telecom"), db: Session = Depends(get_db), user: User = Depends(get_current_user)) -> dict[str, Any]:
    cust = db.get(Customer, int(customer_id)) if customer_id.isdigit() else None
    if not cust:
        cust = db.query(Customer).filter(Customer.dataset_key == dataset_id, Customer.customer_code == customer_id).first()
    if not cust:
        raise HTTPException(status_code=404, detail="Customer not found.")
    note = CustomerNote(customer_id=cust.id, author_email=user.email, note=payload.note.strip())
    db.add(note)
    db.commit()
    db.refresh(note)
    return {"id": note.id, "author_email": note.author_email, "note": note.note, "created_at": note.created_at.isoformat()}


@router.get("/strategy/config")
def get_strategy_config(db: Session = Depends(get_db)) -> dict[str, Any]:
    return _get_strategy_cfg(db)


@router.put("/strategy/config")
def update_strategy_config(payload: StrategyConfigUpdateRequest, db: Session = Depends(get_db), user: User = Depends(get_current_user)) -> dict[str, Any]:
    row = db.query(StrategyConfig).filter(StrategyConfig.config_key == "default").first()
    merged = {**DEFAULT_STRATEGY_CONFIG, **payload.model_dump()}
    if not row:
        row = StrategyConfig(config_key="default", config_json=merged, updated_by_email=user.email)
        db.add(row)
    else:
        row.config_json = merged
        row.updated_by_email = user.email
    db.commit()
    write_audit_log(db, "STRATEGY_CONFIG_UPDATE", "strategy:default", user=user, details={"currency": merged["currency"]})
    return merged


@router.get("/recommendations/{customer_id}")
def get_recommendations(customer_id: str, dataset_id: str = Query(default="telecom", pattern="^(telecom|ibm_telco)$"), persist: bool = Query(default=False), db: Session = Depends(get_db)) -> dict[str, Any]:
    cust = db.get(Customer, int(customer_id)) if customer_id.isdigit() else None
    if not cust:
        cust = db.query(Customer).filter(Customer.dataset_key == dataset_id, Customer.customer_code == customer_id).first()
    if not cust:
        raise HTTPException(status_code=404, detail="Customer not found.")
    top_factors = None
    if is_model_trained(cust.dataset_key):
        try:
            top_factors = explain_instance_shap(cust.dataset_key, cust.features_json, top_k=8)["top_factors"]
        except Exception:
            top_factors = None
    cfg = _get_strategy_cfg(db)
    recs = generate_retention_recommendations(cust.dataset_key, cust.features_json, float(cust.latest_churn_probability or 0.0), cust.latest_risk_band or "Low", top_factors, strategy_config=cfg)
    if persist:
        for r in recs:
            exists = db.query(RetentionRecommendation).filter(RetentionRecommendation.dataset_key == cust.dataset_key, RetentionRecommendation.customer_code == cust.customer_code, RetentionRecommendation.title == r["title"]).first()
            if not exists:
                db.add(RetentionRecommendation(
                    dataset_key=cust.dataset_key, customer_code=cust.customer_code, title=r["title"],
                    category=r["category"], priority=r["priority"], trigger_feature=r["trigger_feature"],
                    supporting_feature_value=str(r.get("supporting_feature_value", "")),
                    supporting_shap_value=r.get("supporting_shap_value"),
                    department=r.get("department", "Retention Strategy"), timeframe=r.get("timeframe", "Within 7 days"),
                    estimated_cost=float(r.get("estimated_cost", 0.0)), owner=r.get("owner", "Unassigned"),
                    follow_up_schedule=r.get("follow_up_schedule", ""), rationale=r["rationale"],
                    action_steps_json=r["action_steps"],
                ))
        db.commit()
    tracked = db.query(RetentionRecommendation).filter(RetentionRecommendation.dataset_key == cust.dataset_key, RetentionRecommendation.customer_code == cust.customer_code).all()
    tmap = {t.title: t for t in tracked}
    for r in recs:
        if r["title"] in tmap:
            t = tmap[r["title"]]
            r["db_id"] = t.id
            r["status"] = t.status
            r["owner"] = t.owner
            r["outcome_note"] = t.outcome_note
    return {"customer_code": cust.customer_code, "dataset_id": cust.dataset_key, "churn_probability": cust.latest_churn_probability, "risk_band": cust.latest_risk_band, "currency": cfg["currency"], "recommendations": recs}


@router.patch("/recommendations/{rec_id}/status")
def update_recommendation_status(rec_id: int, payload: RecommendationStatusRequest, db: Session = Depends(get_db), user: User = Depends(get_current_user)) -> dict[str, Any]:
    rec = db.get(RetentionRecommendation, rec_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Recommendation not found.")
    rec.status = payload.status
    if payload.owner is not None:
        rec.owner = payload.owner
    if payload.outcome_note is not None:
        rec.outcome_note = payload.outcome_note
    if payload.estimated_cost is not None:
        rec.estimated_cost = payload.estimated_cost
    db.commit()
    write_audit_log(db, "RECOMMENDATION_UPDATE", f"rec:{rec.id}", user=user, details={"status": payload.status})
    return {"id": rec.id, "status": rec.status, "owner": rec.owner, "outcome_note": rec.outcome_note, "estimated_cost": rec.estimated_cost}


@router.post("/campaigns", status_code=201)
def create_campaign(payload: CampaignCreateRequest, db: Session = Depends(get_db), user: User = Depends(get_current_user)) -> dict[str, Any]:
    camp = RetentionCampaign(
        name=payload.name.strip(), dataset_key=payload.dataset_id, description=payload.description.strip(),
        target_risk_band=payload.target_risk_band, channel=payload.channel,
        offer_summary=payload.offer_summary.strip(), budget=payload.budget,
        status=payload.status, created_by_user_id=user.id,
    )
    db.add(camp)
    db.flush()
    for code in payload.customer_codes[:200]:
        db.add(CampaignCustomer(campaign_id=camp.id, customer_code=code, follow_up_status="pending"))
    db.commit()
    db.refresh(camp)
    write_audit_log(db, "CAMPAIGN_CREATE", f"campaign:{camp.id}", user=user, details={"name": camp.name})
    return {"id": camp.id, "name": camp.name, "dataset_id": camp.dataset_key, "status": camp.status, "budget": camp.budget, "member_count": len(payload.customer_codes[:200])}


@router.get("/campaigns")
def list_campaigns(dataset_id: str | None = Query(default=None), db: Session = Depends(get_db)) -> dict[str, Any]:
    q = db.query(RetentionCampaign)
    if dataset_id:
        q = q.filter(RetentionCampaign.dataset_key == dataset_id)
    items = []
    for c in q.order_by(desc(RetentionCampaign.created_at)).all():
        members = db.query(CampaignCustomer).filter(CampaignCustomer.campaign_id == c.id).all()
        counts: dict[str, int] = {}
        for m in members:
            counts[m.follow_up_status] = counts.get(m.follow_up_status, 0) + 1
        items.append({
            "id": c.id, "name": c.name, "dataset_id": c.dataset_key, "description": c.description,
            "target_risk_band": c.target_risk_band, "channel": c.channel, "offer_summary": c.offer_summary,
            "budget": c.budget, "status": c.status, "member_count": len(members),
            "outcome_breakdown": counts, "created_at": c.created_at.isoformat(),
        })
    return {"campaigns": items}


@router.patch("/campaigns/{campaign_id}")
def update_campaign(campaign_id: int, payload: CampaignUpdateRequest, db: Session = Depends(get_db), user: User = Depends(get_current_user)) -> dict[str, Any]:
    camp = db.get(RetentionCampaign, campaign_id)
    if not camp:
        raise HTTPException(status_code=404, detail="Campaign not found.")
    for field, val in payload.model_dump(exclude_unset=True).items():
        setattr(camp, field, val)
    db.commit()
    db.refresh(camp)
    write_audit_log(db, "CAMPAIGN_UPDATE", f"campaign:{camp.id}", user=user, details=payload.model_dump(exclude_unset=True))
    return {"id": camp.id, "name": camp.name, "status": camp.status, "budget": camp.budget}


@router.get("/analytics/risk")
def analytics_risk(dataset_id: str = Query(default="telecom", pattern="^(telecom|ibm_telco)$"), db: Session = Depends(get_db)) -> dict[str, Any]:
    spec = DATASET_SPECS[dataset_id]
    customers = db.query(Customer).filter(Customer.dataset_key == dataset_id).all()
    probs = [c.latest_churn_probability for c in customers if c.latest_churn_probability is not None]
    counts, edges = np.histogram(probs, bins=10, range=(0.0, 1.0)) if probs else (np.zeros(10), np.linspace(0, 1, 11))
    hist_bins = [{"range": f"{int(edges[i]*100)}–{int(edges[i+1]*100)}%", "count": int(counts[i])} for i in range(len(counts))]
    band_counts = {b: 0 for b in ("Low", "Moderate", "High", "Critical")}
    for c in customers:
        if c.latest_risk_band in band_counts:
            band_counts[c.latest_risk_band] += 1
    proc = PROCESSED_DATA_DIR / spec["processed_filename"]
    group_breakdowns: dict[str, list[dict[str, Any]]] = {}
    if proc.exists():
        df = pd.read_csv(proc)
        target = spec["target_col"]
        dims = ["contract", "internet_service", "payment_method"] if dataset_id == "ibm_telco" else ["international_plan", "voice_mail_plan", "customer_service_calls"]
        for col in dims:
            if col in df.columns:
                grp = df.groupby(df[col].astype(str))[target].agg(["count", "mean"]).reset_index()
                group_breakdowns[col] = [{"group": str(r[col]), "count": int(r["count"]), "observed_churn_rate": round(float(r["mean"]), 4)} for _, r in grp.iterrows()]
    return {
        "dataset_id": dataset_id, "total_customers": len(customers),
        "avg_predicted_churn_probability": round(float(np.mean(probs)), 4) if probs else 0.0,
        "observed_churn_rate": round(float(np.mean([c.actual_churn for c in customers if c.actual_churn is not None])), 4) if customers else 0.0,
        "risk_distribution": [{"band": k, "count": v} for k, v in band_counts.items()],
        "probability_histogram": hist_bins, "dimension_breakdowns": group_breakdowns,
    }


@router.get("/analytics/revenue")
def analytics_revenue(dataset_id: str = Query(default="ibm_telco", pattern="^(telecom|ibm_telco)$"), currency: str | None = Query(default=None), db: Session = Depends(get_db)) -> dict[str, Any]:
    spec = DATASET_SPECS[dataset_id]
    cfg = _get_strategy_cfg(db)
    cur = currency if currency in ("USD", "EUR", "GBP", "INR") else cfg["currency"]
    if not spec["has_monthly_charges"]:
        return {
            "dataset_id": dataset_id, "currency": cur, "has_monthly_charges": False,
            "message": spec["monthly_charge_note"], "estimated_monthly_revenue_exposure": None,
            "total_monthly_revenue": None, "exposure_by_risk_band": [], "exposure_by_contract": [],
            "top_revenue_risk_customers": [], "scatter_points": [],
        }

    customers = db.query(Customer).filter(Customer.dataset_key == dataset_id).all()
    default_cost = float(cfg.get("default_contact_cost", 12.0))
    eff = float(cfg.get("assumed_effectiveness_pct", 20.0)) / 100.0
    total_mrr = high_mrr = crit_mrr = total_exp = 0.0
    band_map = {b: {"customers": 0, "mrr": 0.0, "exposure": 0.0} for b in ("Low", "Moderate", "High", "Critical")}
    contract_map: dict[str, dict[str, float]] = {}
    seg_map: dict[str, dict[str, float]] = {}
    cust_rows = []
    scatter = []

    for i, c in enumerate(customers):
        mc = float(c.monthly_charges or 0.0)
        p = float(c.latest_churn_probability or 0.0)
        exp = mc * p
        total_mrr += mc
        total_exp += exp
        band = c.latest_risk_band or "Low"
        if band == "High":
            high_mrr += mc
        elif band == "Critical":
            crit_mrr += mc
        if band in band_map:
            band_map[band]["customers"] += 1
            band_map[band]["mrr"] += mc
            band_map[band]["exposure"] += exp
        ct = str(c.features_json.get("contract", "Unknown"))
        cm = contract_map.setdefault(ct, {"customers": 0, "mrr": 0.0, "exposure": 0.0})
        cm["customers"] += 1; cm["mrr"] += mc; cm["exposure"] += exp
        sg = str(c.segment_label or "Standard")
        sm = seg_map.setdefault(sg, {"customers": 0, "mrr": 0.0, "exposure": 0.0})
        sm["customers"] += 1; sm["mrr"] += mc; sm["exposure"] += exp
        cust_rows.append({
            "customer_code": c.customer_code, "monthly_charges": round(mc, 2),
            "churn_probability": round(p, 4), "monthly_billing_exposure": round(exp, 2),
            "risk_band": band, "contract": ct, "segment": sg,
            "configured_intervention_cost": default_cost,
            "scenario_retained_monthly": round(exp * eff, 2),
            "scenario_net_benefit": round(exp * eff - default_cost, 2),
        })
        if i % 12 == 0:
            scatter.append({"customer_code": c.customer_code, "monthly_charges": round(mc, 2), "churn_probability": round(p, 4), "risk_band": band})

    cust_rows.sort(key=lambda r: r["monthly_billing_exposure"], reverse=True)
    at_risk_n = int(band_map["High"]["customers"] + band_map["Critical"]["customers"])
    est_cost = round(at_risk_n * default_cost, 2)
    scenario_retained = round((band_map["High"]["exposure"] + band_map["Critical"]["exposure"]) * eff, 2)
    return {
        "dataset_id": dataset_id, "currency": cur, "has_monthly_charges": True,
        "horizon_disclaimer": "Probability-weighted monthly billing exposure. Prediction horizon is not established.",
        "formula": "Portfolio Exposure = Σ (Calibrated Churn Probability × Monthly Charges)",
        "total_monthly_revenue": round(total_mrr, 2),
        "high_risk_mrr": round(high_mrr, 2),
        "critical_risk_mrr": round(crit_mrr, 2),
        "estimated_monthly_revenue_exposure": round(total_exp, 2),
        "exposure_pct_of_mrr": round((total_exp / max(total_mrr, 1e-6)) * 100.0, 2),
        "at_risk_customers": at_risk_n,
        "estimated_intervention_cost": est_cost,
        "assumed_effectiveness_pct": cfg.get("assumed_effectiveness_pct", 20.0),
        "scenario_potential_retained_monthly": scenario_retained,
        "scenario_net_benefit_monthly": round(scenario_retained - est_cost, 2),
        "exposure_by_risk_band": [{"band": b, "customers": int(v["customers"]), "mrr": round(v["mrr"], 2), "exposure": round(v["exposure"], 2)} for b, v in band_map.items()],
        "exposure_by_contract": [{"contract": k, "customers": int(v["customers"]), "mrr": round(v["mrr"], 2), "exposure": round(v["exposure"], 2)} for k, v in contract_map.items()],
        "exposure_by_segment": sorted([{"segment": k, "customers": int(v["customers"]), "mrr": round(v["mrr"], 2), "exposure": round(v["exposure"], 2)} for k, v in seg_map.items()], key=lambda x: x["exposure"], reverse=True),
        "top_revenue_risk_customers": cust_rows[:30],
        "scatter_points": scatter,
    }


@router.post("/revenue/simulate")
def simulate_financial_retention(payload: FinancialSimulateRequest) -> dict[str, Any]:
    """Calculate financial ROI scenarios safely (zero-cost guarded, non-causal label)."""
    eff = payload.assumed_effectiveness_pct / 100.0
    delta_prob = max(0.0, (payload.baseline_churn_probability - payload.scenario_churn_probability) * eff)
    gross_monthly_rev = payload.monthly_revenue * payload.targeted_customers
    retained_monthly = gross_monthly_rev * delta_prob
    retained_period = retained_monthly * payload.period_months

    # Avoid double-counting discount: subtract discount once per period month across targeted customers
    discount_total = payload.discount_amount * payload.targeted_customers * payload.period_months
    cost_total = (payload.intervention_cost * payload.targeted_customers) * (payload.period_months if payload.cost_type == "recurring" else 1)
    total_investment = cost_total + discount_total
    net_benefit = retained_period - total_investment
    roi_pct = round((net_benefit / total_investment) * 100.0, 2) if total_investment > 0 else None

    return {
        "currency": payload.currency,
        "targeted_customers": payload.targeted_customers,
        "period_months": payload.period_months,
        "cost_type": payload.cost_type,
        "baseline_exposure_monthly": round(gross_monthly_rev * payload.baseline_churn_probability, 2),
        "scenario_exposure_monthly": round(gross_monthly_rev * max(0.0, payload.baseline_churn_probability - delta_prob), 2),
        "potential_retained_monthly": round(retained_monthly, 2),
        "potential_retained_period": round(retained_period, 2),
        "intervention_cost_total": round(cost_total, 2),
        "discount_cost_total": round(discount_total, 2),
        "total_investment": round(total_investment, 2),
        "within_budget": total_investment <= payload.campaign_budget,
        "net_retention_benefit": round(net_benefit, 2),
        "scenario_roi_pct": roi_pct,
        "disclaimer": (
            "Model-based financial scenario assuming constant monthly billing and specified intervention effectiveness. "
            "Not a proven causal effect or guaranteed financial outcome."
        ),
    }


@router.get("/monitoring")
def get_monitoring(dataset_id: str = Query(default="telecom", pattern="^(telecom|ibm_telco)$"), db: Session = Depends(get_db)) -> dict[str, Any]:
    spec = DATASET_SPECS[dataset_id]
    meta_path = ARTIFACTS_DIR / dataset_id / "model_metadata.json"
    metrics_path = ARTIFACTS_DIR / dataset_id / "metrics.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else None
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else None

    recent_preds = db.query(Prediction).filter(Prediction.dataset_key == dataset_id).order_by(desc(Prediction.created_at)).limit(500).all()
    latencies = [float(p.latency_ms) for p in recent_preds if p.latency_ms and p.latency_ms > 0]
    pred_probs = [float(p.churn_probability) for p in recent_preds]

    drift_features: list[dict[str, Any]] = []
    proc = PROCESSED_DATA_DIR / spec["processed_filename"]
    if proc.exists() and len(recent_preds) >= 10:
        ref_df = pd.read_csv(proc)
        cur_df = pd.DataFrame([p.input_features_json for p in recent_preds])
        drift_features = compute_feature_drift(ref_df, cur_df, spec["numeric_features"])

    fairness = {}
    if metrics:
        sel = metrics.get("selected_model_key")
        fairness = metrics.get("models", {}).get(sel, {}).get("fairness_slices", {})

    api_lats = API_TELEMETRY["latencies_ms"][-500:]
    err_rate = round((API_TELEMETRY["error_responses"] / max(API_TELEMETRY["total_requests"], 1)) * 100.0, 2) if API_TELEMETRY["total_requests"] else 0.0

    hist_dir = ARTIFACTS_DIR / dataset_id / "model_history"
    return {
        "dataset_id": dataset_id, "model_trained": is_model_trained(dataset_id),
        "active_model": meta,
        "rollback_available": hist_dir.exists() and any(p.is_dir() for p in hist_dir.iterdir()),
        "prediction_monitoring": {
            "logged_predictions": len(recent_preds),
            "avg_predicted_probability": round(float(np.mean(pred_probs)), 4) if pred_probs else None,
            "avg_latency_ms": round(float(np.mean(latencies)), 3) if latencies else None,
            "p95_latency_ms": round(float(np.percentile(latencies, 95)), 3) if latencies else None,
            "live_accuracy_available": False,
            "live_accuracy_note": "Live production accuracy is withheld until real ground-truth churn outcomes are recorded.",
        },
        "api_telemetry": {
            "total_requests": API_TELEMETRY["total_requests"],
            "error_responses": API_TELEMETRY["error_responses"],
            "error_rate_pct": err_rate,
            "avg_api_latency_ms": round(float(np.mean(api_lats)), 2) if api_lats else None,
            "p95_api_latency_ms": round(float(np.percentile(api_lats, 95)), 2) if api_lats else None,
        },
        "feature_drift": drift_features,
        "drift_note": "PSI < 0.10 & JS < 0.05: stable | PSI 0.10–0.25: moderate drift | PSI > 0.25: significant drift.",
        "fairness_evaluation": fairness,
        "sensitive_attributes_excluded_by_default": spec["sensitive_cols"],
    }


@router.get("/reports/pdf")
def export_pdf_report(
    dataset_id: str = Query(default="telecom", pattern="^(telecom|ibm_telco)$"),
    report_type: str = Query(default="evaluation", pattern="^(evaluation|revenue|executive|customer)$"),
    customer_id: str | None = Query(default=None),
    db: Session = Depends(get_db),
    user: User | None = Depends(get_optional_user),
) -> StreamingResponse:
    if report_type == "evaluation":
        m_path = ARTIFACTS_DIR / dataset_id / "metrics.json"
        if not m_path.exists():
            raise HTTPException(status_code=404, detail="Metrics not generated yet.")
        pdf_bytes = generate_model_evaluation_pdf(json.loads(m_path.read_text(encoding="utf-8")))
        fname = f"{dataset_id}_model_evaluation_report.pdf"
    elif report_type == "revenue":
        pdf_bytes = generate_revenue_exposure_pdf(analytics_revenue(dataset_id=dataset_id, currency=None, db=db))
        fname = f"{dataset_id}_revenue_exposure_report.pdf"
    elif report_type == "customer":
        if not customer_id:
            raise HTTPException(status_code=400, detail="customer_id required.")
        c_dict = get_customer_detail(customer_id=customer_id, dataset_id=dataset_id, db=db)
        r_dict = get_recommendations(customer_id=customer_id, dataset_id=dataset_id, persist=False, db=db)
        pdf_bytes = generate_customer_pdf(c_dict, r_dict["recommendations"])
        fname = f"{customer_id}_churn_report.pdf"
    else:
        from backend.app.api.data_routes import dashboard_overview
        pdf_bytes = generate_executive_summary_pdf(dashboard_overview(dataset_id=dataset_id, segment=None, risk_band=None, contract=None, db=db))
        fname = f"{dataset_id}_executive_summary.pdf"

    db.add(ReportRecord(dataset_key=dataset_id, report_type=f"pdf_{report_type}", file_format="pdf", row_count=1, created_by_email=user.email if user else "guest"))
    db.commit()
    return StreamingResponse(io.BytesIO(pdf_bytes), media_type="application/pdf", headers={"Content-Disposition": f'attachment; filename="{fname}"'})


@router.get("/reports/export")
def export_report(
    dataset_id: str = Query(default="telecom", pattern="^(telecom|ibm_telco)$"),
    report_type: str = Query(default="customers", pattern="^(customers|predictions|model_comparison|batch|batch_high|batch_critical|batch_failed|batch_recs)$"),
    fmt: str = Query(default="csv", pattern="^(csv|xlsx|json)$"),
    batch_job_id: str | None = Query(default=None),
    db: Session = Depends(get_db),
    user: User | None = Depends(get_optional_user),
):
    if report_type.startswith("batch"):
        if not batch_job_id:
            raise HTTPException(status_code=400, detail="batch_job_id required.")
        exp_dir = ARTIFACTS_DIR / dataset_id / "batch_exports"
        if report_type == "batch_failed":
            src = exp_dir / f"{batch_job_id}_failed.csv"
            df = pd.read_csv(src) if src.exists() else pd.DataFrame(columns=["status"])
            filename = f"{dataset_id}_{batch_job_id}_failed"
        elif report_type == "batch_recs":
            src = exp_dir / f"{batch_job_id}_recs.csv"
            df = pd.read_csv(src) if src.exists() else pd.DataFrame()
            filename = f"{dataset_id}_{batch_job_id}_recommendations"
        else:
            src = exp_dir / f"{batch_job_id}.csv"
            if not src.exists():
                raise HTTPException(status_code=404, detail="Batch export not found.")
            df = pd.read_csv(src)
            if report_type == "batch_high":
                df = df[df["risk_band"].isin(["High", "Critical"])]
                filename = f"{dataset_id}_{batch_job_id}_high_risk"
            elif report_type == "batch_critical":
                df = df[df["risk_band"] == "Critical"]
                filename = f"{dataset_id}_{batch_job_id}_critical_risk"
            else:
                filename = f"{dataset_id}_{batch_job_id}"
    elif report_type == "customers":
        rows = db.query(Customer).filter(Customer.dataset_key == dataset_id).order_by(desc(Customer.latest_churn_probability)).all()
        df = pd.DataFrame([_cust_to_dict(c, include_features=False) for c in rows])
        filename = f"{dataset_id}_customer_risk_report"
    elif report_type == "predictions":
        rows = db.query(Prediction).filter(Prediction.dataset_key == dataset_id).order_by(desc(Prediction.created_at)).limit(5000).all()
        df = pd.DataFrame([{"id": p.id, "customer_code": p.customer_code, "prediction_type": p.prediction_type, "churn_probability": p.churn_probability, "predicted_class": p.predicted_class, "risk_band": p.risk_band, "model_key": p.model_key, "model_version": p.model_version, "created_at": p.created_at.isoformat()} for p in rows])
        filename = f"{dataset_id}_prediction_history"
    else:
        csv_path = ARTIFACTS_DIR.parent / "reports" / "model_comparison.csv"
        if not csv_path.exists():
            raise HTTPException(status_code=404, detail="Model comparison report not generated yet.")
        df = pd.read_csv(csv_path)
        filename = "model_comparison_report"

    db.add(ReportRecord(dataset_key=dataset_id, report_type=report_type, file_format=fmt, row_count=int(len(df)), created_by_email=user.email if user else "guest"))
    db.commit()

    if fmt == "json":
        return StreamingResponse(iter([df.to_json(orient="records", indent=2)]), media_type="application/json", headers={"Content-Disposition": f'attachment; filename="{filename}.json"'})
    if fmt == "xlsx":
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name="ChurnInsight Report")
        buf.seek(0)
        return StreamingResponse(buf, media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", headers={"Content-Disposition": f'attachment; filename="{filename}.xlsx"'})
    buf_s = io.StringIO()
    df.to_csv(buf_s, index=False)
    buf_s.seek(0)
    return StreamingResponse(iter([buf_s.getvalue()]), media_type="text/csv", headers={"Content-Disposition": f'attachment; filename="{filename}.csv"'})


@router.get("/reports/history")
def list_reports(db: Session = Depends(get_db)) -> dict[str, Any]:
    rows = db.query(ReportRecord).order_by(desc(ReportRecord.created_at)).limit(50).all()
    return {"reports": [{"id": r.id, "dataset_id": r.dataset_key, "report_type": r.report_type, "file_format": r.file_format, "row_count": r.row_count, "created_by_email": r.created_by_email, "created_at": r.created_at.isoformat()} for r in rows]}


@router.get("/audit-logs")
def list_audit_logs(limit: int = Query(default=50, ge=1, le=200), db: Session = Depends(get_db), _user: User = Depends(get_current_user)) -> dict[str, Any]:
    rows = db.query(AuditLog).order_by(desc(AuditLog.created_at)).limit(limit).all()
    return {"logs": [{"id": a.id, "user_email": a.user_email, "action": a.action, "resource": a.resource, "details": a.details_json, "created_at": a.created_at.isoformat()} for a in rows]}
