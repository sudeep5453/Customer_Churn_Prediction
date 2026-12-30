"""ReportLab PDF generator for executive, evaluation, revenue, and individual customer churn reports."""

from __future__ import annotations

import io
from datetime import datetime, timezone
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def _build_doc(title: str, subtitle: str, sections: list[dict[str, Any]]) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter, topMargin=0.6 * inch, bottomMargin=0.6 * inch, leftMargin=0.6 * inch, rightMargin=0.6 * inch)
    styles = getSampleStyleSheet()

    title_style = ParagraphStyle("CITitle", parent=styles["Title"], textColor=colors.HexColor("#1E1B4B"), fontSize=18, spaceAfter=4)
    sub_style = ParagraphStyle("CISub", parent=styles["Normal"], textColor=colors.HexColor("#475569"), fontSize=9.5, spaceAfter=14)
    h2_style = ParagraphStyle("CIH2", parent=styles["Heading2"], textColor=colors.HexColor("#4338CA"), fontSize=12, spaceBefore=10, spaceAfter=6)
    body_style = ParagraphStyle("CIBody", parent=styles["Normal"], textColor=colors.HexColor("#1E293B"), fontSize=9, leading=13, spaceAfter=6)
    foot_style = ParagraphStyle("CIFoot", parent=styles["Normal"], textColor=colors.HexColor("#64748B"), fontSize=7.5, spaceBefore=14)

    story = [
        Paragraph(f"ChurnInsight AI — {title}", title_style),
        Paragraph(f"{subtitle} · Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}", sub_style),
    ]

    for sec in sections:
        story.append(Paragraph(sec["heading"], h2_style))
        if sec.get("text"):
            story.append(Paragraph(sec["text"], body_style))
        if sec.get("table"):
            tbl_data = sec["table"]
            col_widths = sec.get("col_widths")
            t = Table(tbl_data, colWidths=col_widths, repeatRows=1)
            t.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]))
            story.append(t)
            story.append(Spacer(1, 8))

    story.append(Paragraph(
        "ChurnInsight AI — Predict Smarter. Explain Clearly. Retain Better. | Statistical estimates reflect model associations, not guaranteed causal outcomes.",
        foot_style,
    ))
    doc.build(story)
    buf.seek(0)
    return buf.getvalue()


def generate_model_evaluation_pdf(metrics_payload: dict[str, Any]) -> bytes:
    ds_name = metrics_payload.get("display_name", metrics_payload.get("dataset_id", ""))
    sel = metrics_payload.get("selected_model_key", "")
    models = metrics_payload.get("models", {})
    table = [["Model", "Cal.", "Thr", "Acc", "Prec", "Rec", "F1", "ROC", "PR", "Brier", "ECE"]]
    for k, info in models.items():
        tm = info["test_metrics"]
        star = " *" if k == sel else ""
        table.append([
            info["display_name"][:22] + star,
            info.get("calibration_method", "none")[:6],
            f"{tm['threshold']:.3f}",
            f"{tm['accuracy']*100:.1f}%",
            f"{tm['precision']*100:.1f}%",
            f"{tm['recall']*100:.1f}%",
            f"{tm['f1_score']*100:.1f}%",
            f"{tm['roc_auc']:.3f}",
            f"{tm['pr_auc']:.3f}",
            f"{tm['brier_score']:.3f}",
            f"{tm.get('ece', 0):.3f}",
        ])
    sections = [
        {"heading": "Selection Rationale", "text": metrics_payload.get("selection_rationale", "")},
        {"heading": "Untouched 30% Test Set Comparison (* Active)", "table": table},
    ]
    prev = metrics_payload.get("previous_comparison")
    if prev:
        dp = prev["delta_percentage_points"]
        sections.append({
            "heading": "Before vs After Upgrade Comparison",
            "table": [
                ["Metric", "Previous", "Upgraded", "Delta"],
                ["Accuracy", f"{prev['previous_test_metrics']['accuracy']*100:.2f}%", f"{prev['new_test_metrics']['accuracy']*100:.2f}%", f"{dp['accuracy_pp']:+.2f} pp"],
                ["Recall", f"{prev['previous_test_metrics']['recall']*100:.2f}%", f"{prev['new_test_metrics']['recall']*100:.2f}%", f"{dp['recall_pp']:+.2f} pp"],
                ["F1-Score", f"{prev['previous_test_metrics']['f1_score']*100:.2f}%", f"{prev['new_test_metrics']['f1_score']*100:.2f}%", f"{dp['f1_score_pp']:+.2f} pp"],
                ["ROC-AUC", f"{prev['previous_test_metrics']['roc_auc']:.4f}", f"{prev['new_test_metrics']['roc_auc']:.4f}", f"{dp['roc_auc_delta']:+.4f}"],
                ["Brier Score", f"{prev['previous_test_metrics']['brier_score']:.4f}", f"{prev['new_test_metrics']['brier_score']:.4f}", f"{dp['brier_delta']:+.4f}"],
            ],
        })
    return _build_doc("Model Evaluation Report", f"{ds_name} · v{metrics_payload.get('model_version', '')}", sections)


def generate_revenue_exposure_pdf(rev_data: dict[str, Any]) -> bytes:
    if not rev_data.get("has_monthly_charges"):
        return _build_doc(
            "Revenue Risk Report",
            f"Dataset: {rev_data.get('dataset_id', '')}",
            [{"heading": "Availability Notice", "text": rev_data.get("message", "Monthly recurring charges unavailable.")}],
        )
    cur = rev_data.get("currency", "USD")
    sections = [
        {
            "heading": "Portfolio Billing Exposure Summary",
            "text": rev_data.get("horizon_disclaimer", "Probability-weighted monthly billing exposure. Prediction horizon is not established."),
            "table": [
                ["Metric", "Value"],
                ["Total Monthly Recurring Revenue (MRR)", f"{cur} {rev_data['total_monthly_revenue']:,.2f}"],
                ["High-Risk Customer MRR (Unweighted)", f"{cur} {rev_data.get('high_risk_mrr', 0):,.2f}"],
                ["Critical-Risk Customer MRR (Unweighted)", f"{cur} {rev_data.get('critical_risk_mrr', 0):,.2f}"],
                ["Probability-Weighted Monthly Exposure", f"{cur} {rev_data['estimated_monthly_revenue_exposure']:,.2f}"],
                ["At-Risk Customer Count (High + Critical)", str(rev_data.get("at_risk_customers", 0))],
            ],
        },
        {
            "heading": "Exposure by Risk Band",
            "table": [["Risk Band", "Customers", f"MRR ({cur})", f"Weighted Exposure ({cur})"]]
            + [[b["band"], str(b["customers"]), f"{b['mrr']:,.2f}", f"{b['exposure']:,.2f}"] for b in rev_data.get("exposure_by_risk_band", [])],
        },
        {
            "heading": "Exposure by Contract Type",
            "table": [["Contract", "Customers", f"MRR ({cur})", f"Weighted Exposure ({cur})"]]
            + [[c["contract"], str(c["customers"]), f"{c['mrr']:,.2f}", f"{c['exposure']:,.2f}"] for c in rev_data.get("exposure_by_contract", [])],
        },
    ]
    return _build_doc("Revenue Risk & Billing Exposure Report", f"Dataset: {rev_data.get('dataset_id')} · Currency: {cur}", sections)


def generate_executive_summary_pdf(overview: dict[str, Any]) -> bytes:
    k = overview.get("kpis", {})
    am = overview.get("active_model") or {}
    sections = [
        {
            "heading": "Executive KPIs",
            "table": [
                ["KPI", "Measured Value"],
                ["Total Customers", f"{k.get('total_customers', 0):,}"],
                ["Predicted Churners", f"{k.get('predicted_churners', 0):,} ({k.get('predicted_churn_rate', 0)*100:.1f}%)"],
                ["Predicted Retainers", f"{k.get('predicted_retainers', 0):,}"],
                ["Critical-Risk Customers", f"{k.get('critical_risk_customers', 0):,}"],
                ["High-Risk Customers", f"{k.get('high_risk_customers_only', k.get('high_risk_customers', 0)):,}"],
                ["Average Churn Probability", f"{k.get('avg_churn_probability', 0)*100:.1f}%"],
                ["Active Model", f"{am.get('model_name', 'Not trained')} (v{am.get('model_version', '—')})"],
                ["Validated Test Accuracy", f"{(am.get('test_metrics', {}).get('accuracy', 0))*100:.2f}%"],
                ["Validated Churn Recall", f"{(am.get('test_metrics', {}).get('recall', 0))*100:.2f}%"],
                ["Validated Churn F1-Score", f"{(am.get('test_metrics', {}).get('f1_score', 0))*100:.2f}%"],
            ],
        },
        {
            "heading": "Priority High-Risk Accounts (Top 8)",
            "table": [["Customer ID", "Segment", "Churn Prob", "Risk Band"]]
            + [[c["customer_code"], str(c.get("segment_label", "")), f"{c['churn_probability']*100:.1f}%", c["risk_band"]] for c in overview.get("priority_customers", [])],
        },
    ]
    return _build_doc("Executive Churn Summary", f"Dataset: {overview.get('display_name', '')}", sections)


def generate_customer_pdf(customer: dict[str, Any], recommendations: list[dict[str, Any]]) -> bytes:
    sections = [
        {
            "heading": "Customer Risk Assessment",
            "table": [
                ["Field", "Value"],
                ["Customer ID", str(customer.get("customer_code"))],
                ["Dataset", str(customer.get("dataset_id"))],
                ["Segment", str(customer.get("segment_label", "—"))],
                ["Churn Probability", f"{float(customer.get('churn_probability') or 0)*100:.2f}%"],
                ["Retention Probability", f"{(1 - float(customer.get('churn_probability') or 0))*100:.2f}%"],
                ["Risk Band", str(customer.get("risk_band", "—"))],
            ],
        },
        {
            "heading": "Personalized Retention Action Plan",
            "table": [["Priority", "Recommendation", "Department", "Timeframe"]]
            + [[r["priority"], r["title"][:42], r.get("department", "Retention"), r.get("timeframe", "7 days")] for r in recommendations[:8]],
        },
    ]
    return _build_doc(f"Customer Report — {customer.get('customer_code')}", "Individual Churn & Retention Assessment", sections)
