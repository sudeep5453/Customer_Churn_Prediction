"""Business-aware, explainability-driven Personalized Retention Action Plan Engine.

Ranks customer-specific actions using calibrated churn probability, revenue exposure,
SHAP attributions, and configurable intervention costs/budget constraints.
Never infers unresolved complaints beyond recorded counts or promises guaranteed retention.
"""

from __future__ import annotations

from typing import Any

DEFAULT_STRATEGY_CONFIG: dict[str, Any] = {
    "currency": "USD",
    "max_discount_pct": 15.0,
    "default_contact_cost": 12.0,
    "max_intervention_cost": 75.0,
    "retention_budget": 15000.0,
    "campaign_duration_days": 30,
    "assumed_effectiveness_pct": 20.0,
    "offer_costs": {
        "contract_upgrade_incentive": 35.0,
        "plan_right_sizing_review": 15.0,
        "tech_support_trial": 20.0,
        "security_bundle_offer": 18.0,
        "onboarding_checkin": 12.0,
        "autopay_convenience_outreach": 6.0,
        "service_quality_audit": 25.0,
        "intl_package_review": 18.0,
        "daytime_tier_review": 15.0,
        "loyalty_engagement": 8.0,
    },
}


def _find_shap_val(top_factors: list[dict[str, Any]] | None, keyword: str) -> float | None:
    if not top_factors:
        return None
    kw = keyword.lower()
    for f in top_factors:
        fname = str(f.get("feature", "")).lower()
        if kw in fname:
            return round(float(f.get("shap_value", f.get("weight", 0.0))), 4)
    return None


def generate_retention_recommendations(
    dataset_id: str,
    customer_features: dict[str, Any],
    churn_probability: float,
    risk_band: str,
    top_factors: list[dict[str, Any]] | None = None,
    strategy_config: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    cfg = {**DEFAULT_STRATEGY_CONFIG, **(strategy_config or {})}
    costs = {**DEFAULT_STRATEGY_CONFIG["offer_costs"], **(cfg.get("offer_costs") or {})}
    max_cost = float(cfg.get("max_intervention_cost", 75.0))
    monthly_charge = float(customer_features.get("monthly_charges", 0.0) or 0.0) if dataset_id == "ibm_telco" else 0.0
    exposure = churn_probability * monthly_charge if monthly_charge > 0 else 0.0

    recs: list[dict[str, Any]] = []

    def add(
        title: str,
        category: str,
        priority: str,
        trigger: str,
        feature_value: str,
        rationale: str,
        department: str,
        timeframe: str,
        cost_key: str,
        follow_up: str,
        action_steps: list[str],
    ) -> None:
        shap_v = _find_shap_val(top_factors, trigger.split("_")[0] if trigger != "overall_risk_band" else "___none___")
        est_cost = float(costs.get(cost_key, cfg.get("default_contact_cost", 12.0)))
        eligible = est_cost <= max_cost
        # Business-aware ranking score combining probability, exposure, SHAP support & budget fit
        risk_w = churn_probability * 60.0
        exp_w = min(25.0, exposure * 0.35) if exposure > 0 else 0.0
        shap_w = min(15.0, max(0.0, (shap_v or 0.0) * 18.0))
        cost_penalty = 0.0 if eligible else -20.0
        rank_score = round(risk_w + exp_w + shap_w + cost_penalty, 2)
        recs.append({
            "title": title,
            "category": category,
            "priority": priority,
            "trigger_feature": trigger,
            "supporting_feature_value": feature_value,
            "supporting_shap_value": shap_v,
            "rationale": rationale,
            "department": department,
            "timeframe": timeframe,
            "estimated_cost": round(est_cost, 2),
            "currency": cfg["currency"],
            "budget_eligible": eligible,
            "follow_up_schedule": follow_up,
            "owner": f"{department} Lead",
            "status": "proposed",
            "rank_score": rank_score,
            "action_steps": action_steps,
            "caveat": "Model-guided suggestion based on statistical associations, not a guarantee of retention.",
        })

    if dataset_id == "ibm_telco":
        contract = str(customer_features.get("contract", ""))
        tenure = float(customer_features.get("tenure", 0) or 0)
        tech_sup = str(customer_features.get("tech_support", ""))
        security = str(customer_features.get("online_security", ""))
        internet = str(customer_features.get("internet_service", ""))
        payment = str(customer_features.get("payment_method", ""))

        if "month-to-month" in contract.lower():
            add(
                title="Offer Optional Longer-Term Contract Comparison",
                category="Contract optimization",
                priority="Critical" if churn_probability >= 0.70 else ("High" if churn_probability >= 0.45 else "Medium"),
                trigger="contract",
                feature_value=contract,
                rationale=(
                    "This account is on a Month-to-month contract, which historically shows higher churn "
                    "association than one-year or two-year terms in the IBM Telco dataset."
                ),
                department="Retention Strategy",
                timeframe="Within 48 hours" if churn_probability >= 0.6 else "Within 7 days",
                cost_key="contract_upgrade_incentive",
                follow_up="Day 7 and Day 30 check-in",
                action_steps=[
                    "Share a clear comparison of 1-year and 2-year pricing terms and cancellation policies.",
                    f"Only offer promotional credit within the configured {cfg['max_discount_pct']}% cap.",
                    "Confirm service satisfaction before recommending term commitment.",
                ],
            )
        if monthly_charge >= 70 or (_find_shap_val(top_factors, "monthly_charges") or 0) > 0:
            add(
                title="Review Affordable / Right-Sized Subscription Options",
                category="Pricing and affordability",
                priority="High" if monthly_charge >= 85 or churn_probability >= 0.6 else "Medium",
                trigger="monthly_charges",
                feature_value=f"{cfg['currency']} {monthly_charge:.2f}/mo",
                rationale=(
                    f"Current monthly charges ({cfg['currency']} {monthly_charge:.2f}) sit above the typical "
                    "retention cohort median and contribute to modeled billing-sensitivity risk."
                ),
                department="Billing & Pricing",
                timeframe="Within 5 business days",
                cost_key="plan_right_sizing_review",
                follow_up="Next billing cycle review",
                action_steps=[
                    "Audit active streaming or multi-line add-ons against customer preferences.",
                    "Present lower-cost tiers or tailored bundle pricing without altering essential service quality.",
                ],
            )
        if internet.lower() != "no" and tech_sup.lower() == "no":
            add(
                title="Offer Optional Technical Support Service Review",
                category="Customer support",
                priority="High" if "fiber" in internet.lower() and churn_probability >= 0.5 else "Medium",
                trigger="tech_support",
                feature_value=f"internet={internet}, tech_support={tech_sup}",
                rationale=(
                    "Active internet subscription lacks dedicated technical support. In historical data, "
                    "this combination is associated with elevated predicted churn risk."
                ),
                department="Customer Support",
                timeframe="Within 5 business days",
                cost_key="tech_support_trial",
                follow_up="Day 14 usage & satisfaction check",
                action_steps=[
                    "Provide a complimentary 30-day technical support trial option.",
                    "Verify connection quality and share quick-reference troubleshooting guides.",
                ],
            )
        if internet.lower() != "no" and security.lower() == "no":
            add(
                title="Present Online Security & Backup Bundle Option",
                category="Service bundle recommendations",
                priority="Medium",
                trigger="online_security",
                feature_value=security,
                rationale="Adding protective value-added services can improve plan completeness for active internet subscribers.",
                department="Product Marketing",
                timeframe="Within 14 days",
                cost_key="security_bundle_offer",
                follow_up="Day 30 review",
                action_steps=[
                    "Outline available device-protection and online backup bundles.",
                    "Highlight net monthly price transparency before enrollment.",
                ],
            )
        if tenure <= 12:
            add(
                title="Enroll in Structured Early-Tenure Onboarding",
                category="Customer onboarding",
                priority="High" if churn_probability >= 0.45 else "Medium",
                trigger="tenure",
                feature_value=f"{int(tenure)} months",
                rationale=f"Short tenure ({int(tenure)} months) falls inside the early-lifecycle cohort showing higher historical turnover.",
                department="Customer Success",
                timeframe="Within 72 hours",
                cost_key="onboarding_checkin",
                follow_up="Day 30 / Day 60 / Day 90 milestones",
                action_steps=[
                    "Conduct a brief welcome call covering billing clarity and self-service portal setup.",
                    "Check for early setup friction or unmet service expectations.",
                ],
            )
        if "electronic check" in payment.lower():
            add(
                title="Share Optional Automatic Billing Assistance",
                category="Billing assistance",
                priority="Low" if churn_probability < 0.55 else "Medium",
                trigger="payment_method",
                feature_value=payment,
                rationale="Electronic check payment is statistically associated with higher churn scores relative to automated methods; this does not indicate missed or failed payments.",
                department="Billing Experience",
                timeframe="Within 14 days",
                cost_key="autopay_convenience_outreach",
                follow_up="Next invoice check",
                action_steps=[
                    "Share instructions for optional bank-transfer or card auto-pay setup.",
                    "Confirm invoice delivery format and timing suit the customer.",
                ],
            )
    else:
        cs_calls = float(customer_features.get("customer_service_calls", 0) or 0)
        intl_plan = str(customer_features.get("international_plan", ""))
        intl_mins = float(customer_features.get("total_intl_minutes", 0) or 0)
        day_mins = float(customer_features.get("total_day_minutes", 0) or 0)
        day_ch = float(customer_features.get("total_day_charge", 0) or 0)
        vmail = str(customer_features.get("voice_mail_plan", ""))
        acct_len = float(customer_features.get("account_length", 0) or 0)

        if cs_calls >= 3:
            add(
                title="Prioritize Customer Service Call Investigation & Review",
                category="Service quality improvement",
                priority="Critical" if cs_calls >= 4 else "High",
                trigger="customer_service_calls",
                feature_value=f"{int(cs_calls)} recorded calls",
                rationale=(
                    f"This account records {int(cs_calls)} customer service calls, strongly associated with "
                    "elevated model churn risk. (Note: call counts alone do not confirm unresolved complaints.)"
                ),
                department="Customer Support",
                timeframe="Within 24 hours",
                cost_key="service_quality_audit",
                follow_up="24h post-review callback & Day 7 check",
                action_steps=[
                    "Review recorded interaction history to identify recurring questions or billing inquiries.",
                    "Assign a specialist to verify service quality and confirm no open requests remain.",
                ],
            )
        if intl_plan.lower() in ("yes", "true", "1"):
            add(
                title="Review International Plan Utilization & Alternatives",
                category="Subscription optimization",
                priority="High" if churn_probability >= 0.45 else "Medium",
                trigger="international_plan",
                feature_value=f"Yes ({intl_mins:.1f} intl min)",
                rationale=(
                    f"Active international plan ({intl_mins:.1f} intl minutes) strongly elevates predicted risk "
                    "in the OpenML 40701 dataset."
                ),
                department="Plan Optimization",
                timeframe="Within 72 hours",
                cost_key="intl_package_review",
                follow_up="Day 14 usage check",
                action_steps=[
                    "Compare pay-per-minute vs flat-rate international allowances using actual minutes used.",
                    "Confirm whether the customer still requires international calling coverage.",
                ],
            )
        if day_mins >= 220 or day_ch >= 38:
            add(
                title="Evaluate High Daytime Usage Plan Fit",
                category="Pricing and affordability",
                priority="High" if day_mins >= 260 else "Medium",
                trigger="total_day_minutes",
                feature_value=f"{day_mins:.1f} min (period charge {day_ch:.2f})",
                rationale=(
                    f"High daytime call volume ({day_mins:.1f} min) produces elevated period charges and ranks "
                    "among the top risk-increasing SHAP associations."
                ),
                department="Billing & Pricing",
                timeframe="Within 5 business days",
                cost_key="daytime_tier_review",
                follow_up="Next billing cycle review",
                action_steps=[
                    "Evaluate higher-allowance or bundled daytime calling options.",
                    "Share clear period-charge breakdowns transparently.",
                ],
            )
        if vmail.lower() in ("no", "false", "0") and churn_probability >= 0.40:
            add(
                title="Review Optional Voicemail & Call-Management Features",
                category="Service bundle recommendations",
                priority="Low",
                trigger="voice_mail_plan",
                feature_value="No voicemail plan",
                rationale="Accounts without voicemail plans show higher risk associations in this telecom dataset.",
                department="Product Marketing",
                timeframe="Within 14 days",
                cost_key="loyalty_engagement",
                follow_up="Day 30 review",
                action_steps=["Present optional voicemail add-on details during routine outreach."],
            )
        if acct_len <= 60:
            add(
                title="Provide Early-Account Relationship Check-In",
                category="Customer onboarding",
                priority="Medium",
                trigger="account_length",
                feature_value=f"{int(acct_len)} account days",
                rationale=f"Relatively newer account ({int(acct_len)} days) may benefit from proactive onboarding guidance.",
                department="Customer Success",
                timeframe="Within 7 days",
                cost_key="onboarding_checkin",
                follow_up="Day 30 follow-up",
                action_steps=[
                    "Send clear plan summary and usage tips.",
                    "Offer direct support contact for account inquiries.",
                ],
            )

    if not recs:
        add(
            title="Maintain Standard Loyalty & Engagement Cadence" if risk_band == "Low" else "Schedule Exploratory Account Health Review",
            category="Loyalty and engagement",
            priority="Low" if risk_band == "Low" else "Medium",
            trigger="overall_risk_band",
            feature_value=f"{risk_band} ({churn_probability * 100:.1f}%)",
            rationale=f"No individual threshold rule escalated this {risk_band}-risk account; maintain proactive monitoring.",
            department="Customer Relationship Management",
            timeframe="Next scheduled cycle",
            cost_key="loyalty_engagement",
            follow_up="Quarterly review",
            action_steps=[
                "Continue monitoring churn score shifts across subsequent scoring cycles.",
                "Collect optional feedback during regular communications.",
            ],
        )

    recs.sort(key=lambda r: r["rank_score"], reverse=True)
    return recs
