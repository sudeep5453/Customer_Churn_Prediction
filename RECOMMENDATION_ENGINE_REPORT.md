# Recommendation Engine Report — ChurnInsight AI v2.0

## Overview
Implemented in [`ml/inference/recommendations.py`](ml/inference/recommendations.py) and persisted via `retention_recommendations` & `strategy_configs` database tables.

## Key Design Principles
- **Customer-Specific & Evidence-Grounded**: Rules inspect actual customer features, calibrated churn probability, monthly billing exposure (when supported), and SHAP feature attributions.
- **Business-Aware Ranking**:
  `rank_score = 60 × churn_probability + min(25, exposure × 0.35) + min(15, max(0, shap_value × 18)) − (20 if cost > max_intervention_cost else 0)`
- **Rich Structured Action Plans**: Every item includes `title`, `category`, `priority` (`Critical`/`High`/`Medium`/`Low`), `supporting_feature_value`, `supporting_shap_value`, `department`, `timeframe`, `estimated_cost`, `follow_up_schedule`, `owner`, `action_steps`, and explicit non-causal `caveat`.
- **7-State Persistent Workflow**: `proposed` → `approved` → `assigned` → `in_progress` → `completed` | `follow_up_required` | `rejected` (`PATCH /api/recommendations/{rec_id}/status`).
- **Configurable Strategy Constraints**: Currency, max discount %, default contact cost, max intervention cost, retention budget, and assumed effectiveness % managed via `GET/PUT /api/strategy/config` and the Settings UI.

## Ethical Guardrails
- Never recommends altering sensitive or immutable attributes (`gender`, `senior_citizen`, `partner`, `dependents`, `state`, `tenure`, `account_length`).
- Does **not** infer that customer service calls represent unresolved complaints or that manual electronic check payments indicate missed/failed payments.
- Never promises guaranteed churn reduction without actual longitudinal outcome trials.
