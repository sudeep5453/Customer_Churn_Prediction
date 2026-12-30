"""Upgraded Pydantic schemas supporting full CRUD, workflow actions, strategy config, and financial ROI simulation."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, EmailStr, Field


class RegisterRequest(BaseModel):
    email: EmailStr
    full_name: str = Field(min_length=2, max_length=120)
    password: str = Field(min_length=8, max_length=128)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=128)


class UserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    email: str
    full_name: str
    role: str
    is_active: bool


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int
    user: UserResponse


class PredictRequest(BaseModel):
    dataset_id: str = Field(default="telecom", pattern="^(telecom|ibm_telco)$")
    customer_id: str | None = Field(default=None, max_length=100)
    features: dict[str, Any]
    save_prediction: bool = True
    include_shap: bool = False
    include_lime: bool = False


class ExplainRequest(BaseModel):
    dataset_id: str = Field(default="telecom", pattern="^(telecom|ibm_telco)$")
    prediction_id: int | None = None
    customer_id: str | None = None
    features: dict[str, Any] | None = None
    top_k: int = Field(default=12, ge=3, le=30)
    num_samples: int = Field(default=800, ge=200, le=3000)


class SimulateRequest(BaseModel):
    dataset_id: str = Field(default="telecom", pattern="^(telecom|ibm_telco)$")
    original_features: dict[str, Any]
    modified_features: dict[str, Any]
    include_explanations: bool = True


class FinancialSimulateRequest(BaseModel):
    monthly_revenue: float = Field(ge=0.0, description="Monthly charge or total targeted monthly revenue")
    baseline_churn_probability: float = Field(ge=0.0, le=1.0)
    scenario_churn_probability: float = Field(ge=0.0, le=1.0)
    intervention_cost: float = Field(ge=0.0, default=0.0)
    targeted_customers: int = Field(ge=1, default=1)
    campaign_budget: float = Field(ge=0.0, default=15000.0)
    discount_amount: float = Field(ge=0.0, default=0.0)
    period_months: int = Field(ge=1, le=24, default=1)
    cost_type: str = Field(default="one_time", pattern="^(one_time|recurring)$")
    assumed_effectiveness_pct: float = Field(ge=0.0, le=100.0, default=100.0)
    currency: str = Field(default="USD", pattern="^(USD|EUR|GBP|INR)$")


class TrainingStartRequest(BaseModel):
    dataset_id: str = Field(default="telecom", pattern="^(telecom|ibm_telco)$")
    models: list[str] = Field(
        default_factory=lambda: [
            "logistic_regression", "decision_tree", "random_forest", "xgboost_baseline", "xgboost_tuned"
        ]
    )
    mode: str = Field(default="fast", pattern="^(fast|balanced|standard|advanced|extended)$")
    n_trials: int | None = Field(default=None, ge=5, le=200)
    cv_splits: int = Field(default=5, ge=3, le=10)
    imbalance_strategy: str = Field(default="class_weight", pattern="^(class_weight|random_oversample)$")
    include_sensitive: bool = False
    include_engineered: bool = True
    random_state: int = Field(default=42, ge=0, le=999999)


class CampaignCreateRequest(BaseModel):
    name: str = Field(min_length=2, max_length=200)
    dataset_id: str = Field(default="telecom", pattern="^(telecom|ibm_telco)$")
    description: str = Field(default="", max_length=2000)
    target_risk_band: str = Field(default="High", max_length=64)
    channel: str = Field(default="Email", max_length=64)
    offer_summary: str = Field(default="", max_length=255)
    budget: float = Field(default=0.0, ge=0.0)
    status: str = Field(default="draft", pattern="^(draft|active|paused|completed)$")
    customer_codes: list[str] = Field(default_factory=list)


class CampaignUpdateRequest(BaseModel):
    name: str | None = Field(default=None, min_length=2, max_length=200)
    description: str | None = None
    target_risk_band: str | None = None
    channel: str | None = None
    offer_summary: str | None = None
    budget: float | None = Field(default=None, ge=0.0)
    status: str | None = Field(default=None, pattern="^(draft|active|paused|completed)$")


class CustomerCreateRequest(BaseModel):
    dataset_id: str = Field(default="telecom", pattern="^(telecom|ibm_telco)$")
    customer_code: str = Field(min_length=2, max_length=80)
    features: dict[str, Any]
    actual_churn: int | None = Field(default=None, ge=0, le=1)


class CustomerUpdateRequest(BaseModel):
    features: dict[str, Any]
    actual_churn: int | None = Field(default=None, ge=0, le=1)


class CustomerNoteCreateRequest(BaseModel):
    note: str = Field(min_length=1, max_length=2000)


class RecommendationStatusRequest(BaseModel):
    status: str = Field(pattern="^(proposed|approved|assigned|in_progress|completed|rejected|follow_up_required|dismissed|accepted)$")
    owner: str | None = None
    outcome_note: str | None = None
    estimated_cost: float | None = Field(default=None, ge=0.0)


class StrategyConfigUpdateRequest(BaseModel):
    currency: str = Field(default="USD", pattern="^(USD|EUR|GBP|INR)$")
    max_discount_pct: float = Field(default=15.0, ge=0.0, le=80.0)
    default_contact_cost: float = Field(default=12.0, ge=0.0, le=5000.0)
    max_intervention_cost: float = Field(default=75.0, ge=0.0, le=10000.0)
    retention_budget: float = Field(default=15000.0, ge=0.0)
    campaign_duration_days: int = Field(default=30, ge=1, le=365)
    assumed_effectiveness_pct: float = Field(default=20.0, ge=0.0, le=100.0)
    offer_costs: dict[str, float] = Field(default_factory=dict)
