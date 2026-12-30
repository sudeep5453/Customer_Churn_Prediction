"""Zero-leakage preprocessing and enhanced feature engineering pipelines for ChurnInsight AI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml.config import DATASET_SPECS, PROCESSED_DATA_DIR

YES_NO_MAP = {
    "yes": "Yes", "y": "Yes", "true": "Yes", "1": "Yes", "1.0": "Yes",
    "no": "No", "n": "No", "false": "No", "0": "No", "0.0": "No",
}

TARGET_MAP = {
    "1": 1, "1.0": 1, "true": 1, "yes": 1, "churn": 1,
    "0": 0, "0.0": 0, "false": 0, "no": 0, "stay": 0, "not churn": 0,
}

TELECOM_DERIVED_NUMERIC = [
    "total_call_minutes",
    "total_call_calls",
    "total_call_charge",
    "avg_call_duration",
    "intl_usage_ratio",
    "day_usage_ratio",
    "eve_usage_ratio",
    "night_usage_ratio",
    "service_calls_per_account_month",
    "high_service_calls_flag",
    "intl_plan_x_intl_mins",
]

TELECOM_DERIVED_CATEGORICAL = ["account_length_group"]

IBM_DERIVED_NUMERIC = [
    "total_charges_was_blank",
    "num_subscribed_services",
    "avg_historical_monthly_billing",
    "monthly_charge_per_service",
    "charge_delta_vs_avg",
    "has_internet_no_support",
    "has_internet_no_security",
    "is_fiber_month_to_month",
    "has_streaming_bundle",
    "has_autopay_billing",
]

IBM_DERIVED_CATEGORICAL = ["tenure_group", "contract_commitment_tier"]

IBM_SERVICE_COLS = [
    "phone_service",
    "multiple_lines",
    "online_security",
    "online_backup",
    "device_protection",
    "tech_support",
    "streaming_tv",
    "streaming_movies",
]


def normalize_target(series: pd.Series) -> pd.Series:
    cleaned = series.astype(str).str.strip().str.lower().str.rstrip(".")
    mapped = cleaned.map(TARGET_MAP)
    if mapped.isna().any():
        bad = sorted(cleaned[mapped.isna()].unique().tolist())[:10]
        raise ValueError(f"Unrecognized target labels: {bad}")
    return mapped.astype(int)


def _normalize_yes_no_series(series: pd.Series) -> pd.Series:
    def _conv(val: Any) -> Any:
        if pd.isna(val):
            return np.nan
        s = str(val).strip()
        if s == "":
            return np.nan
        return YES_NO_MAP.get(s.lower(), s)

    return series.map(_conv)


def normalize_dataframe(df: pd.DataFrame, dataset_id: str, require_target: bool = True) -> pd.DataFrame:
    spec = DATASET_SPECS[dataset_id]
    aliases = spec["raw_column_aliases"]

    rename_map: dict[str, str] = {}
    for col in df.columns:
        raw_key = str(col).strip().lower()
        norm_key = raw_key.replace("-", "_").replace(".", "").replace("?", "")
        if raw_key in aliases:
            rename_map[col] = aliases[raw_key]
        elif norm_key in aliases:
            rename_map[col] = aliases[norm_key]
        else:
            rename_map[col] = norm_key.replace(" ", "_")

    out = df.rename(columns=rename_map).copy()

    for col in out.columns:
        if out[col].dtype == object or str(out[col].dtype) == "string":
            out[col] = out[col].apply(lambda v: v.strip() if isinstance(v, str) else v)

    for col in spec["numeric_features"]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    if dataset_id == "telecom":
        for yn_col in ("international_plan", "voice_mail_plan"):
            if yn_col in out.columns:
                out[yn_col] = _normalize_yes_no_series(out[yn_col])
        if "area_code" in out.columns:
            out["area_code"] = (
                out["area_code"]
                .apply(lambda v: np.nan if pd.isna(v) else str(v).replace(".0", "").strip())
            )
        if "state" in out.columns:
            out["state"] = out["state"].apply(lambda v: np.nan if pd.isna(v) else str(v).strip().upper())
        if "customer_id" not in out.columns:
            out.insert(0, "customer_id", [f"TEL-{idx + 1:05d}" for idx in range(len(out))])
        else:
            out["customer_id"] = out["customer_id"].astype(str)

    elif dataset_id == "ibm_telco":
        if "senior_citizen" in out.columns:
            def _map_senior(v: Any) -> Any:
                if pd.isna(v):
                    return np.nan
                s = str(v).strip().lower()
                if s in ("1", "1.0", "yes", "true"):
                    return "Yes"
                if s in ("0", "0.0", "no", "false"):
                    return "No"
                return str(v).strip()

            out["senior_citizen"] = out["senior_citizen"].map(_map_senior)
        for col in ("partner", "dependents", "phone_service", "paperless_billing"):
            if col in out.columns:
                out[col] = _normalize_yes_no_series(out[col])
        if "gender" in out.columns:
            out["gender"] = out["gender"].apply(lambda v: np.nan if pd.isna(v) else str(v).strip().title())
        if "customer_id" not in out.columns:
            out.insert(0, "customer_id", [f"IBM-{idx + 1:05d}" for idx in range(len(out))])
        else:
            out["customer_id"] = out["customer_id"].astype(str)

    if require_target and spec["target_col"] in out.columns:
        out[spec["target_col"]] = normalize_target(out[spec["target_col"]])

    return out


class ChurnFeatureEngineer(BaseEstimator, TransformerMixin):
    """Row-wise, leak-free domain feature engineering transformer."""

    def __init__(self, dataset_id: str = "telecom", include_engineered: bool = True):
        self.dataset_id = dataset_id
        self.include_engineered = include_engineered

    def fit(self, X: pd.DataFrame, y: Any = None) -> "ChurnFeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        if not self.include_engineered:
            return df

        if self.dataset_id == "telecom":
            day_m = pd.to_numeric(df.get("total_day_minutes", 0.0), errors="coerce").fillna(0.0)
            eve_m = pd.to_numeric(df.get("total_eve_minutes", 0.0), errors="coerce").fillna(0.0)
            night_m = pd.to_numeric(df.get("total_night_minutes", 0.0), errors="coerce").fillna(0.0)
            intl_m = pd.to_numeric(df.get("total_intl_minutes", 0.0), errors="coerce").fillna(0.0)

            day_c = pd.to_numeric(df.get("total_day_calls", 0.0), errors="coerce").fillna(0.0)
            eve_c = pd.to_numeric(df.get("total_eve_calls", 0.0), errors="coerce").fillna(0.0)
            night_c = pd.to_numeric(df.get("total_night_calls", 0.0), errors="coerce").fillna(0.0)
            intl_c = pd.to_numeric(df.get("total_intl_calls", 0.0), errors="coerce").fillna(0.0)

            day_ch = pd.to_numeric(df.get("total_day_charge", 0.0), errors="coerce").fillna(0.0)
            eve_ch = pd.to_numeric(df.get("total_eve_charge", 0.0), errors="coerce").fillna(0.0)
            night_ch = pd.to_numeric(df.get("total_night_charge", 0.0), errors="coerce").fillna(0.0)
            intl_ch = pd.to_numeric(df.get("total_intl_charge", 0.0), errors="coerce").fillna(0.0)

            acct_len = pd.to_numeric(df.get("account_length", 1.0), errors="coerce").fillna(1.0)
            cs_calls = pd.to_numeric(df.get("customer_service_calls", 0.0), errors="coerce").fillna(0.0)

            total_mins = day_m + eve_m + night_m + intl_m
            total_calls = day_c + eve_c + night_c + intl_c
            total_charge = day_ch + eve_ch + night_ch + intl_ch

            df["total_call_minutes"] = total_mins
            df["total_call_calls"] = total_calls
            df["total_call_charge"] = total_charge
            df["avg_call_duration"] = np.where(total_calls > 0, total_mins / np.maximum(total_calls, 1.0), 0.0)
            df["intl_usage_ratio"] = np.where(total_mins > 0, intl_m / np.maximum(total_mins, 1e-6), 0.0)
            df["day_usage_ratio"] = np.where(total_mins > 0, day_m / np.maximum(total_mins, 1e-6), 0.0)
            df["eve_usage_ratio"] = np.where(total_mins > 0, eve_m / np.maximum(total_mins, 1e-6), 0.0)
            df["night_usage_ratio"] = np.where(total_mins > 0, night_m / np.maximum(total_mins, 1e-6), 0.0)
            df["service_calls_per_account_month"] = cs_calls / np.maximum(acct_len / 30.0, 1.0)
            df["high_service_calls_flag"] = (cs_calls >= 4).astype(float)

            intl_plan_yes = df.get("international_plan", pd.Series("No", index=df.index)).astype(str).str.lower().isin(["yes", "1", "true"]).astype(float)
            df["intl_plan_x_intl_mins"] = intl_plan_yes * intl_m
            df["account_length_group"] = pd.cut(
                acct_len,
                bins=[-np.inf, 60, 120, 180, np.inf],
                labels=["0-60d", "61-120d", "121-180d", "180d+"],
            ).astype(str)

        elif self.dataset_id == "ibm_telco":
            tenure = pd.to_numeric(df.get("tenure", 0.0), errors="coerce").fillna(0.0)
            monthly = pd.to_numeric(df.get("monthly_charges", 0.0), errors="coerce").fillna(0.0)
            raw_total = pd.to_numeric(df.get("total_charges", np.nan), errors="coerce")

            was_blank = raw_total.isna().astype(float)
            total_filled = raw_total.copy()
            zero_tenure_mask = total_filled.isna() & (tenure <= 0)
            total_filled.loc[zero_tenure_mask] = 0.0
            df["total_charges"] = total_filled
            df["total_charges_was_blank"] = was_blank

            service_count = pd.Series(0.0, index=df.index)
            for col in IBM_SERVICE_COLS:
                if col in df.columns:
                    service_count += df[col].astype(str).str.strip().str.lower().eq("yes").astype(float)
            if "internet_service" in df.columns:
                service_count += (~df["internet_service"].astype(str).str.strip().str.lower().isin(["no", "nan", ""])).astype(float)
            df["num_subscribed_services"] = service_count

            safe_total = total_filled.fillna(0.0)
            avg_hist = np.where(tenure > 0, safe_total / np.maximum(tenure, 1.0), monthly)
            df["avg_historical_monthly_billing"] = avg_hist
            df["monthly_charge_per_service"] = monthly / np.maximum(service_count, 1.0)
            df["charge_delta_vs_avg"] = monthly - avg_hist

            inet_has = df.get("internet_service", pd.Series("No", index=df.index)).astype(str).str.strip().str.lower() != "no"
            no_support = df.get("tech_support", pd.Series("No", index=df.index)).astype(str).str.strip().str.lower() == "no"
            no_security = df.get("online_security", pd.Series("No", index=df.index)).astype(str).str.strip().str.lower() == "no"
            df["has_internet_no_support"] = (inet_has & no_support).astype(float)
            df["has_internet_no_security"] = (inet_has & no_security).astype(float)

            is_fiber = df.get("internet_service", pd.Series("", index=df.index)).astype(str).str.strip().str.lower() == "fiber optic"
            is_mtm = df.get("contract", pd.Series("", index=df.index)).astype(str).str.strip().str.lower() == "month-to-month"
            df["is_fiber_month_to_month"] = (is_fiber & is_mtm).astype(float)

            tv = df.get("streaming_tv", pd.Series("", index=df.index)).astype(str).str.strip().str.lower() == "yes"
            mv = df.get("streaming_movies", pd.Series("", index=df.index)).astype(str).str.strip().str.lower() == "yes"
            df["has_streaming_bundle"] = (tv & mv).astype(float)

            pay = df.get("payment_method", pd.Series("", index=df.index)).astype(str).str.strip().str.lower()
            df["has_autopay_billing"] = pay.str.contains("automatic", na=False).astype(float)

            df["tenure_group"] = pd.cut(
                tenure,
                bins=[-np.inf, 12, 24, 48, np.inf],
                labels=["0-12m", "13-24m", "25-48m", "49-72m"],
            ).astype(str)

            def _tier(c: Any) -> str:
                s = str(c or "").strip().lower()
                if "two year" in s:
                    return "Multi-Year"
                if "one year" in s:
                    return "Annual"
                return "Short-Term"

            df["contract_commitment_tier"] = df.get("contract", pd.Series("Month-to-month", index=df.index)).map(_tier)

        return df


def get_feature_columns(
    dataset_id: str,
    include_sensitive: bool = False,
    include_engineered: bool = True,
    drop_redundant_charges: bool = False,
    drop_high_cardinality_geo: bool = False,
) -> dict[str, list[str]]:
    spec = DATASET_SPECS[dataset_id]
    sensitive = set(spec["sensitive_cols"])

    base_numeric = list(spec["numeric_features"])
    base_categorical = [
        c for c in spec["categorical_features"]
        if include_sensitive or c not in sensitive
    ]

    if dataset_id == "telecom":
        if drop_redundant_charges:
            charge_cols = {"total_day_charge", "total_eve_charge", "total_night_charge", "total_intl_charge"}
            base_numeric = [c for c in base_numeric if c not in charge_cols]
        if drop_high_cardinality_geo:
            base_categorical = [c for c in base_categorical if c not in {"state", "area_code"}]

    eng_numeric: list[str] = []
    eng_categorical: list[str] = []
    if include_engineered:
        if dataset_id == "telecom":
            eng_numeric = [
                c for c in TELECOM_DERIVED_NUMERIC
                if not (drop_redundant_charges and c == "total_call_charge")
            ]
            eng_categorical = list(TELECOM_DERIVED_CATEGORICAL)
        elif dataset_id == "ibm_telco":
            eng_numeric = list(IBM_DERIVED_NUMERIC)
            eng_categorical = list(IBM_DERIVED_CATEGORICAL)

    raw_input_cols = list(spec["numeric_features"]) + [
        c for c in spec["categorical_features"]
        if include_sensitive or c not in sensitive
    ]
    if dataset_id == "telecom" and drop_high_cardinality_geo:
        raw_input_cols = [c for c in raw_input_cols if c not in {"state", "area_code"}]
    if dataset_id == "telecom" and drop_redundant_charges:
        raw_input_cols = [
            c for c in raw_input_cols
            if c not in {"total_day_charge", "total_eve_charge", "total_night_charge", "total_intl_charge"}
        ]

    return {
        "raw_input_columns": raw_input_cols,
        "numeric_columns": base_numeric + eng_numeric,
        "categorical_columns": base_categorical + eng_categorical,
        "sensitive_excluded": [c for c in spec["sensitive_cols"] if not include_sensitive],
        "engineered_columns": eng_numeric + eng_categorical,
    }


def build_preprocessor(
    dataset_id: str,
    include_sensitive: bool = False,
    include_engineered: bool = True,
    drop_redundant_charges: bool = False,
    drop_high_cardinality_geo: bool = False,
    scale_numeric: bool = True,
) -> Pipeline:
    col_info = get_feature_columns(
        dataset_id=dataset_id,
        include_sensitive=include_sensitive,
        include_engineered=include_engineered,
        drop_redundant_charges=drop_redundant_charges,
        drop_high_cardinality_geo=drop_high_cardinality_geo,
    )
    num_cols = col_info["numeric_columns"]
    cat_cols = col_info["categorical_columns"]

    num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    num_pipeline = Pipeline(steps=num_steps)

    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    transformer = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, num_cols),
            ("cat", cat_pipeline, cat_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return Pipeline(
        steps=[
            (
                "feature_engineer",
                ChurnFeatureEngineer(dataset_id=dataset_id, include_engineered=include_engineered),
            ),
            ("column_transformer", transformer),
        ]
    )


def get_output_feature_names(preprocessor: Pipeline) -> list[str]:
    ct: ColumnTransformer = preprocessor.named_steps["column_transformer"]
    return [str(n) for n in ct.get_feature_names_out().tolist()]


def load_processed_dataset(dataset_id: str) -> pd.DataFrame:
    spec = DATASET_SPECS[dataset_id]
    path: Path = PROCESSED_DATA_DIR / spec["processed_filename"]
    if not path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found: {path}. Run `python scripts/prepare_dataset.py --dataset {dataset_id}` first."
        )
    df = pd.read_csv(path)
    if "area_code" in df.columns:
        df["area_code"] = df["area_code"].astype(str).str.replace(".0", "", regex=False)
    if "customer_id" in df.columns:
        df["customer_id"] = df["customer_id"].astype(str)
    return df
