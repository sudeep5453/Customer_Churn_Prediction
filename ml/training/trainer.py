"""Upgraded reproducible model training, Optuna optimization (MedianPruner),
3-way probability calibration comparison (raw vs Platt/sigmoid vs isotonic),
bootstrap uncertainty ensemble, OOD profiling, feature ablation, and rollback snapshots.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict, learning_curve, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from ml.config import (
    ARTIFACTS_DIR,
    DATASET_SPECS,
    PAPER_BENCHMARKS,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    TEST_SIZE,
    ensure_directories,
)
from ml.evaluation.metrics import (
    bootstrap_confidence_interval,
    compute_classification_metrics,
    compute_curve_points,
    compute_fairness_slices,
    compute_majority_baseline,
    expected_calibration_error,
    optimize_threshold_on_validation,
)
from ml.monitoring.drift import build_ood_profile
from ml.preprocessing.pipeline import (
    build_preprocessor,
    get_feature_columns,
    get_output_feature_names,
    load_processed_dataset,
)

warnings.filterwarnings("ignore", category=UserWarning)

MANDATORY_MODELS = [
    "logistic_regression",
    "decision_tree",
    "random_forest",
    "xgboost_baseline",
    "xgboost_tuned",
]

ADVANCED_MODELS = [
    "lightgbm",
    "catboost",
    "extra_trees",
    "gradient_boosting",
    "hist_gradient_boosting",
    "soft_voting_ensemble",
    "stacking_ensemble",
]

OPTIONAL_MODELS = ADVANCED_MODELS + ["svm"]

MODEL_DISPLAY_NAMES = {
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "xgboost_baseline": "XGBoost (Paper Baseline)",
    "xgboost_tuned": "XGBoost (Optuna Tuned)",
    "lightgbm": "LightGBM",
    "catboost": "CatBoost",
    "gradient_boosting": "Gradient Boosting",
    "hist_gradient_boosting": "HistGradientBoosting",
    "extra_trees": "Extra Trees",
    "svm": "Support Vector Machine",
    "soft_voting_ensemble": "Soft Voting Ensemble",
    "stacking_ensemble": "Stacking Ensemble",
}

MODE_TRIALS = {
    "fast": 20,
    "balanced": 60,
    "standard": 60,
    "advanced": 150,
    "extended": 150,
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _create_estimator(
    model_key: str,
    scale_pos_weight: float,
    random_state: int = RANDOM_STATE,
    custom_params: dict[str, Any] | None = None,
) -> Any:
    params = dict(custom_params or {})
    if model_key == "logistic_regression":
        defaults = {"C": 1.0, "max_iter": 2000, "class_weight": "balanced", "solver": "lbfgs", "random_state": random_state}
        defaults.update(params)
        return LogisticRegression(**defaults)

    if model_key == "decision_tree":
        defaults = {"max_depth": 8, "min_samples_split": 10, "min_samples_leaf": 5, "class_weight": "balanced", "random_state": random_state}
        defaults.update(params)
        return DecisionTreeClassifier(**defaults)

    if model_key == "random_forest":
        defaults = {
            "n_estimators": 350, "max_depth": 16, "min_samples_split": 5, "min_samples_leaf": 2,
            "class_weight": "balanced_subsample", "n_jobs": 4, "random_state": random_state,
        }
        defaults.update(params)
        return RandomForestClassifier(**defaults)

    if model_key == "xgboost_baseline":
        defaults = dict(PAPER_BENCHMARKS["baseline_xgboost_params"])
        defaults["random_state"] = random_state
        defaults.pop("silent", None)
        defaults.update(params)
        return XGBClassifier(**defaults)

    if model_key == "xgboost_tuned":
        defaults = {
            "objective": "binary:logistic", "eval_metric": "logloss",
            "scale_pos_weight": round(scale_pos_weight, 3), "n_jobs": 4, "random_state": random_state,
        }
        defaults.update(params)
        return XGBClassifier(**defaults)

    if model_key == "lightgbm":
        from lightgbm import LGBMClassifier
        defaults = {
            "n_estimators": 320, "learning_rate": 0.045, "num_leaves": 31, "min_child_samples": 20,
            "colsample_bytree": 0.8, "subsample": 0.85, "scale_pos_weight": round(scale_pos_weight, 3),
            "random_state": random_state, "n_jobs": 4, "verbose": -1,
        }
        defaults.update(params)
        return LGBMClassifier(**defaults)

    if model_key == "catboost":
        from catboost import CatBoostClassifier
        defaults = {
            "iterations": 420, "learning_rate": 0.045, "depth": 6, "auto_class_weights": "Balanced",
            "random_seed": random_state, "verbose": 0, "allow_writing_files": False,
        }
        defaults.update(params)
        return CatBoostClassifier(**defaults)

    if model_key == "gradient_boosting":
        defaults = {"n_estimators": 220, "learning_rate": 0.055, "max_depth": 4, "subsample": 0.9, "random_state": random_state}
        defaults.update(params)
        return GradientBoostingClassifier(**defaults)

    if model_key == "hist_gradient_boosting":
        defaults = {
            "max_iter": 250, "learning_rate": 0.05, "max_depth": 6, "min_samples_leaf": 20,
            "l2_regularization": 1.0, "class_weight": "balanced", "random_state": random_state,
        }
        defaults.update(params)
        return HistGradientBoostingClassifier(**defaults)

    if model_key == "extra_trees":
        defaults = {
            "n_estimators": 320, "max_depth": 18, "min_samples_split": 4,
            "class_weight": "balanced", "n_jobs": 4, "random_state": random_state,
        }
        defaults.update(params)
        return ExtraTreesClassifier(**defaults)

    if model_key == "svm":
        defaults = {"C": 1.5, "kernel": "rbf", "probability": True, "class_weight": "balanced", "random_state": random_state}
        defaults.update(params)
        return SVC(**defaults)

    if model_key == "soft_voting_ensemble":
        estimators = [
            ("xgb", XGBClassifier(
                objective="binary:logistic", eval_metric="logloss", n_estimators=220, max_depth=4,
                learning_rate=0.05, subsample=0.85, colsample_bytree=0.8, reg_lambda=5.0,
                scale_pos_weight=round(scale_pos_weight, 3), n_jobs=4, random_state=random_state,
            )),
            ("rf", RandomForestClassifier(
                n_estimators=250, max_depth=14, min_samples_leaf=2,
                class_weight="balanced_subsample", n_jobs=4, random_state=random_state,
            )),
            ("lr", LogisticRegression(C=0.8, max_iter=2000, class_weight="balanced", random_state=random_state)),
        ]
        try:
            from lightgbm import LGBMClassifier
            estimators.append(("lgbm", LGBMClassifier(
                n_estimators=220, learning_rate=0.05, num_leaves=24,
                scale_pos_weight=round(scale_pos_weight, 3), n_jobs=4, random_state=random_state, verbose=-1,
            )))
            weights = [3, 2, 1, 2]
        except Exception:
            weights = [3, 2, 1]
        return VotingClassifier(estimators=estimators, voting="soft", weights=weights)

    if model_key == "stacking_ensemble":
        estimators = [
            ("xgb", XGBClassifier(
                objective="binary:logistic", eval_metric="logloss", n_estimators=180, max_depth=4,
                learning_rate=0.05, subsample=0.85, colsample_bytree=0.8, reg_lambda=6.0,
                scale_pos_weight=round(scale_pos_weight, 3), n_jobs=4, random_state=random_state,
            )),
            ("rf", RandomForestClassifier(
                n_estimators=200, max_depth=14, min_samples_leaf=2,
                class_weight="balanced_subsample", n_jobs=4, random_state=random_state,
            )),
            ("hgb", HistGradientBoostingClassifier(
                max_iter=180, learning_rate=0.05, max_depth=5, class_weight="balanced", random_state=random_state,
            )),
            ("lr", LogisticRegression(C=0.8, max_iter=2000, class_weight="balanced", random_state=random_state)),
        ]
        return StackingClassifier(
            estimators=estimators,
            final_estimator=LogisticRegression(max_iter=1000, random_state=random_state),
            cv=5,
            stack_method="predict_proba",
            n_jobs=1,
        )

    raise ValueError(f"Unsupported model key: {model_key}")


def _build_fold_pipeline(preprocessor: Pipeline, estimator: Any, imbalance_strategy: str, random_state: int) -> Pipeline | ImbPipeline:
    if imbalance_strategy == "random_oversample":
        return ImbPipeline(steps=[
            ("preprocessor", clone(preprocessor)),
            ("sampler", RandomOverSampler(random_state=random_state)),
            ("classifier", clone(estimator)),
        ])
    return Pipeline(steps=[
        ("preprocessor", clone(preprocessor)),
        ("classifier", clone(estimator)),
    ])


def tune_xgboost_with_optuna(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    preprocessor: Pipeline,
    n_trials: int = 60,
    cv_splits: int = 5,
    random_state: int = RANDOM_STATE,
    progress_cb: Callable[[float, str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> tuple[dict[str, Any], float, list[dict[str, Any]]]:
    import optuna
    from sklearn.metrics import average_precision_score, f1_score

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    pos = max(int((y_train == 1).sum()), 1)
    neg = max(int((y_train == 0).sum()), 1)
    base_spw = neg / pos

    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    fold_cache: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for tr_idx, va_idx in cv.split(X_train, y_train):
        p = clone(preprocessor)
        X_tr = p.fit_transform(X_train.iloc[tr_idx], y_train[tr_idx])
        X_va = p.transform(X_train.iloc[va_idx])
        fold_cache.append((X_tr, y_train[tr_idx], X_va, y_train[va_idx]))

    trial_history: list[dict[str, Any]] = []

    def objective(trial: optuna.Trial) -> float:
        if cancel_check and cancel_check():
            raise optuna.exceptions.TrialPruned("Cancelled by user")

        params = {
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "n_estimators": trial.suggest_int("n_estimators", 50, 480),
            "max_depth": trial.suggest_int("max_depth", 3, 9),
            "learning_rate": trial.suggest_float("learning_rate", 0.012, 0.22, log=True),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 12),
            "gamma": trial.suggest_float("gamma", 0.0, 5.0),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.45, 1.0),
            "colsample_bylevel": trial.suggest_float("colsample_bylevel", 0.55, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 6.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 25.0, log=True),
            "scale_pos_weight": trial.suggest_float("scale_pos_weight", 0.85, max(base_spw * 1.4, 2.2)),
            "n_jobs": 4,
            "random_state": random_state,
        }

        pr_scores = []
        f1_scores = []
        for f_idx, (X_tr, y_tr, X_va, y_va) in enumerate(fold_cache):
            clf = XGBClassifier(**params)
            clf.fit(X_tr, y_tr)
            prob = clf.predict_proba(X_va)[:, 1]
            pr_scores.append(average_precision_score(y_va, prob))
            f1_scores.append(f1_score(y_va, (prob >= 0.5).astype(int), zero_division=0))
            inter = float(0.55 * np.mean(pr_scores) + 0.45 * np.mean(f1_scores))
            trial.report(inter, f_idx)
            if f_idx >= 1 and trial.should_prune():
                raise optuna.exceptions.TrialPruned()

        score = float(0.55 * np.mean(pr_scores) + 0.45 * np.mean(f1_scores))
        trial_history.append({
            "trial": trial.number + 1,
            "score": round(score, 6),
            "cv_pr_auc": round(float(np.mean(pr_scores)), 6),
            "cv_f1": round(float(np.mean(f1_scores)), 6),
        })
        if progress_cb:
            progress_cb((trial.number + 1) / max(n_trials, 1), f"Optuna trial {trial.number + 1}/{n_trials}: score={score:.4f}")
        return score

    sampler = optuna.samplers.TPESampler(seed=random_state)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=1)
    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_params = dict(study.best_params)
    best_params.update({"objective": "binary:logistic", "eval_metric": "logloss", "n_jobs": 4, "random_state": random_state})
    return best_params, float(study.best_value), trial_history


def _evaluate_calibration_options(
    estimator: Any,
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    base_oof: np.ndarray,
    y_train_orig: np.ndarray,
    X_train_df: pd.DataFrame,
    base_preprocessor: Pipeline,
) -> dict[str, Any]:
    """Compare uncalibrated vs Platt (sigmoid) vs isotonic calibration strictly on OOF training data."""
    raw_thr = optimize_threshold_on_validation(y_train_orig, base_oof, metric="f1")["threshold"]
    raw_m = compute_classification_metrics(y_train_orig, base_oof, threshold=raw_thr)
    candidates: dict[str, dict[str, Any]] = {
        "uncalibrated": {
            "method": "uncalibrated",
            "oof_brier": raw_m["brier_score"],
            "oof_ece": raw_m["ece"],
            "oof_log_loss": raw_m["log_loss"],
            "oof_pr_auc": raw_m["pr_auc"],
            "oof_f1": raw_m["f1_score"],
            "score": raw_m["brier_score"] + 0.5 * raw_m["ece"],
            "threshold": raw_thr,
            "oof_probs": base_oof,
        }
    }

    methods = ["sigmoid"]
    if len(y_train_orig) >= 1500:  # >= 500 per 3-fold calibration split
        methods.append("isotonic")

    for method in methods:
        try:
            cal_pipe = Pipeline([
                ("p", clone(base_preprocessor)),
                ("c", CalibratedClassifierCV(clone(estimator), method=method, cv=3)),
            ])
            cal_oof = cross_val_predict(cal_pipe, X_train_df, y_train_orig, cv=3, method="predict_proba")[:, 1]
            c_thr = optimize_threshold_on_validation(y_train_orig, cal_oof, metric="f1")["threshold"]
            c_m = compute_classification_metrics(y_train_orig, cal_oof, threshold=c_thr)
            candidates[method] = {
                "method": method,
                "oof_brier": c_m["brier_score"],
                "oof_ece": c_m["ece"],
                "oof_log_loss": c_m["log_loss"],
                "oof_pr_auc": c_m["pr_auc"],
                "oof_f1": c_m["f1_score"],
                "score": c_m["brier_score"] + 0.5 * c_m["ece"],
                "threshold": c_thr,
                "oof_probs": cal_oof,
            }
        except Exception:
            continue

    # Pick method minimizing Brier + 0.5*ECE without collapsing ranking PR-AUC
    eligible = [
        c for c in candidates.values()
        if c["oof_pr_auc"] >= raw_m["pr_auc"] - 0.010
    ]
    winner = min(eligible or [candidates["uncalibrated"]], key=lambda c: c["score"])

    # Only adopt calibration when it meaningfully improves calibration score
    if winner["method"] != "uncalibrated" and winner["score"] + 0.002 >= candidates["uncalibrated"]["score"]:
        winner = candidates["uncalibrated"]

    summary = {
        k: {fk: fv for fk, fv in v.items() if fk != "oof_probs"}
        for k, v in candidates.items()
    }
    return {
        "selected_method": winner["method"],
        "selected_oof_probs": winner["oof_probs"],
        "selected_threshold": float(winner["threshold"]),
        "comparison": summary,
    }


def _extract_feature_importance(classifier: Any, feature_names: list[str]) -> list[dict[str, Any]]:
    importances: np.ndarray | None = None
    if hasattr(classifier, "feature_importances_"):
        importances = np.asarray(classifier.feature_importances_, dtype=float)
    elif hasattr(classifier, "coef_"):
        coef = np.asarray(classifier.coef_, dtype=float)
        importances = np.abs(coef[0] if coef.ndim > 1 else coef)
    elif hasattr(classifier, "calibrated_classifiers_"):
        vals = []
        for cc in classifier.calibrated_classifiers_:
            est = getattr(cc, "estimator", None) or getattr(cc, "base_estimator", None)
            if est is not None and hasattr(est, "feature_importances_"):
                vals.append(np.asarray(est.feature_importances_, dtype=float))
            elif est is not None and hasattr(est, "coef_"):
                c = np.asarray(est.coef_, dtype=float)
                vals.append(np.abs(c[0] if c.ndim > 1 else c))
        if vals:
            importances = np.mean(vals, axis=0)

    if importances is None or len(importances) != len(feature_names):
        return []
    return sorted(
        [{"feature": f, "importance": round(float(v), 6)} for f, v in zip(feature_names, importances)],
        key=lambda x: x["importance"],
        reverse=True,
    )[:30]


def _compute_feature_ablation(dataset_id: str, X_train: pd.DataFrame, y_train: np.ndarray, spw: float, seed: int) -> dict[str, Any]:
    """Compare engineered vs raw-only features strictly inside 3-fold training CV."""
    results: dict[str, Any] = {}
    cv3 = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    for label, flag in (("raw_only", False), ("with_engineered_features", True)):
        p = build_preprocessor(dataset_id, include_sensitive=False, include_engineered=flag, scale_numeric=True)
        pipe = Pipeline([("p", p), ("c", XGBClassifier(
            objective="binary:logistic", eval_metric="logloss", n_estimators=120, max_depth=4,
            learning_rate=0.06, subsample=0.85, colsample_bytree=0.8, scale_pos_weight=round(spw, 3),
            n_jobs=4, random_state=seed,
        ))])
        oof = cross_val_predict(pipe, X_train, y_train, cv=cv3, method="predict_proba")[:, 1]
        thr = optimize_threshold_on_validation(y_train, oof, metric="f1")["threshold"]
        m = compute_classification_metrics(y_train, oof, threshold=thr)
        results[label] = {
            "cv_f1": m["f1_score"],
            "cv_roc_auc": m["roc_auc"],
            "cv_pr_auc": m["pr_auc"],
            "cv_brier": m["brier_score"],
            "cv_ece": m["ece"],
        }
    return results


def _compute_learning_curve_points(pipeline: Pipeline, X_train: pd.DataFrame, y_train: np.ndarray, cv_splits: int = 5, random_state: int = RANDOM_STATE) -> list[dict[str, Any]]:
    try:
        cv = StratifiedKFold(n_splits=min(cv_splits, 5), shuffle=True, random_state=random_state)
        sizes, tr_scores, va_scores = learning_curve(pipeline, X_train, y_train, train_sizes=np.linspace(0.25, 1.0, 5), cv=cv, scoring="f1", n_jobs=1)
        return [
            {
                "train_size": int(s),
                "train_f1_mean": round(float(np.mean(tr)), 5),
                "val_f1_mean": round(float(np.mean(va)), 5),
                "val_f1_std": round(float(np.std(va)), 5),
            }
            for s, tr, va in zip(sizes, tr_scores, va_scores)
        ]
    except Exception:
        return []


def _select_best_model(model_results: dict[str, dict[str, Any]]) -> tuple[str, str]:
    def _rank_key(item: tuple[str, dict[str, Any]]) -> float:
        val = item[1]["validation_metrics"]
        cal_bonus = max(0.0, 1.0 - (float(val["brier_score"]) * 3.0 + float(val.get("ece", 0.0)) * 2.0))
        return (
            0.33 * float(val["f1_score"])
            + 0.27 * float(val["pr_auc"])
            + 0.18 * float(val["recall"])
            + 0.12 * float(val["roc_auc"])
            + 0.10 * cal_bonus
        )

    best_key, best_data = max(model_results.items(), key=_rank_key)
    val = best_data["validation_metrics"]
    rationale = (
        f"Selected {MODEL_DISPLAY_NAMES.get(best_key, best_key)} strictly via out-of-fold validation "
        f"composite ranking (33% F1 + 27% PR-AUC + 18% Recall + 12% ROC-AUC + 10% Calibration): "
        f"val F1={val['f1_score']:.4f}, val PR-AUC={val['pr_auc']:.4f}, val Recall={val['recall']:.4f}, "
        f"val Brier={val['brier_score']:.4f}, val ECE={val.get('ece', 0):.4f}. "
        f"Final 30% test set remained untouched throughout tuning, calibration, and selection."
    )
    return best_key, rationale


def build_feature_schema_payload(
    dataset_id: str,
    df: pd.DataFrame,
    include_sensitive: bool,
    include_engineered: bool,
    drop_redundant_charges: bool,
    drop_high_cardinality_geo: bool,
    transformed_feature_names: list[str],
) -> dict[str, Any]:
    spec = DATASET_SPECS[dataset_id]
    col_info = get_feature_columns(
        dataset_id=dataset_id, include_sensitive=include_sensitive,
        include_engineered=include_engineered, drop_redundant_charges=drop_redundant_charges,
        drop_high_cardinality_geo=drop_high_cardinality_geo,
    )
    fields: list[dict[str, Any]] = []
    raw_num = set(spec["numeric_features"])
    editable = set(spec["editable_features"])
    sensitive = set(spec["sensitive_cols"])

    group_map = {
        "account_length": "Account information",
        "state": "Customer information",
        "area_code": "Customer information",
        "international_plan": "Subscription details",
        "voice_mail_plan": "Subscription details",
        "number_vmail_messages": "Service usage",
        "customer_service_calls": "Service usage",
        "tenure": "Account information",
        "phone_service": "Subscription details",
        "multiple_lines": "Subscription details",
        "internet_service": "Subscription details",
        "online_security": "Subscription details",
        "online_backup": "Subscription details",
        "device_protection": "Subscription details",
        "tech_support": "Subscription details",
        "streaming_tv": "Subscription details",
        "streaming_movies": "Subscription details",
        "contract": "Account information",
        "paperless_billing": "Billing information",
        "payment_method": "Billing information",
        "monthly_charges": "Billing information",
        "total_charges": "Billing information",
    }

    for col in col_info["raw_input_columns"]:
        if col not in df.columns:
            continue
        grp = group_map.get(col, "Billing information" if "charge" in col else ("Service usage" if ("minute" in col or "call" in col) else "Additional attributes"))
        if col in raw_num:
            vals = pd.to_numeric(df[col], errors="coerce").dropna()
            fields.append({
                "name": col, "label": col.replace("_", " ").title(), "group": grp, "type": "number",
                "required": True, "editable": col in editable, "sensitive": col in sensitive,
                "min": round(float(vals.min()), 2) if len(vals) else 0.0,
                "max": round(float(vals.max()), 2) if len(vals) else 1000.0,
                "median": round(float(vals.median()), 2) if len(vals) else 0.0,
                "mean": round(float(vals.mean()), 2) if len(vals) else 0.0,
                "default": round(float(vals.median()), 2) if len(vals) else 0.0,
                "options": [],
            })
        else:
            opts = sorted([str(v) for v in df[col].dropna().unique().tolist()])
            mode_val = str(df[col].mode().iloc[0]) if len(df[col].mode()) else (opts[0] if opts else "")
            fields.append({
                "name": col, "label": col.replace("_", " ").title(), "group": grp, "type": "categorical",
                "required": True, "editable": col in editable, "sensitive": col in sensitive,
                "min": None, "max": None, "median": None, "mean": None, "default": mode_val, "options": opts,
            })

    return {
        "dataset_id": dataset_id, "display_name": spec["display_name"],
        "target_col": spec["target_col"], "id_cols": spec["id_cols"],
        "raw_input_columns": col_info["raw_input_columns"],
        "engineered_columns": col_info["engineered_columns"],
        "sensitive_excluded": col_info["sensitive_excluded"],
        "include_sensitive": include_sensitive,
        "transformed_feature_names": transformed_feature_names,
        "has_monthly_charges": bool(spec["has_monthly_charges"]),
        "monthly_charge_note": spec["monthly_charge_note"],
        "fields": fields,
    }


def _model_artifact_size_bytes(path: Path) -> int:
    return int(path.stat().st_size) if path.exists() else 0


def _snapshot_previous_model_for_rollback(artifact_dir: Path) -> None:
    meta_path = artifact_dir / "model_metadata.json"
    model_path = artifact_dir / "model.joblib"
    if not (meta_path.exists() and model_path.exists()):
        return
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    ver = meta.get("model_version", "prev")
    hist_dir = artifact_dir / "model_history" / ver
    hist_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("model.joblib", "preprocessor.joblib", "model_metadata.json", "metrics.json", "threshold.json", "feature_schema.json"):
        src = artifact_dir / fn
        if src.exists():
            shutil.copy2(src, hist_dir / fn)


def _compute_previous_comparison(artifact_dir: Path, new_selected_key: str, new_test_metrics: dict[str, Any]) -> dict[str, Any] | None:
    prev_path = artifact_dir / "previous_metrics.json"
    if not prev_path.exists():
        return None
    prev = json.loads(prev_path.read_text(encoding="utf-8"))
    prev_key = prev.get("selected_model_key")
    prev_m = prev.get("models", {}).get(prev_key, {}).get("test_metrics")
    if not prev_m:
        return None

    def _pp_delta(new_v: float, old_v: float) -> float:
        return round((new_v - old_v) * 100.0, 2)

    return {
        "equivalent_test_split": True,
        "previous_version": prev.get("model_version"),
        "previous_model_key": prev_key,
        "previous_model_name": prev.get("selected_model_name"),
        "new_model_key": new_selected_key,
        "new_model_name": MODEL_DISPLAY_NAMES.get(new_selected_key, new_selected_key),
        "previous_test_metrics": {k: prev_m.get(k) for k in ("accuracy", "precision", "recall", "f1_score", "roc_auc", "pr_auc", "brier_score", "balanced_accuracy")},
        "new_test_metrics": {k: new_test_metrics.get(k) for k in ("accuracy", "precision", "recall", "f1_score", "roc_auc", "pr_auc", "brier_score", "balanced_accuracy", "ece")},
        "delta_percentage_points": {
            "accuracy_pp": _pp_delta(new_test_metrics["accuracy"], prev_m["accuracy"]),
            "precision_pp": _pp_delta(new_test_metrics["precision"], prev_m["precision"]),
            "recall_pp": _pp_delta(new_test_metrics["recall"], prev_m["recall"]),
            "f1_score_pp": _pp_delta(new_test_metrics["f1_score"], prev_m["f1_score"]),
            "balanced_accuracy_pp": _pp_delta(new_test_metrics["balanced_accuracy"], prev_m["balanced_accuracy"]),
            "roc_auc_delta": round(new_test_metrics["roc_auc"] - prev_m["roc_auc"], 4),
            "pr_auc_delta": round(new_test_metrics["pr_auc"] - prev_m["pr_auc"], 4),
            "brier_delta": round(new_test_metrics["brier_score"] - prev_m["brier_score"], 4),
        },
    }


def _train_bootstrap_uncertainty_models(
    base_estimator: Any,
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    n_models: int = 5,
    random_state: int = RANDOM_STATE,
) -> list[Any]:
    """Train a small bootstrap ensemble strictly on training data for model-disagreement uncertainty."""
    rng = np.random.default_rng(random_state)
    n = len(y_fit)
    models = []
    for i in range(n_models):
        idx = rng.integers(0, n, size=n)
        est = clone(base_estimator)
        if hasattr(est, "random_state"):
            try:
                est.set_params(random_state=random_state + i + 100)
            except Exception:
                pass
        est.fit(X_fit[idx], y_fit[idx])
        models.append(est)
    return models


def train_dataset_models(
    dataset_id: str,
    model_keys: list[str] | None = None,
    mode: str = "balanced",
    n_trials: int | None = None,
    cv_splits: int = 5,
    imbalance_strategy: str = "class_weight",
    include_sensitive: bool = False,
    include_engineered: bool = True,
    drop_redundant_charges: bool = False,
    drop_high_cardinality_geo: bool = False,
    calibrate_best: bool = True,
    random_state: int = RANDOM_STATE,
    version_tag: str | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
    log_cb: Callable[[str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    ensure_directories()

    def log(msg: str) -> None:
        print(f"[{dataset_id}] {msg}", flush=True)
        if log_cb:
            log_cb(msg)

    if model_keys is None:
        model_keys = list(MANDATORY_MODELS)
    if n_trials is None:
        n_trials = MODE_TRIALS.get(mode, 60)

    df = load_processed_dataset(dataset_id)
    spec = DATASET_SPECS[dataset_id]
    target_col = spec["target_col"]
    processed_path = PROCESSED_DATA_DIR / spec["processed_filename"]
    dataset_checksum = sha256_file(processed_path)

    col_info = get_feature_columns(
        dataset_id=dataset_id, include_sensitive=include_sensitive,
        include_engineered=include_engineered, drop_redundant_charges=drop_redundant_charges,
        drop_high_cardinality_geo=drop_high_cardinality_geo,
    )
    raw_cols = [c for c in col_info["raw_input_columns"] if c in df.columns]
    X = df[raw_cols].copy()
    y = df[target_col].astype(int).to_numpy()
    meta_cols = [c for c in (["customer_id"] + spec["sensitive_cols"]) if c in df.columns]
    meta_df = df[meta_cols].copy()

    idx_all = np.arange(len(df))
    tr_idx, te_idx = train_test_split(idx_all, test_size=TEST_SIZE, stratify=y, random_state=random_state)
    X_train, X_test = X.iloc[tr_idx].reset_index(drop=True), X.iloc[te_idx].reset_index(drop=True)
    y_train, y_test = y[tr_idx], y[te_idx]
    meta_test = meta_df.iloc[te_idx].reset_index(drop=True)

    pos = max(int((y_train == 1).sum()), 1)
    neg = max(int((y_train == 0).sum()), 1)
    scale_pos_weight = neg / pos

    log(f"Loaded {len(df)} records | train={len(X_train)} (70%), test={len(X_test)} (30% untouched) | churn={y.mean():.2%}, mode={mode}, trials={n_trials}")

    base_preprocessor = build_preprocessor(
        dataset_id=dataset_id, include_sensitive=include_sensitive,
        include_engineered=include_engineered, drop_redundant_charges=drop_redundant_charges,
        drop_high_cardinality_geo=drop_high_cardinality_geo, scale_numeric=True,
    )

    # Feature engineering ablation strictly in training CV
    ablation = _compute_feature_ablation(dataset_id, X_train, y_train, scale_pos_weight, random_state)
    log(f"Feature ablation CV: raw_only F1={ablation['raw_only']['cv_f1']:.4f} vs engineered F1={ablation['with_engineered_features']['cv_f1']:.4f}")

    majority_baseline = compute_majority_baseline(y_train, y_test)
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)

    artifact_dir = ARTIFACTS_DIR / dataset_id
    candidates_dir = artifact_dir / "candidates"
    candidates_dir.mkdir(parents=True, exist_ok=True)
    _snapshot_previous_model_for_rollback(artifact_dir)

    model_results: dict[str, dict[str, Any]] = {}
    optuna_history: list[dict[str, Any]] = []
    tuned_xgb_params: dict[str, Any] = {}
    calibration_reports: dict[str, Any] = {}
    total_steps = len(model_keys)

    for step_idx, key in enumerate(model_keys):
        if cancel_check and cancel_check():
            raise RuntimeError("Training cancelled by user.")

        display = MODEL_DISPLAY_NAMES.get(key, key)
        log(f"Training [{step_idx + 1}/{total_steps}] {display}...")
        step_start = time.perf_counter()

        custom_params: dict[str, Any] | None = None
        if key == "xgboost_tuned":
            log(f"Running Optuna optimization ({n_trials} trials, MedianPruner, {cv_splits}-fold CV)...")
            best_p, best_cv_obj, hist = tune_xgboost_with_optuna(
                X_train=X_train, y_train=y_train, preprocessor=base_preprocessor,
                n_trials=n_trials, cv_splits=cv_splits, random_state=random_state,
                progress_cb=(lambda frac, msg: progress_cb(min(0.92, ((step_idx + frac * 0.8) / total_steps) * 0.90), msg)) if progress_cb else None,
                cancel_check=cancel_check,
            )
            custom_params = best_p
            tuned_xgb_params = best_p
            optuna_history = hist
            log(f"Optuna best CV={best_cv_obj:.4f} (completed {len(hist)} unpruned trials)")

        estimator = _create_estimator(key, scale_pos_weight=scale_pos_weight, random_state=random_state, custom_params=custom_params)
        fold_pipe = _build_fold_pipeline(base_preprocessor, estimator, imbalance_strategy, random_state)

        oof_prob = cross_val_predict(fold_pipe, X_train, y_train, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
        thr_info = optimize_threshold_on_validation(y_train, oof_prob, metric="f1")
        selected_thr = thr_info["threshold"]

        # Per-fold CV mean/std
        cv_accs, cv_f1s, cv_rocs, cv_prs = [], [], [], []
        for tr_i, va_i in cv.split(X_train, y_train):
            pf = clone(fold_pipe)
            pf.fit(X_train.iloc[tr_i], y_train[tr_i])
            prf = pf.predict_proba(X_train.iloc[va_i])[:, 1]
            mf = compute_classification_metrics(y_train[va_i], prf, threshold=selected_thr)
            cv_accs.append(mf["accuracy"])
            cv_f1s.append(mf["f1_score"])
            cv_rocs.append(mf["roc_auc"])
            cv_prs.append(mf["pr_auc"])

        fitted_prep = clone(base_preprocessor)
        X_train_t = fitted_prep.fit_transform(X_train, y_train)
        X_test_t = fitted_prep.transform(X_test)
        transformed_names = get_output_feature_names(fitted_prep)

        if imbalance_strategy == "random_oversample":
            X_fit, y_fit = RandomOverSampler(random_state=random_state).fit_resample(X_train_t, y_train)
        else:
            X_fit, y_fit = X_train_t, y_train

        final_clf = clone(estimator)
        final_clf.fit(X_fit, y_fit)

        # 3-way calibration evaluation (raw vs Platt sigmoid vs isotonic)
        cal_method = "uncalibrated"
        if calibrate_best and key in ("xgboost_tuned", "xgboost_baseline", "random_forest", "lightgbm", "catboost", "hist_gradient_boosting", "soft_voting_ensemble"):
            cal_eval = _evaluate_calibration_options(estimator, X_fit, y_fit, oof_prob, y_train, X_train, base_preprocessor)
            calibration_reports[key] = cal_eval["comparison"]
            cal_method = cal_eval["selected_method"]
            if cal_method != "uncalibrated":
                fitted_cal = CalibratedClassifierCV(clone(estimator), method=cal_method, cv=3)
                fitted_cal.fit(X_fit, y_fit)
                final_clf = fitted_cal
                oof_prob = cal_eval["selected_oof_probs"]
                selected_thr = cal_eval["selected_threshold"]
                thr_info = optimize_threshold_on_validation(y_train, oof_prob, metric="f1")
                log(f"  Selected calibration='{cal_method}' (new thr={selected_thr:.3f}, OOF Brier={cal_eval['comparison'][cal_method]['oof_brier']:.4f}, ECE={cal_eval['comparison'][cal_method]['oof_ece']:.4f})")

        train_duration_s = round(time.perf_counter() - step_start, 3)

        train_prob = final_clf.predict_proba(X_train_t)[:, 1]
        train_metrics = compute_classification_metrics(y_train, train_prob, threshold=selected_thr)
        val_metrics = compute_classification_metrics(y_train, oof_prob, threshold=selected_thr)

        inf_t0 = time.perf_counter()
        test_prob = final_clf.predict_proba(X_test_t)[:, 1]
        inf_ms = (time.perf_counter() - inf_t0) * 1000.0
        latency_ms = round(inf_ms / max(len(X_test), 1), 4)

        test_metrics = compute_classification_metrics(y_test, test_prob, threshold=selected_thr)
        curves = compute_curve_points(y_test, test_prob)
        ci_95 = bootstrap_confidence_interval(y_test, test_prob, threshold=selected_thr, n_bootstrap=300, seed=random_state)
        feat_imp = _extract_feature_importance(final_clf, transformed_names)
        fairness = compute_fairness_slices(meta_test, y_test, test_prob, selected_thr, spec["sensitive_cols"])

        cand_path = candidates_dir / f"{key}.joblib"
        joblib.dump(
            {
                "model_key": key, "model": final_clf, "preprocessor": fitted_prep,
                "threshold": selected_thr, "feature_names": transformed_names,
                "raw_input_columns": raw_cols, "calibrated": cal_method != "uncalibrated",
                "calibration_method": cal_method,
            },
            cand_path, compress=3,
        )
        size_bytes = _model_artifact_size_bytes(cand_path)

        model_results[key] = {
            "model_key": key, "display_name": display,
            "is_mandatory": key in MANDATORY_MODELS,
            "calibrated": cal_method != "uncalibrated",
            "calibration_method": cal_method,
            "hyperparameters": custom_params if custom_params else estimator.get_params(deep=False),
            "threshold_selection": thr_info,
            "train_metrics": {k: v for k, v in train_metrics.items() if k != "classification_report"},
            "validation_metrics": {k: v for k, v in val_metrics.items() if k != "classification_report"},
            "test_metrics": test_metrics,
            "bootstrap_95ci": ci_95,
            "curves": curves,
            "cv_summary": {
                "n_splits": cv_splits,
                "accuracy_mean": round(float(np.mean(cv_accs)), 6), "accuracy_std": round(float(np.std(cv_accs)), 6),
                "f1_mean": round(float(np.mean(cv_f1s)), 6), "f1_std": round(float(np.std(cv_f1s)), 6),
                "roc_auc_mean": round(float(np.mean(cv_rocs)), 6), "roc_auc_std": round(float(np.std(cv_rocs)), 6),
                "pr_auc_mean": round(float(np.mean(cv_prs)), 6), "pr_auc_std": round(float(np.std(cv_prs)), 6),
            },
            "overfit_f1_gap": round(train_metrics["f1_score"] - test_metrics["f1_score"], 4),
            "training_duration_s": train_duration_s,
            "prediction_latency_ms_per_record": latency_ms,
            "model_size_bytes": size_bytes,
            "model_size_mb": round(size_bytes / (1024 * 1024), 3),
            "feature_importance": feat_imp,
            "fairness_slices": fairness,
            "artifact_path": str(cand_path.relative_to(ARTIFACTS_DIR.parent)),
        }

        log(
            f"  Done {display} ({cal_method}): Acc={test_metrics['accuracy']:.4f}, Prec={test_metrics['precision']:.4f}, "
            f"Rec={test_metrics['recall']:.4f}, F1={test_metrics['f1_score']:.4f}, ROC={test_metrics['roc_auc']:.4f}, "
            f"PR={test_metrics['pr_auc']:.4f}, Brier={test_metrics['brier_score']:.4f}, ECE={test_metrics['ece']:.4f}, "
            f"Kappa={test_metrics['cohens_kappa']:.4f}, time={train_duration_s:.1f}s"
        )
        if progress_cb:
            progress_cb(min(0.92, ((step_idx + 1) / total_steps) * 0.90), f"Completed {display}")

    best_key, selection_rationale = _select_best_model(model_results)
    log(f"WINNER: {MODEL_DISPLAY_NAMES.get(best_key, best_key)}")
    log(selection_rationale)

    best_bundle = joblib.load(candidates_dir / f"{best_key}.joblib")
    best_model = best_bundle["model"]
    best_prep = best_bundle["preprocessor"]
    best_thr = float(best_bundle["threshold"])
    transformed_names = best_bundle["feature_names"]

    # Bootstrap uncertainty ensemble of the winning architecture (5 resampled models on train only)
    try:
        base_est_unc = _create_estimator(best_key, scale_pos_weight=scale_pos_weight, random_state=random_state, custom_params=tuned_xgb_params if best_key == "xgboost_tuned" else None)
        X_train_best = best_prep.transform(X_train)
        unc_models = _train_bootstrap_uncertainty_models(base_est_unc, X_train_best, y_train, n_models=5, random_state=random_state)
        joblib.dump(unc_models, artifact_dir / "uncertainty_models.joblib", compress=3)
        log("Saved 5-member bootstrap uncertainty ensemble.")
    except Exception as unc_exc:
        log(f"Uncertainty ensemble skipped: {unc_exc}")

    # Out-of-distribution (OOD) reference profile from raw training data
    ood_profile = build_ood_profile(
        X_train,
        [c for c in spec["numeric_features"] if c in X_train.columns],
        [c for c in spec["categorical_features"] if c in X_train.columns],
    )
    joblib.dump(ood_profile, artifact_dir / "ood_profile.joblib", compress=3)

    # Learning curve for winning model
    lc_pipe = Pipeline([
        ("preprocessor", clone(base_preprocessor)),
        ("classifier", _create_estimator(best_key, scale_pos_weight=scale_pos_weight, random_state=random_state, custom_params=tuned_xgb_params if best_key == "xgboost_tuned" else None)),
    ])
    learning_curve_pts = _compute_learning_curve_points(lc_pipe, X_train, y_train, cv_splits=5, random_state=random_state)

    version = version_tag or f"{dataset_id}-v{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}"
    joblib.dump(best_model, artifact_dir / "model.joblib", compress=3)
    joblib.dump(best_prep, artifact_dir / "preprocessor.joblib", compress=3)

    rng = np.random.default_rng(random_state)
    sample_n = min(300, len(X_train))
    bg_idx = rng.choice(len(X_train), size=sample_n, replace=False)
    X_bg_raw = X_train.iloc[bg_idx].reset_index(drop=True)
    joblib.dump(
        {
            "X_bg_raw": X_bg_raw,
            "X_bg_transformed": np.asarray(best_prep.transform(X_bg_raw), dtype=float),
            "y_bg": y_train[bg_idx],
            "feature_names": transformed_names,
            "raw_input_columns": raw_cols,
        },
        artifact_dir / "background_sample.joblib", compress=3,
    )

    feature_schema = build_feature_schema_payload(
        dataset_id=dataset_id, df=df, include_sensitive=include_sensitive,
        include_engineered=include_engineered, drop_redundant_charges=drop_redundant_charges,
        drop_high_cardinality_geo=drop_high_cardinality_geo, transformed_feature_names=transformed_names,
    )
    (artifact_dir / "feature_schema.json").write_text(json.dumps(feature_schema, indent=2), encoding="utf-8")

    threshold_payload = {
        "dataset_id": dataset_id, "model_key": best_key, "model_version": version,
        "decision_threshold": best_thr, "calibration_method": best_bundle.get("calibration_method", "uncalibrated"),
        "selection_details": model_results[best_key]["threshold_selection"],
        "note": "Threshold selected strictly from out-of-fold validation data. Distinct from risk bands.",
    }
    (artifact_dir / "threshold.json").write_text(json.dumps(threshold_payload, indent=2), encoding="utf-8")

    # Save dedicated calibration report
    cal_report_payload = {
        "dataset_id": dataset_id, "model_version": version,
        "selected_model_key": best_key,
        "selected_calibration_method": best_bundle.get("calibration_method", "uncalibrated"),
        "models_calibration_comparison": calibration_reports,
    }
    (artifact_dir / "calibration_report.json").write_text(json.dumps(cal_report_payload, indent=2), encoding="utf-8")

    prev_cmp = _compute_previous_comparison(artifact_dir, best_key, model_results[best_key]["test_metrics"])

    def _clean_json(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {str(k): _clean_json(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_clean_json(v) for v in obj]
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        if obj is None or isinstance(obj, (str, int, float, bool)):
            return obj
        return str(obj)

    metrics_payload = _clean_json({
        "dataset_id": dataset_id, "display_name": spec["display_name"],
        "model_version": version, "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "selected_model_key": best_key, "selected_model_name": MODEL_DISPLAY_NAMES.get(best_key, best_key),
        "selection_rationale": selection_rationale,
        "split": {
            "train_rows": int(len(X_train)), "test_rows": int(len(X_test)),
            "test_size_ratio": TEST_SIZE, "stratified": True, "random_state": random_state,
            "train_churn_rate": round(float(y_train.mean()), 6),
            "test_churn_rate": round(float(y_test.mean()), 6),
        },
        "feature_ablation_cv": ablation,
        "calibration_summary": cal_report_payload,
        "previous_comparison": prev_cmp,
        "majority_class_baseline": majority_baseline,
        "paper_benchmarks": PAPER_BENCHMARKS if dataset_id == "telecom" else None,
        "optuna_history": optuna_history,
        "learning_curve": learning_curve_pts,
        "models": model_results,
    })
    (artifact_dir / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    metadata_payload = _clean_json({
        "dataset_id": dataset_id, "display_name": spec["display_name"],
        "model_version": version, "active_model_key": best_key,
        "active_model_name": MODEL_DISPLAY_NAMES.get(best_key, best_key),
        "calibrated": bool(best_bundle["calibrated"]),
        "calibration_method": best_bundle.get("calibration_method", "uncalibrated"),
        "decision_threshold": best_thr,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_sha256": dataset_checksum, "training_mode": mode,
        "imbalance_strategy": imbalance_strategy,
        "include_sensitive_features": include_sensitive,
        "sensitive_excluded": col_info["sensitive_excluded"],
        "include_engineered_features": include_engineered,
        "n_raw_features": len(raw_cols), "n_transformed_features": len(transformed_names),
        "random_state": random_state, "cv_splits": cv_splits,
        "has_uncertainty_ensemble": (artifact_dir / "uncertainty_models.joblib").exists(),
        "has_ood_profile": (artifact_dir / "ood_profile.joblib").exists(),
        "model_file_size_bytes": _model_artifact_size_bytes(artifact_dir / "model.joblib"),
        "preprocessor_file_size_bytes": _model_artifact_size_bytes(artifact_dir / "preprocessor.joblib"),
        "available_candidates": list(model_results.keys()),
        "test_metrics_summary": {
            k: model_results[best_key]["test_metrics"][k]
            for k in ("accuracy", "precision", "recall", "f1_score", "roc_auc", "pr_auc", "brier_score", "ece", "balanced_accuracy", "cohens_kappa")
        },
        "selection_rationale": selection_rationale,
    })
    (artifact_dir / "model_metadata.json").write_text(json.dumps(metadata_payload, indent=2), encoding="utf-8")

    update_model_comparison_csv()
    if progress_cb:
        progress_cb(1.0, f"Training complete. Active: {MODEL_DISPLAY_NAMES.get(best_key, best_key)}")
    return metrics_payload


def update_model_comparison_csv() -> Path:
    rows: list[dict[str, Any]] = []
    for ds_id in ("telecom", "ibm_telco"):
        m_path = ARTIFACTS_DIR / ds_id / "metrics.json"
        if not m_path.exists():
            continue
        payload = json.loads(m_path.read_text(encoding="utf-8"))
        selected = payload.get("selected_model_key")
        for m_key, m_info in payload.get("models", {}).items():
            tm = m_info["test_metrics"]
            vm = m_info["validation_metrics"]
            cv_s = m_info["cv_summary"]
            rows.append({
                "dataset_id": ds_id, "model_key": m_key, "model_name": m_info["display_name"],
                "is_selected": m_key == selected, "is_mandatory": m_info.get("is_mandatory", True),
                "calibrated": m_info.get("calibrated", False),
                "calibration_method": m_info.get("calibration_method", "uncalibrated"),
                "threshold": tm["threshold"], "test_accuracy": tm["accuracy"],
                "test_precision": tm["precision"], "test_recall": tm["recall"],
                "test_sensitivity": tm.get("sensitivity", tm["recall"]),
                "test_specificity": tm["specificity"], "test_f1": tm["f1_score"],
                "test_macro_f1": tm["macro_f1"], "test_weighted_f1": tm["weighted_f1"],
                "test_roc_auc": tm["roc_auc"], "test_pr_auc": tm["pr_auc"],
                "test_balanced_accuracy": tm["balanced_accuracy"],
                "test_mcc": tm["mcc"], "test_cohens_kappa": tm.get("cohens_kappa", 0.0),
                "test_fpr": tm.get("fpr", 0.0), "test_fnr": tm.get("fnr", 0.0),
                "test_brier_score": tm["brier_score"], "test_log_loss": tm["log_loss"],
                "test_ece": tm.get("ece", 0.0), "val_f1": vm["f1_score"], "val_pr_auc": vm["pr_auc"],
                "cv_f1_mean": cv_s["f1_mean"], "cv_f1_std": cv_s["f1_std"],
                "overfit_f1_gap": m_info.get("overfit_f1_gap", 0.0),
                "train_duration_s": m_info["training_duration_s"],
                "latency_ms_per_record": m_info["prediction_latency_ms_per_record"],
                "model_size_mb": m_info["model_size_mb"],
            })
    out_csv = REPORTS_DIR / "model_comparison.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    # Also write uppercase root alias MODEL_COMPARISON.csv requested in upgrade deliverables
    df.to_csv(REPORTS_DIR.parent / "MODEL_COMPARISON.csv", index=False)
    return out_csv


def activate_candidate_model(dataset_id: str, model_key: str) -> dict[str, Any]:
    artifact_dir = ARTIFACTS_DIR / dataset_id
    cand_path = artifact_dir / "candidates" / f"{model_key}.joblib"
    if not cand_path.exists():
        raise FileNotFoundError(f"Candidate model artifact not found: {cand_path}")
    _snapshot_previous_model_for_rollback(artifact_dir)

    bundle = joblib.load(cand_path)
    metrics_path = artifact_dir / "metrics.json"
    meta_path = artifact_dir / "model_metadata.json"
    thr_path = artifact_dir / "threshold.json"

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    if model_key not in metrics.get("models", {}):
        raise ValueError(f"Model '{model_key}' missing from metrics.json for dataset '{dataset_id}'")

    joblib.dump(bundle["model"], artifact_dir / "model.joblib", compress=3)
    joblib.dump(bundle["preprocessor"], artifact_dir / "preprocessor.joblib", compress=3)

    metrics["selected_model_key"] = model_key
    metrics["selected_model_name"] = MODEL_DISPLAY_NAMES.get(model_key, model_key)
    metrics["selection_rationale"] = f"Manually activated validated model '{model_key}' by administrator."
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    tm = metrics["models"][model_key]["test_metrics"]
    meta["active_model_key"] = model_key
    meta["active_model_name"] = MODEL_DISPLAY_NAMES.get(model_key, model_key)
    meta["decision_threshold"] = float(bundle["threshold"])
    meta["calibrated"] = bool(bundle.get("calibrated", False))
    meta["calibration_method"] = bundle.get("calibration_method", "uncalibrated")
    meta["test_metrics_summary"] = {
        k: tm.get(k) for k in ("accuracy", "precision", "recall", "f1_score", "roc_auc", "pr_auc", "brier_score", "ece", "balanced_accuracy", "cohens_kappa") if k in tm
    }
    meta["activated_at_utc"] = datetime.now(timezone.utc).isoformat()
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    thr = json.loads(thr_path.read_text(encoding="utf-8"))
    thr["model_key"] = model_key
    thr["decision_threshold"] = float(bundle["threshold"])
    thr_path.write_text(json.dumps(thr, indent=2), encoding="utf-8")

    update_model_comparison_csv()
    return meta


def rollback_previous_model(dataset_id: str) -> dict[str, Any]:
    """Restore the most recent archived active model snapshot from model_history/."""
    artifact_dir = ARTIFACTS_DIR / dataset_id
    hist_root = artifact_dir / "model_history"
    if not hist_root.exists():
        raise FileNotFoundError("No previous model history snapshot available for rollback.")
    versions = sorted([p for p in hist_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime, reverse=True)
    if not versions:
        raise FileNotFoundError("No rollback snapshots found.")
    latest = versions[0]
    for fn in ("model.joblib", "preprocessor.joblib", "model_metadata.json", "metrics.json", "threshold.json", "feature_schema.json"):
        src = latest / fn
        if src.exists():
            shutil.copy2(src, artifact_dir / fn)
    update_model_comparison_csv()
    return json.loads((artifact_dir / "model_metadata.json").read_text(encoding="utf-8"))
