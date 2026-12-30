"""Explainable AI module — SHAP (with original-feature aggregation), LIME, Permutation Importance, PDP/ICE."""

from __future__ import annotations

import json
import threading
import warnings
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import partial_dependence, permutation_importance

from ml.config import ARTIFACTS_DIR, DATASET_SPECS

warnings.filterwarnings("ignore", category=UserWarning)

_SHAP_CACHE: dict[str, dict[str, Any]] = {}
_LIME_CACHE: dict[str, Any] = {}
_CACHE_LOCK = threading.Lock()

CAT_PREFIXES = [
    "international_plan_", "voice_mail_plan_", "account_length_group_", "area_code_", "state_",
    "phone_service_", "multiple_lines_", "internet_service_", "online_security_", "online_backup_",
    "device_protection_", "tech_support_", "streaming_tv_", "streaming_movies_", "contract_commitment_tier_",
    "contract_", "paperless_billing_", "payment_method_", "tenure_group_", "senior_citizen_",
    "gender_", "partner_", "dependents_",
]


def clear_explainer_cache(dataset_id: str | None = None) -> None:
    with _CACHE_LOCK:
        if dataset_id is None:
            _SHAP_CACHE.clear()
            _LIME_CACHE.clear()
        else:
            _SHAP_CACHE.pop(dataset_id, None)
            _LIME_CACHE.pop(dataset_id, None)


def _parent_feature_name(encoded_name: str) -> str:
    for p in CAT_PREFIXES:
        if encoded_name.startswith(p):
            return p[:-1]
    return encoded_name


def _friendly_feature_label(encoded_name: str) -> str:
    for p in CAT_PREFIXES:
        if encoded_name.startswith(p):
            field = p[:-1].replace("_", " ").title()
            val = encoded_name[len(p):].replace("_", " ")
            return f"{field} = {val}"
    return " ".join(w.title() for w in encoded_name.split("_"))


def _is_actionable(dataset_id: str, feature_name: str) -> bool:
    editable = set(DATASET_SPECS.get(dataset_id, {}).get("editable_features", []))
    parent = _parent_feature_name(feature_name)
    return parent in editable or any(parent.startswith(e) for e in editable)


def _unwrap_tree_estimator(model: Any) -> tuple[Any, bool]:
    calibrated = False
    est = model
    if hasattr(model, "calibrated_classifiers_") and model.calibrated_classifiers_:
        calibrated = True
        cc = model.calibrated_classifiers_[0]
        est = getattr(cc, "estimator", None) or getattr(cc, "base_estimator", None) or model
    name = est.__class__.__name__.lower()
    is_tree = any(tok in name for tok in ("xgb", "lgbm", "lightgbm", "catboost", "randomforest", "decisiontree", "extratrees", "gradientboosting"))
    return (est if is_tree else model), calibrated


def _build_shap_explainer(model: Any, X_bg: np.ndarray) -> tuple[Any, str, str]:
    import shap

    est, calibrated = _unwrap_tree_estimator(model)
    cls_name = est.__class__.__name__.lower()
    if any(tok in cls_name for tok in ("xgb", "lgbm", "lightgbm", "catboost", "randomforest", "decisiontree", "extratrees", "gradientboosting")):
        try:
            explainer = shap.TreeExplainer(est)
            if "xgb" in cls_name or "lgbm" in cls_name or "catboost" in cls_name or "gradientboosting" in cls_name:
                output_space = "log-odds (margin)" if not calibrated else "base estimator log-odds (pre-calibration)"
            else:
                output_space = "probability" if not calibrated else "base estimator probability (pre-calibration)"
            return explainer, "TreeExplainer", output_space
        except Exception:
            pass

    if "logistic" in cls_name:
        try:
            return shap.LinearExplainer(est, X_bg), "LinearExplainer", "log-odds"
        except Exception:
            pass

    bg_small = X_bg[: min(50, len(X_bg))]
    explainer = shap.KernelExplainer(lambda data: model.predict_proba(data)[:, 1], bg_small)
    return explainer, "KernelExplainer", "probability"


def _extract_positive_class_shap(raw_values: Any, base_value: Any) -> tuple[np.ndarray, float]:
    if isinstance(raw_values, list):
        arr = np.asarray(raw_values[-1], dtype=float)
    elif hasattr(raw_values, "values"):
        arr = np.asarray(raw_values.values, dtype=float)
        if base_value is None and hasattr(raw_values, "base_values"):
            base_value = raw_values.base_values
    else:
        arr = np.asarray(raw_values, dtype=float)
    if arr.ndim == 3:
        arr = arr[:, :, -1]
    elif arr.ndim == 1:
        arr = arr.reshape(1, -1)
    bv_arr = np.asarray(base_value, dtype=float).ravel() if base_value is not None else np.array([0.0])
    bv = float(bv_arr[-1]) if len(bv_arr) >= 2 else (float(bv_arr[0]) if len(bv_arr) == 1 else 0.0)
    return arr, bv


def _get_bundle(dataset_id: str) -> dict[str, Any]:
    art = ARTIFACTS_DIR / dataset_id
    model_path = art / "model.joblib"
    prep_path = art / "preprocessor.joblib"
    bg_path = art / "background_sample.joblib"
    meta_path = art / "model_metadata.json"
    if not (model_path.exists() and prep_path.exists() and bg_path.exists()):
        raise FileNotFoundError(f"Trained model/background artifacts not found for '{dataset_id}'.")

    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    version = f"{meta.get('model_version', 'unknown')}:{meta.get('active_model_key', 'unknown')}:{meta.get('activated_at_utc', '')}"

    with _CACHE_LOCK:
        cached = _SHAP_CACHE.get(dataset_id)
        if cached and cached.get("version") == version:
            return cached

        model = joblib.load(model_path)
        preprocessor = joblib.load(prep_path)
        bg = joblib.load(bg_path)
        X_bg = np.asarray(bg["X_bg_transformed"], dtype=float)
        feature_names = list(bg["feature_names"])
        explainer, explainer_type, output_space = _build_shap_explainer(model, X_bg)
        entry = {
            "version": version, "model": model, "preprocessor": preprocessor,
            "X_bg": X_bg, "X_bg_raw": bg["X_bg_raw"],
            "y_bg": np.asarray(bg.get("y_bg", np.zeros(len(X_bg))), dtype=int),
            "feature_names": feature_names, "raw_input_columns": list(bg["raw_input_columns"]),
            "explainer": explainer, "explainer_type": explainer_type,
            "output_space": output_space, "meta": meta,
        }
        _SHAP_CACHE[dataset_id] = entry
        return entry


def _get_lime_explainer(dataset_id: str, bundle: dict[str, Any]) -> Any:
    from lime.lime_tabular import LimeTabularExplainer

    version = bundle["version"]
    with _CACHE_LOCK:
        cached = _LIME_CACHE.get(dataset_id)
        if cached and cached.get("version") == version:
            return cached["explainer"]
        lime_exp = LimeTabularExplainer(
            training_data=bundle["X_bg"], feature_names=bundle["feature_names"],
            class_names=["Stay", "Churn"], mode="classification",
            discretize_continuous=True, random_state=42,
        )
        _LIME_CACHE[dataset_id] = {"version": version, "explainer": lime_exp}
        return lime_exp


def generate_human_explanation(top_positive: list[dict[str, Any]], top_negative: list[dict[str, Any]], probability: float, method: str = "SHAP") -> str:
    risk_desc = "elevated" if probability >= 0.60 else ("moderate" if probability >= 0.30 else "low")
    parts = [f"The model estimates a {probability * 100:.1f}% churn probability ({risk_desc} risk)."]
    if top_positive:
        pos_names = ", ".join(item["label"] for item in top_positive[:3])
        parts.append(f"Based on {method} attributions, {pos_names} are associated with higher predicted churn risk.")
    if top_negative:
        neg_names = ", ".join(item["label"] for item in top_negative[:2])
        parts.append(f"Conversely, {neg_names} contribute toward lower predicted risk.")
    parts.append("These reflect statistical model associations, not proven causal effects.")
    return " ".join(parts)


def explain_instance_shap(dataset_id: str, customer_features: dict[str, Any], top_k: int = 12) -> dict[str, Any]:
    bundle = _get_bundle(dataset_id)
    model = bundle["model"]
    prep = bundle["preprocessor"]
    explainer = bundle["explainer"]
    feature_names = bundle["feature_names"]
    raw_cols = bundle["raw_input_columns"]

    row_df = pd.DataFrame([{c: customer_features.get(c, np.nan) for c in raw_cols}])
    X_row = np.asarray(prep.transform(row_df), dtype=float)
    prob = float(model.predict_proba(X_row)[0, 1])

    if bundle["explainer_type"] == "KernelExplainer":
        sv_raw = explainer.shap_values(X_row, nsamples=100, silent=True)
        ev = explainer.expected_value
    else:
        sv_raw = explainer.shap_values(X_row)
        ev = getattr(explainer, "expected_value", 0.0)

    sv_arr, base_value = _extract_positive_class_shap(sv_raw, ev)
    vals = sv_arr[0]

    contributions = []
    agg_map: dict[str, float] = {}
    for fname, sval, xval in zip(feature_names, vals, X_row[0]):
        parent = _parent_feature_name(fname)
        agg_map[parent] = agg_map.get(parent, 0.0) + float(sval)
        contributions.append({
            "feature": fname,
            "parent_feature": parent,
            "label": _friendly_feature_label(fname),
            "shap_value": round(float(sval), 6),
            "abs_shap": round(float(abs(sval)), 6),
            "scaled_value": round(float(xval), 4),
            "actionable": _is_actionable(dataset_id, fname),
            "direction": "increases_risk" if sval >= 0 else "decreases_risk",
        })

    contributions.sort(key=lambda x: x["abs_shap"], reverse=True)
    aggregated = sorted(
        [
            {
                "feature": p,
                "label": p.replace("_", " ").title(),
                "raw_value": customer_features.get(p),
                "shap_value": round(v, 6),
                "abs_shap": round(abs(v), 6),
                "actionable": _is_actionable(dataset_id, p),
                "direction": "increases_risk" if v >= 0 else "decreases_risk",
            }
            for p, v in agg_map.items()
        ],
        key=lambda x: x["abs_shap"],
        reverse=True,
    )[:top_k]

    top_factors = contributions[:top_k]
    top_pos = [c for c in contributions if c["shap_value"] > 0][:5]
    top_neg = [c for c in contributions if c["shap_value"] < 0][:5]

    other_sum = float(sum(c["shap_value"] for c in contributions[top_k:]))
    running = base_value
    waterfall = []
    for item in top_factors:
        start = running
        end = running + item["shap_value"]
        waterfall.append({
            "feature": item["feature"], "label": item["label"],
            "shap_value": item["shap_value"], "start": round(start, 6),
            "end": round(end, 6), "direction": item["direction"],
        })
        running = end
    if abs(other_sum) > 1e-6:
        waterfall.append({
            "feature": "other_features", "label": f"Other {len(contributions) - top_k} features",
            "shap_value": round(other_sum, 6), "start": round(running, 6),
            "end": round(running + other_sum, 6),
            "direction": "increases_risk" if other_sum >= 0 else "decreases_risk",
        })

    narrative = generate_human_explanation(top_pos, top_neg, prob, method="SHAP")
    reliability_note = (
        "SHAP values explain the uncalibrated base tree estimator in log-odds space; displayed prediction probability reflects calibration."
        if "pre-calibration" in bundle["output_space"]
        else f"SHAP values directly decompose the model output in {bundle['output_space']} space."
    )
    return {
        "dataset_id": dataset_id,
        "explainer_type": f"SHAP {bundle['explainer_type']}",
        "output_space": bundle["output_space"],
        "reliability_note": reliability_note,
        "base_value": round(float(base_value), 6),
        "predicted_probability": round(prob, 6),
        "sum_of_shap_plus_base": round(float(base_value + np.sum(vals)), 6),
        "top_factors": top_factors,
        "aggregated_factors": aggregated,
        "positive_factors": top_pos,
        "negative_factors": top_neg,
        "actionable_drivers": [f for f in aggregated if f["actionable"] and f["shap_value"] > 0][:5],
        "waterfall": waterfall,
        "human_explanation": narrative,
        "model_key": bundle["meta"].get("active_model_key"),
        "model_version": bundle["meta"].get("model_version"),
    }


def explain_instance_lime(dataset_id: str, customer_features: dict[str, Any], num_features: int = 12, num_samples: int = 800) -> dict[str, Any]:
    bundle = _get_bundle(dataset_id)
    model = bundle["model"]
    prep = bundle["preprocessor"]
    raw_cols = bundle["raw_input_columns"]
    lime_exp = _get_lime_explainer(dataset_id, bundle)

    row_df = pd.DataFrame([{c: customer_features.get(c, np.nan) for c in raw_cols}])
    X_row = np.asarray(prep.transform(row_df), dtype=float)[0]
    prob = float(model.predict_proba(X_row.reshape(1, -1))[0, 1])

    exp = lime_exp.explain_instance(
        data_row=X_row, predict_fn=lambda arr: model.predict_proba(arr),
        num_features=min(num_features, len(bundle["feature_names"])),
        num_samples=num_samples, labels=(1,),
    )
    exp_list = exp.as_list(label=1)
    map_list = exp.as_map().get(1, [])
    fnames = bundle["feature_names"]
    features_out = []
    for (rule_text, weight), (feat_idx, _) in zip(exp_list, map_list):
        fname = fnames[feat_idx] if 0 <= feat_idx < len(fnames) else rule_text
        features_out.append({
            "feature": fname, "parent_feature": _parent_feature_name(fname),
            "label": _friendly_feature_label(fname), "condition": rule_text,
            "weight": round(float(weight), 6), "abs_weight": round(float(abs(weight)), 6),
            "actionable": _is_actionable(dataset_id, fname),
            "direction": "increases_risk" if weight >= 0 else "decreases_risk",
        })

    features_out.sort(key=lambda x: x["abs_weight"], reverse=True)
    top_pos = [f for f in features_out if f["weight"] > 0][:5]
    top_neg = [f for f in features_out if f["weight"] < 0][:5]
    intercept = float(exp.intercept.get(1, 0.0))
    local_pred = float(exp.local_pred[0]) if hasattr(exp, "local_pred") and len(exp.local_pred) else prob
    fidelity = float(exp.score) if hasattr(exp, "score") else 0.0

    return {
        "dataset_id": dataset_id, "explainer_type": "LIME TabularExplainer",
        "output_space": "local linear surrogate probability approximation",
        "predicted_probability": round(prob, 6),
        "local_surrogate_prediction": round(local_pred, 6),
        "intercept": round(intercept, 6), "fidelity_r2": round(fidelity, 6),
        "fidelity_label": "High" if fidelity >= 0.70 else ("Moderate" if fidelity >= 0.45 else "Low"),
        "top_factors": features_out, "positive_factors": top_pos, "negative_factors": top_neg,
        "human_explanation": generate_human_explanation(top_pos, top_neg, prob, method="LIME"),
        "model_key": bundle["meta"].get("active_model_key"),
        "model_version": bundle["meta"].get("model_version"),
    }


def compare_shap_and_lime(shap_res: dict[str, Any], lime_res: dict[str, Any]) -> dict[str, Any]:
    shap_rank = {item["feature"]: (i + 1, item["shap_value"]) for i, item in enumerate(shap_res["top_factors"])}
    lime_rank = {item["feature"]: (i + 1, item["weight"]) for i, item in enumerate(lime_res["top_factors"])}
    overlap = sorted(list(set(shap_rank) & set(lime_rank)))
    union = set(shap_rank) | set(lime_rank)
    jaccard = round(len(overlap) / max(len(union), 1), 4)

    aligned = []
    for feat in sorted(union, key=lambda f: min(shap_rank.get(f, (99, 0))[0], lime_rank.get(f, (99, 0))[0])):
        sr, sv = shap_rank.get(feat, (None, 0.0))
        lr, lv = lime_rank.get(feat, (None, 0.0))
        aligned.append({
            "feature": feat, "label": _friendly_feature_label(feat),
            "shap_rank": sr, "shap_value": round(float(sv), 6),
            "lime_rank": lr, "lime_weight": round(float(lv), 6),
            "in_both": sr is not None and lr is not None,
            "direction_agrees": (sv * lv > 0) if (sr is not None and lr is not None) else None,
        })

    agree_count = sum(1 for r in aligned if r["in_both"] and r["direction_agrees"])
    return {
        "common_features": [_friendly_feature_label(f) for f in overlap],
        "common_feature_count": len(overlap),
        "direction_agreement_count": agree_count,
        "jaccard_overlap": jaccard,
        "consistency_label": "Strong" if jaccard >= 0.5 else ("Moderate" if jaccard >= 0.25 else "Divergent"),
        "shap_only_features": [_friendly_feature_label(f) for f in sorted(set(shap_rank) - set(lime_rank))],
        "lime_only_features": [_friendly_feature_label(f) for f in sorted(set(lime_rank) - set(shap_rank))],
        "comparison_table": aligned,
        "limitations_note": (
            "SHAP attributes game-theoretic Shapley values relative to a background sample (often log-odds space). "
            "LIME fits a local sparse linear surrogate via random perturbations (probability space). Differences arise "
            "from sampling variance, continuous-feature discretization, and scale differences."
        ),
    }


def compute_global_explainability(dataset_id: str, sample_size: int = 200, save_json: bool = True) -> dict[str, Any]:
    bundle = _get_bundle(dataset_id)
    model = bundle["model"]
    explainer = bundle["explainer"]
    X_bg = bundle["X_bg"]
    y_bg = bundle["y_bg"]
    fnames = bundle["feature_names"]

    n = min(sample_size, len(X_bg))
    X_sub = X_bg[:n]
    y_sub = y_bg[:n]

    if bundle["explainer_type"] == "KernelExplainer":
        sv_raw = explainer.shap_values(X_sub[: min(60, n)], nsamples=80, silent=True)
        X_sub = X_sub[: min(60, n)]
        y_sub = y_sub[: min(60, n)]
        ev = explainer.expected_value
    else:
        sv_raw = explainer.shap_values(X_sub)
        ev = getattr(explainer, "expected_value", 0.0)

    sv_arr, base_value = _extract_positive_class_shap(sv_raw, ev)
    mean_abs = np.mean(np.abs(sv_arr), axis=0)
    order = np.argsort(mean_abs)[::-1]

    global_importance = [
        {"feature": fnames[i], "label": _friendly_feature_label(fnames[i]), "parent_feature": _parent_feature_name(fnames[i]), "mean_abs_shap": round(float(mean_abs[i]), 6)}
        for i in order[: min(20, len(fnames))]
    ]

    # Aggregated global importance by original feature
    agg_global: dict[str, float] = {}
    for i, fn in enumerate(fnames):
        p = _parent_feature_name(fn)
        agg_global[p] = agg_global.get(p, 0.0) + float(mean_abs[i])
    aggregated_global = sorted(
        [{"feature": p, "label": p.replace("_", " ").title(), "mean_abs_shap": round(v, 6), "actionable": _is_actionable(dataset_id, p)} for p, v in agg_global.items()],
        key=lambda x: x["mean_abs_shap"], reverse=True,
    )[:15]

    beeswarm = []
    pt_step = max(1, len(X_sub) // 100)
    for i in order[:12]:
        col_vals = X_sub[::pt_step, i]
        col_shap = sv_arr[::pt_step, i]
        vmin, vmax = float(np.min(col_vals)), float(np.max(col_vals))
        denom = (vmax - vmin) if (vmax - vmin) > 1e-8 else 1.0
        beeswarm.append({
            "feature": fnames[i], "label": _friendly_feature_label(fnames[i]),
            "points": [
                {"shap": round(float(s), 5), "value": round(float(v), 4), "norm_value": round(float((v - vmin) / denom), 4)}
                for s, v in zip(col_shap, col_vals)
            ],
        })

    dependence = [
        {
            "feature": fnames[i], "label": _friendly_feature_label(fnames[i]),
            "points": [{"feature_value": round(float(v), 4), "shap_value": round(float(s), 5)} for v, s in zip(X_sub[:120, i], sv_arr[:120, i])],
        }
        for i in order[:4]
    ]

    perm_importance_out = []
    try:
        if len(np.unique(y_sub)) >= 2:
            pi = permutation_importance(model, X_sub, y_sub, n_repeats=5, scoring="roc_auc", random_state=42, n_jobs=1)
            pi_order = np.argsort(pi.importances_mean)[::-1][:15]
            perm_importance_out = [
                {"feature": fnames[i], "label": _friendly_feature_label(fnames[i]), "importance_mean": round(float(pi.importances_mean[i]), 6), "importance_std": round(float(pi.importances_std[i]), 6)}
                for i in pi_order
            ]
    except Exception:
        perm_importance_out = []

    pdp_ice = []
    for i in order:
        if len(pdp_ice) >= 3:
            break
        if len(np.unique(X_sub[:, i])) <= 3:
            continue
        try:
            pd_res = partial_dependence(model, X_sub, features=[int(i)], kind="both", grid_resolution=15)
            pdp_ice.append({
                "feature": fnames[i], "label": _friendly_feature_label(fnames[i]),
                "grid": [round(float(g), 4) for g in pd_res["grid_values"][0]],
                "pdp": [round(float(a), 5) for a in pd_res["average"][0]],
                "ice_lines": [[round(float(v), 5) for v in line] for line in pd_res["individual"][0][:12]],
            })
        except Exception:
            continue

    payload = {
        "dataset_id": dataset_id, "explainer_type": f"SHAP {bundle['explainer_type']}",
        "output_space": bundle["output_space"], "base_value": round(float(base_value), 6),
        "sample_size": int(len(X_sub)), "model_key": bundle["meta"].get("active_model_key"),
        "model_version": bundle["meta"].get("model_version"),
        "global_importance": global_importance, "aggregated_global_importance": aggregated_global,
        "beeswarm": beeswarm, "dependence": dependence,
        "permutation_importance": perm_importance_out, "pdp_ice": pdp_ice,
    }
    if save_json:
        (ARTIFACTS_DIR / dataset_id / "global_explainability.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
