"""Optuna hyperparameter tuning script for XGBoost on ChurnInsight AI datasets."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.config import ARTIFACTS_DIR, DATASET_SPECS, RANDOM_STATE, TEST_SIZE
from ml.preprocessing.pipeline import build_preprocessor, get_feature_columns, load_processed_dataset
from ml.training.trainer import tune_xgboost_with_optuna


def main() -> int:
    parser = argparse.ArgumentParser(description="Tune XGBoost hyperparameters with Optuna.")
    parser.add_argument("--dataset", choices=["telecom", "ibm_telco"], required=True)
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--cv", type=int, default=5)
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    args = parser.parse_args()

    df = load_processed_dataset(args.dataset)
    spec = DATASET_SPECS[args.dataset]
    col_info = get_feature_columns(args.dataset, include_sensitive=False, include_engineered=True)
    raw_cols = [c for c in col_info["raw_input_columns"] if c in df.columns]
    X = df[raw_cols]
    y = df[spec["target_col"]].astype(int).to_numpy()

    X_train, _, y_train, _ = train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=args.seed)
    prep = build_preprocessor(args.dataset, include_sensitive=False, include_engineered=True)
    best_params, best_score, history = tune_xgboost_with_optuna(
        X_train=X_train,
        y_train=y_train,
        preprocessor=prep,
        n_trials=args.trials,
        cv_splits=args.cv,
        random_state=args.seed,
    )

    out_dir = ARTIFACTS_DIR / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "optuna_best_params.json"
    out_path.write_text(
        json.dumps({"dataset_id": args.dataset, "best_cv_score": best_score, "best_params": best_params, "history": history}, indent=2),
        encoding="utf-8",
    )
    print(f"[{args.dataset}] Best CV score={best_score:.4f} saved to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
