"""Train selected models for a specified ChurnInsight AI dataset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.training.trainer import MANDATORY_MODELS, OPTIONAL_MODELS, train_dataset_models


def main() -> int:
    parser = argparse.ArgumentParser(description="Train ML models for ChurnInsight AI.")
    parser.add_argument("--dataset", choices=["telecom", "ibm_telco"], required=True)
    parser.add_argument("--mode", choices=["fast", "standard", "extended"], default="standard")
    parser.add_argument("--trials", type=int, default=None, help="Override Optuna trial count.")
    parser.add_argument("--models", type=str, default=None, help="Comma-separated model keys.")
    parser.add_argument("--include-optional", action="store_true", help="Also train LightGBM, CatBoost, Gradient Boosting, Extra Trees.")
    parser.add_argument("--imbalance", choices=["class_weight", "random_oversample"], default="class_weight")
    parser.add_argument("--include-sensitive", action="store_true", help="Include demographic attributes (default: excluded).")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.models:
        keys = [k.strip() for k in args.models.split(",") if k.strip()]
    else:
        keys = list(MANDATORY_MODELS)
        if args.include_optional:
            keys += ["lightgbm", "catboost", "gradient_boosting", "extra_trees"]

    train_dataset_models(
        dataset_id=args.dataset,
        model_keys=keys,
        mode=args.mode,
        n_trials=args.trials,
        imbalance_strategy=args.imbalance,
        include_sensitive=args.include_sensitive,
        random_state=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
