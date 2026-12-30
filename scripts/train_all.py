"""Train mandatory + advanced ensemble models across both independent churn datasets."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.training.trainer import ADVANCED_MODELS, MANDATORY_MODELS, train_dataset_models


def main() -> int:
    parser = argparse.ArgumentParser(description="Train ChurnInsight AI models with Optuna, calibration & uncertainty.")
    parser.add_argument("--dataset", choices=["all", "telecom", "ibm_telco"], default="all")
    parser.add_argument("--mode", choices=["fast", "balanced", "standard", "advanced", "extended"], default="balanced")
    parser.add_argument("--trials", type=int, default=None)
    parser.add_argument("--include-optional", action="store_true", help="Include LightGBM, CatBoost, Extra Trees, GB, HistGB, Soft Voting, Stacking.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    keys = list(MANDATORY_MODELS)
    if args.include_optional:
        keys += list(ADVANCED_MODELS)

    targets = ["telecom", "ibm_telco"] if args.dataset == "all" else [args.dataset]
    for ds in targets:
        print(f"\n========== TRAINING DATASET: {ds} ({args.mode}, {len(keys)} models) ==========")
        train_dataset_models(
            dataset_id=ds,
            model_keys=keys,
            mode=args.mode,
            n_trials=args.trials,
            random_state=args.seed,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
