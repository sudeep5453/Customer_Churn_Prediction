"""Single-command bootstrap script for ChurnInsight AI.

Initializes directories, acquires & validates both datasets, prepares processed files,
runs EDA, trains mandatory (and optional) models, evaluates on untouched test sets,
computes global SHAP/PDP/ICE explanations, generates reports, and initializes the database.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def run_step(label: str, cmd: list[str]) -> None:
    print(f"\n=== [{label}] {' '.join(cmd)} ===", flush=True)
    result = subprocess.run(cmd, cwd=PROJECT_ROOT)
    if result.returncode != 0:
        raise RuntimeError(f"Step '{label}' failed with exit code {result.returncode}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Bootstrap ChurnInsight AI end-to-end.")
    parser.add_argument("--dataset", choices=["all", "telecom", "ibm_telco"], default="all")
    parser.add_argument("--mode", choices=["fast", "standard", "extended"], default="standard")
    parser.add_argument("--include-optional", action="store_true")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--skip-training", action="store_true")
    args = parser.parse_args()

    py = sys.executable
    if not args.skip_download:
        run_step("Download", [py, "scripts/download_datasets.py", "--dataset", args.dataset])
    run_step("Validate", [py, "scripts/validate_datasets.py", "--dataset", args.dataset])
    run_step("Prepare", [py, "scripts/prepare_dataset.py", "--dataset", args.dataset])
    run_step("EDA", [py, "scripts/generate_eda.py", "--dataset", args.dataset])

    if not args.skip_training:
        train_cmd = [py, "scripts/train_all.py", "--dataset", args.dataset, "--mode", args.mode]
        if args.include_optional:
            train_cmd.append("--include-optional")
        run_step("Train", train_cmd)
        run_step("Evaluate", [py, "scripts/evaluate_model.py", "--dataset", args.dataset])
        run_step("Explain", [py, "scripts/generate_explanations.py", "--dataset", args.dataset])
        run_step("Reports", [py, "scripts/generate_reports.py"])

    print("\nBootstrap completed successfully!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
