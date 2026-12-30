"""Prepare normalized, cleaned datasets (no scaling/encoding/oversampling to avoid leakage)."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.config import (
    DATASET_SPECS,
    METADATA_DATA_DIR,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    ensure_directories,
)
from ml.preprocessing.pipeline import normalize_dataframe


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_dataset(dataset_id: str) -> dict[str, Any]:
    ensure_directories()
    spec = DATASET_SPECS[dataset_id]
    raw_path = RAW_DATA_DIR / spec["raw_filename"]
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Raw file not found: {raw_path}. Run `python scripts/download_datasets.py --dataset {dataset_id}` first."
        )

    raw_df = pd.read_csv(raw_path)
    raw_rows = int(len(raw_df))

    # Drop exact duplicates (keeping first occurrence) before splitting
    df = normalize_dataframe(raw_df, dataset_id=dataset_id, require_target=True)
    non_id_cols = [c for c in df.columns if c not in spec["id_cols"]]
    dup_mask = df.duplicated(subset=non_id_cols, keep="first")
    dropped_dups = int(dup_mask.sum())
    if dropped_dups > 0:
        df = df.loc[~dup_mask].reset_index(drop=True)

    # Remove direct phone_number column from processed modeling file (keep opaque customer_id only)
    for drop_id in ("phone_number", "phone"):
        if drop_id in df.columns:
            df = df.drop(columns=[drop_id])

    # Drop rows with missing target label if any
    target_col = spec["target_col"]
    missing_target = int(df[target_col].isna().sum())
    if missing_target > 0:
        df = df.dropna(subset=[target_col]).reset_index(drop=True)

    processed_path = PROCESSED_DATA_DIR / spec["processed_filename"]
    df.to_csv(processed_path, index=False)

    # Record feature schema summary (derived features are computed strictly inside sklearn Pipeline)
    missing_after_norm = {c: int(df[c].isna().sum()) for c in df.columns if df[c].isna().sum() > 0}
    churn_count = int((df[target_col] == 1).sum())
    stay_count = int((df[target_col] == 0).sum())

    summary: dict[str, Any] = {
        "dataset_id": dataset_id,
        "display_name": spec["display_name"],
        "prepared_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_file": str(raw_path.relative_to(PROJECT_ROOT)),
        "raw_sha256": sha256_file(raw_path),
        "processed_file": str(processed_path.relative_to(PROJECT_ROOT)),
        "processed_sha256": sha256_file(processed_path),
        "raw_rows": raw_rows,
        "dropped_duplicate_rows": dropped_dups,
        "dropped_missing_target_rows": missing_target,
        "final_rows": int(len(df)),
        "columns": list(df.columns),
        "missing_values_for_in_fold_imputation": missing_after_norm,
        "numeric_features": spec["numeric_features"],
        "categorical_features": spec["categorical_features"],
        "sensitive_attributes_excluded_by_default": spec["sensitive_cols"],
        "target_distribution": {
            "stay_0": stay_count,
            "churn_1": churn_count,
            "churn_rate": round(churn_count / max(len(df), 1), 6),
        },
        "has_monthly_charges": bool(spec["has_monthly_charges"]),
        "leakage_note": (
            "No scaling, encoding, imputation, feature selection, or oversampling is performed "
            "in prepare_dataset.py. Those transformations are fitted strictly inside training folds."
        ),
    }

    meta_out = METADATA_DATA_DIR / f"{dataset_id}_prepared.json"
    meta_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"[{dataset_id}] Prepared {len(df)} rows (dropped {dropped_dups} dups, {missing_target} missing target), "
        f"churn={churn_count} ({summary['target_distribution']['churn_rate']:.2%}), "
        f"missing_for_imputer={missing_after_norm}"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare normalized datasets for ChurnInsight AI.")
    parser.add_argument("--dataset", choices=["all", "telecom", "ibm_telco"], default="all")
    args = parser.parse_args()
    targets = ["telecom", "ibm_telco"] if args.dataset == "all" else [args.dataset]
    for ds in targets:
        prepare_dataset(ds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
