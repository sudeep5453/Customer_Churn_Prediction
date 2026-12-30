"""Validate downloaded raw datasets against ChurnInsight AI schemas and quality checks."""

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

from ml.config import DATASET_SPECS, METADATA_DATA_DIR, RAW_DATA_DIR, ensure_directories


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalize_target_preview(series: pd.Series) -> dict[str, int]:
    cleaned = series.astype(str).str.strip().str.lower().str.rstrip(".")
    mapping = {
        "1": 1, "1.0": 1, "true": 1, "yes": 1, "churn": 1,
        "0": 0, "0.0": 0, "false": 0, "no": 0, "stay": 0, "not churn": 0,
    }
    mapped = cleaned.map(mapping)
    return {
        "churn_1": int((mapped == 1).sum()),
        "stay_0": int((mapped == 0).sum()),
        "unrecognized": int(mapped.isna().sum()),
    }


def validate_dataset(dataset_id: str) -> dict[str, Any]:
    ensure_directories()
    spec = DATASET_SPECS[dataset_id]
    raw_path = RAW_DATA_DIR / spec["raw_filename"]
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Raw dataset missing: {raw_path}. Run `python scripts/download_datasets.py --dataset {dataset_id}` first."
        )

    df = pd.read_csv(raw_path)
    issues: list[str] = []
    warnings: list[str] = []

    required = spec["required_columns"]
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        issues.append(f"Missing required columns: {missing_cols}")

    row_count = int(len(df))
    expected_rows = int(spec["expected_rows"])
    if row_count == 0:
        issues.append("Dataset contains zero rows.")
    elif row_count != expected_rows:
        warnings.append(f"Row count {row_count} differs from expected {expected_rows}.")

    # Missing & blank-string analysis
    missing_counts: dict[str, int] = {}
    blank_counts: dict[str, int] = {}
    for col in df.columns:
        na_count = int(df[col].isna().sum())
        if na_count > 0:
            missing_counts[col] = na_count
        if df[col].dtype == object or str(df[col].dtype) == "string":
            blanks = int((df[col].astype(str).str.strip() == "").sum())
            if blanks > 0:
                blank_counts[col] = blanks
                warnings.append(f"Column '{col}' contains {blanks} blank/whitespace strings.")

    # Invalid numeric checks
    numeric_issues: dict[str, int] = {}
    for col in spec["numeric_features"]:
        if col in df.columns:
            coerced = pd.to_numeric(df[col], errors="coerce")
            invalid = int(coerced.isna().sum() - df[col].isna().sum())
            if invalid > 0:
                numeric_issues[col] = invalid
                warnings.append(f"Column '{col}' has {invalid} non-numeric entries requiring coercion/imputation.")
            neg_count = int((coerced.dropna() < 0).sum())
            if neg_count > 0:
                warnings.append(f"Column '{col}' has {neg_count} negative values.")

    duplicate_rows = int(df.duplicated().sum())
    if duplicate_rows > 0:
        warnings.append(f"Found {duplicate_rows} exact duplicate rows.")

    id_duplicates: dict[str, int] = {}
    for id_col in spec["id_cols"]:
        if id_col in df.columns:
            dup_id = int(df[id_col].duplicated().sum())
            if dup_id > 0:
                id_duplicates[id_col] = dup_id
                warnings.append(f"Identifier '{id_col}' has {dup_id} duplicate values.")

    target_col = spec["target_col"]
    target_stats: dict[str, Any] = {}
    if target_col in df.columns:
        preview = _normalize_target_preview(df[target_col])
        total_valid = preview["churn_1"] + preview["stay_0"]
        churn_rate = round(preview["churn_1"] / total_valid, 6) if total_valid else 0.0
        target_stats = {
            **preview,
            "total_valid": total_valid,
            "churn_rate": churn_rate,
            "imbalance_ratio": round(preview["stay_0"] / max(preview["churn_1"], 1), 3),
        }
        if preview["unrecognized"] > 0:
            issues.append(f"Target column '{target_col}' has {preview['unrecognized']} unrecognized values.")
    else:
        issues.append(f"Target column '{target_col}' not found.")

    # Verify checksum against metadata if present
    checksum = sha256_file(raw_path)
    meta_path = METADATA_DATA_DIR / f"{dataset_id}_metadata.json"
    checksum_matches: bool | None = None
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        checksum_matches = meta.get("sha256") == checksum
        if checksum_matches is False:
            warnings.append("SHA-256 checksum differs from original download metadata.")

    report: dict[str, Any] = {
        "dataset_id": dataset_id,
        "validated_at_utc": datetime.now(timezone.utc).isoformat(),
        "valid": len(issues) == 0,
        "raw_file": str(raw_path.relative_to(PROJECT_ROOT)),
        "sha256": checksum,
        "checksum_matches_metadata": checksum_matches,
        "row_count": row_count,
        "expected_rows": expected_rows,
        "column_count": int(len(df.columns)),
        "columns": list(df.columns),
        "missing_values": missing_counts,
        "blank_string_values": blank_counts,
        "non_numeric_in_numeric_cols": numeric_issues,
        "duplicate_rows": duplicate_rows,
        "duplicate_ids": id_duplicates,
        "target_stats": target_stats,
        "issues": issues,
        "warnings": warnings,
    }

    out_path = METADATA_DATA_DIR / f"{dataset_id}_validation.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    status = "PASS" if report["valid"] else "FAIL"
    print(
        f"[{dataset_id}] Validation {status}: {row_count} rows, {len(df.columns)} cols, "
        f"churn_rate={target_stats.get('churn_rate', 0):.2%}, "
        f"duplicates={duplicate_rows}, issues={len(issues)}, warnings={len(warnings)}"
    )
    for w in warnings:
        print(f"  WARN: {w}")
    for i in issues:
        print(f"  ERROR: {i}")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate raw datasets for ChurnInsight AI.")
    parser.add_argument("--dataset", choices=["all", "telecom", "ibm_telco"], default="all")
    args = parser.parse_args()
    targets = ["telecom", "ibm_telco"] if args.dataset == "all" else [args.dataset]
    ok = True
    for ds in targets:
        try:
            report = validate_dataset(ds)
            if not report["valid"]:
                ok = False
        except Exception as exc:
            print(f"ERROR [{ds}]: {exc}", file=sys.stderr)
            ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
