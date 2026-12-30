"""Automated dataset acquisition script for ChurnInsight AI.

Downloads:
1. Telecom Customer Churn (OpenML dataset ID 40701, expected 5,000 rows)
2. IBM Telco Customer Churn (public CSV, expected 7,043 rows)

Supports retries, timeouts, local caching, CSV/ARFF parsing, SHA-256 checksums,
provenance metadata, and manual file fallback without ever generating fake data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from scipy.io import arff

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.config import (
    DATASET_SPECS,
    METADATA_DATA_DIR,
    RAW_DATA_DIR,
    ensure_directories,
)

USER_AGENT = "ChurnInsight-AI-Dataset-Downloader/1.0"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_column_name(col: str) -> str:
    return col.strip().lower().replace("-", "_").replace(".", "").replace("?", "")


def canonicalize_columns(df: pd.DataFrame, dataset_id: str) -> tuple[pd.DataFrame, dict[str, str]]:
    aliases = DATASET_SPECS[dataset_id]["raw_column_aliases"]
    mapping: dict[str, str] = {}
    for col in df.columns:
        key_raw = col.strip().lower()
        key_norm = normalize_column_name(col)
        if key_raw in aliases:
            mapping[col] = aliases[key_raw]
        elif key_norm in aliases:
            mapping[col] = aliases[key_norm]
        else:
            mapping[col] = key_norm.replace(" ", "_")
    return df.rename(columns=mapping), mapping


def _decode_bytes_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].apply(
                lambda v: v.decode("utf-8").strip() if isinstance(v, (bytes, bytearray)) else (v.strip() if isinstance(v, str) else v)
            )
    return df


def _http_get_with_retry(url: str, timeout: int = 45, max_retries: int = 3) -> requests.Response:
    last_err: Exception | None = None
    headers = {"User-Agent": USER_AGENT}
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.get(url, headers=headers, timeout=timeout)
            resp.raise_for_status()
            return resp
        except Exception as exc:
            last_err = exc
            wait_s = min(2 ** attempt, 10)
            print(f"  [retry {attempt}/{max_retries}] Failed GET {url}: {exc}")
            if attempt < max_retries:
                time.sleep(wait_s)
    assert last_err is not None
    raise last_err


def _download_telecom_openml(timeout: int, max_retries: int) -> tuple[pd.DataFrame, str, str]:
    """Download OpenML dataset 40701 via sklearn.datasets.fetch_openml or OpenML REST API."""
    errors: list[str] = []

    # Primary: OpenML REST metadata -> direct ARFF download (fast, deterministic, avoids large cache quirks)
    try:
        meta_url = "https://www.openml.org/api/v1/json/data/40701"
        print(f"[telecom] Querying OpenML API metadata: {meta_url}")
        meta_resp = _http_get_with_retry(meta_url, timeout=timeout, max_retries=max_retries)
        meta_json = meta_resp.json()
        data_desc = meta_json.get("data_set_description", {})
        arff_url = data_desc.get("url")
        if arff_url:
            print(f"[telecom] Downloading ARFF from: {arff_url}")
            arff_resp = _http_get_with_retry(arff_url, timeout=timeout, max_retries=max_retries)
            raw_arff_path = RAW_DATA_DIR / "telecom_openml_40701.arff"
            raw_arff_path.write_bytes(arff_resp.content)
            data, _ = arff.loadarff(StringIO(arff_resp.content.decode("utf-8", errors="replace")))
            df = _decode_bytes_columns(pd.DataFrame(data))
            if len(df) > 0:
                return df, arff_url, "openml_rest_arff"
    except Exception as exc:
        errors.append(f"OpenML REST API failed: {exc}")
        print(f"[telecom] OpenML REST API attempt failed: {exc}")

    # Secondary: scikit-learn fetch_openml
    try:
        from sklearn.datasets import fetch_openml

        print("[telecom] Trying sklearn.datasets.fetch_openml(data_id=40701)...")
        bunch = fetch_openml(data_id=40701, as_frame=True, parser="auto")
        df = bunch.frame.copy()
        for col in df.select_dtypes(include=["category"]).columns:
            df[col] = df[col].astype(str)
        return _decode_bytes_columns(df), "openml://data_id/40701", "sklearn_fetch_openml"
    except Exception as exc:
        errors.append(f"sklearn fetch_openml failed: {exc}")
        print(f"[telecom] sklearn fetch_openml attempt failed: {exc}")

    # Tertiary: OpenML direct CSV download URL via parquet/data endpoints
    for fallback_url in (
        "https://www.openml.org/data/get_csv/4965302/churn.arff",
        "https://openml.org/data/v1/download/4965302/churn.arff",
    ):
        try:
            print(f"[telecom] Trying fallback URL: {fallback_url}")
            resp = _http_get_with_retry(fallback_url, timeout=timeout, max_retries=2)
            text = resp.content.decode("utf-8", errors="replace")
            if text.lstrip().startswith("@"):
                data, _ = arff.loadarff(StringIO(text))
                df = _decode_bytes_columns(pd.DataFrame(data))
            else:
                df = pd.read_csv(StringIO(text))
            if len(df) > 0:
                return df, fallback_url, "openml_fallback"
        except Exception as exc:
            errors.append(f"{fallback_url}: {exc}")

    raise RuntimeError(
        "Unable to download Telecom Customer Churn (OpenML 40701). "
        "No fake dataset was generated. Errors: " + " | ".join(errors) + ". "
        f"Manual fallback: place the CSV/ARFF file at {RAW_DATA_DIR / 'telecom_churn.csv'} and rerun with --manual-file."
    )


def _download_ibm_telco(timeout: int, max_retries: int) -> tuple[pd.DataFrame, str, str]:
    """Download IBM Telco Customer Churn CSV from public GitHub repositories."""
    urls = DATASET_SPECS["ibm_telco"]["download_urls"]
    errors: list[str] = []
    for url in urls:
        try:
            print(f"[ibm_telco] Downloading CSV from: {url}")
            resp = _http_get_with_retry(url, timeout=timeout, max_retries=max_retries)
            df = pd.read_csv(StringIO(resp.content.decode("utf-8", errors="replace")))
            if len(df) > 0 and len(df.columns) >= 15:
                return df, url, "github_public_csv"
            errors.append(f"{url}: unexpected shape {df.shape}")
        except Exception as exc:
            errors.append(f"{url}: {exc}")
            print(f"[ibm_telco] Failed {url}: {exc}")

    raise RuntimeError(
        "Unable to download IBM Telco Customer Churn dataset. "
        "No fake dataset was generated. Errors: " + " | ".join(errors) + ". "
        f"Manual fallback: place Telco-Customer-Churn.csv at {RAW_DATA_DIR / 'ibm_telco_churn.csv'} and rerun with --manual-file."
    )


def _load_manual_file(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Manual dataset file not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".arff":
        raw_text = path.read_text(encoding="utf-8", errors="replace")
        data, _ = arff.loadarff(StringIO(raw_text))
        return _decode_bytes_columns(pd.DataFrame(data))
    if suffix in (".csv", ".txt"):
        return pd.read_csv(path)
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(path)
    raise ValueError(f"Unsupported manual file format: {suffix}")


def _write_metadata(dataset_id: str, df: pd.DataFrame, raw_path: Path, source_url: str, method: str, col_map: dict[str, str]) -> dict[str, Any]:
    spec = DATASET_SPECS[dataset_id]
    missing = {c: int(df[c].isna().sum()) for c in df.columns if df[c].isna().sum() > 0}
    target_col = spec["target_col"]
    target_counts = df[target_col].astype(str).value_counts(dropna=False).to_dict() if target_col in df.columns else {}
    checksum = sha256_file(raw_path)
    metadata: dict[str, Any] = {
        "dataset_id": dataset_id,
        "display_name": spec["display_name"],
        "source_name": spec["source_name"],
        "source_url": spec["source_url"],
        "download_url": source_url,
        "acquisition_method": method,
        "license_info": spec["license_info"],
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_file": str(raw_path.relative_to(PROJECT_ROOT)),
        "sha256": checksum,
        "row_count": int(len(df)),
        "expected_rows": int(spec["expected_rows"]),
        "column_count": int(len(df.columns)),
        "duplicate_rows": int(df.duplicated().sum()),
        "columns": list(df.columns),
        "original_to_canonical_columns": col_map,
        "dtypes": {c: str(dt) for c, dt in df.dtypes.items()},
        "missing_values": missing,
        "target_column": target_col,
        "target_distribution_raw": target_counts,
        "has_monthly_charges": bool(spec["has_monthly_charges"]),
        "monthly_charge_note": spec["monthly_charge_note"],
    }
    meta_path = METADATA_DATA_DIR / f"{dataset_id}_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def acquire_dataset(
    dataset_id: str,
    force: bool = False,
    timeout: int = 45,
    max_retries: int = 3,
    manual_file: str | None = None,
) -> dict[str, Any]:
    ensure_directories()
    spec = DATASET_SPECS[dataset_id]
    raw_path = RAW_DATA_DIR / spec["raw_filename"]

    if manual_file:
        print(f"[{dataset_id}] Loading manual dataset from: {manual_file}")
        df = _load_manual_file(Path(manual_file))
        source_url = f"manual://{Path(manual_file).name}"
        method = "manual_upload"
    elif raw_path.exists() and not force:
        print(f"[{dataset_id}] Using cached raw file: {raw_path}")
        df = pd.read_csv(raw_path)
        meta_path = METADATA_DATA_DIR / f"{dataset_id}_metadata.json"
        if meta_path.exists():
            return json.loads(meta_path.read_text(encoding="utf-8"))
        source_url = spec["source_url"]
        method = "local_cache"
    else:
        if dataset_id == "telecom":
            df, source_url, method = _download_telecom_openml(timeout=timeout, max_retries=max_retries)
        elif dataset_id == "ibm_telco":
            df, source_url, method = _download_ibm_telco(timeout=timeout, max_retries=max_retries)
        else:
            raise ValueError(f"Unknown dataset id: {dataset_id}")

    df, col_map = canonicalize_columns(df, dataset_id)
    df.to_csv(raw_path, index=False)
    metadata = _write_metadata(dataset_id, df, raw_path, source_url, method, col_map)
    print(
        f"[{dataset_id}] Saved {metadata['row_count']} rows x {metadata['column_count']} cols "
        f"to {raw_path} (sha256={metadata['sha256'][:12]}...)"
    )
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download datasets for ChurnInsight AI.")
    parser.add_argument(
        "--dataset",
        choices=["all", "telecom", "ibm_telco"],
        default="all",
        help="Which dataset to download.",
    )
    parser.add_argument("--force", action="store_true", help="Re-download even if cached.")
    parser.add_argument("--timeout", type=int, default=45, help="HTTP timeout in seconds.")
    parser.add_argument("--retries", type=int, default=3, help="Max retry attempts per URL.")
    parser.add_argument("--manual-file", type=str, default=None, help="Manual CSV/ARFF/XLSX path (requires single --dataset).")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.manual_file and args.dataset == "all":
        print("ERROR: --manual-file requires --dataset telecom or --dataset ibm_telco", file=sys.stderr)
        return 2

    targets = ["telecom", "ibm_telco"] if args.dataset == "all" else [args.dataset]
    exit_code = 0
    for ds in targets:
        try:
            acquire_dataset(
                ds,
                force=args.force,
                timeout=args.timeout,
                max_retries=args.retries,
                manual_file=args.manual_file,
            )
        except Exception as exc:
            print(f"ERROR [{ds}]: {exc}", file=sys.stderr)
            exit_code = 1
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
