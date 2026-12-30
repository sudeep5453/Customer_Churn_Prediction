# Data Directory — ChurnInsight AI

This directory stores the two **independent** customer churn benchmark datasets. They are **never concatenated**, because their feature schemas, units, and target populations differ fundamentally.

## Folder Structure

- `raw/` — Unmodified cached downloads (`telecom_churn.csv`, `ibm_telco_churn.csv`) and raw ARFF files.
- `processed/` — Cleaned, normalized, column-standardized datasets (`telecom_processed.csv`, `ibm_telco_processed.csv`) produced by `scripts/prepare_dataset.py` (with **no scaling, encoding, or oversampling**, preserving zero leakage before train/test splitting).
- `metadata/` — Provenance metadata, SHA-256 checksums, validation reports, and feature schema records.

## Supported Datasets

### 1. Telecom Customer Churn (`telecom`)
- **Source**: [OpenML Dataset 40701](https://www.openml.org/search?type=data&id=40701)
- **Expected records**: 5,000
- **Identifier handling**: Any `phone_number` / `phone` column is excluded from training features; opaque `customer_id` (`TEL-00001`…) is generated solely for tracking/UI.
- **Billing note**: Contains period-based usage charges (day/evening/night/international). Contractual recurring monthly subscription fees are **not** present and are never fabricated.

### 2. IBM Telco Customer Churn (`ibm_telco`)
- **Source**: [Kaggle blastchar/telco-customer-churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (public CSV mirror from IBM-Labs / IBM GitHub)
- **Expected records**: 7,043
- **Identifier handling**: `customerID` is excluded from model features and retained solely for customer lookup.
- **Data quality note**: `TotalCharges` contains 11 whitespace-only entries corresponding to new customers (`tenure = 0`); these are flagged as `total_charges_was_blank` and handled cleanly without dropping rows.
- **Demographic fairness note**: `gender`, `senior_citizen`, `partner`, and `dependents` are excluded from the default deployed model to reduce demographic bias risk, and retained strictly for fairness slice auditing (FPR, FNR, recall comparisons) and opt-in ablation studies.

## Reproducible Commands

```bash
python scripts/download_datasets.py
python scripts/validate_datasets.py
python scripts/prepare_dataset.py
```

Manual upload fallback (if offline):

```bash
python scripts/download_datasets.py --dataset telecom --manual-file /path/to/churn.csv
python scripts/download_datasets.py --dataset ibm_telco --manual-file /path/to/Telco-Customer-Churn.csv
```
