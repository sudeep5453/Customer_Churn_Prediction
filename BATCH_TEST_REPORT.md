# Batch Prediction Verification Report — ChurnInsight AI v2.0

All batch tests ran against the live FastAPI endpoint (`POST /api/predict/batch`) with **chunk size = 500 records** and **strict separation from training data** (`tests/fixtures/`).

## Fixtures Tested

| Fixture File | Origin | Total Rows | Valid Scored | Failed Isolated | Chunks | Last Chunk Size | Result |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `ibm_telco_batch_20.csv` | Real supplied file (`Downloads`) | 20 | **20** | 0 | 1 | 20 | **PASS** |
| `ibm_telco_batch_20.xlsx` | Converted XLSX variant of supplied file | 20 | **20** | 0 | 1 | 20 | **PASS** |
| `telecom_usage_batch_20.csv` | Real supplied file (`Downloads`) | 20 | **20** | 0 | 1 | 20 | **PASS** |
| `ibm_telco_batch_5001.csv` | **Synthetic test fixture** (repeated + jittered for chunk stress test; NEVER used in training) | **5,001** | **5,001** | 0 | **11** | **1** | **PASS (`433.88 ms`)** |
| `ibm_telco_batch_invalid.csv` | **Synthetic test fixture** (blank row, `NOT_A_NUMBER`, `tenure=-999`) | 5 | **2** | **3** | 1 | 2 | **PASS (partial success)** |

## 5,001-Row Chunk Verification
- Chunk layout verified: `10 × 500` rows + **`1` final incomplete chunk (`1` row)** = **`5,001` records total**.
- Total live HTTP inference + transform duration: **`433.88 ms`** (~**11,526 rows/sec** vectorized inference on CPU!).
- Verified specialized exports returned HTTP 200: `all_csv`, `high_risk_csv`, `critical_risk_csv`, `failed_csv`, `recommendations_csv`, and `full_xlsx`.
- Verified **no classification accuracy is fabricated** on unlabeled batch uploads (`accuracy_note` explicitly returned in API & UI).
