# ChurnInsight AI v2.0 — Predict Smarter. Explain Clearly. Retain Better.

Enterprise **Customer Churn Prediction & Explainable AI Retention Intelligence Platform** built with **FastAPI**, **React + TypeScript**, **Scikit-learn / XGBoost / LightGBM / CatBoost / Ensembles**, **Optuna**, **SHAP**, **LIME**, and **ReportLab PDF**.

Based on *Maan & Maan (2023), “Customer Churn Prediction Model using Explainable Machine learning”, IJCST 11(1), pp. 33–38 (`arXiv:2303.00960v1`)* and the academic project abstract from **Vasireddy Venkatadri Institute of Technology (Batch A01, Dept. of AI & Data Science)**.

## Key v2.0 Highlights
- **24 Genuine Trained Models** (12 algorithms × 2 independent datasets: `telecom` OpenML 40701 & `ibm_telco`), **60-trial Optuna tuning** with `MedianPruner`, **3-way Raw vs Platt vs Isotonic calibration**, **5-member bootstrap disagreement uncertainty**, and **OOD input detection**.
- **Enterprise UI (`#060914` / `#0C1222` / `#111827` / `#6366F1` / `#8B5CF6` / `#22D3EE`)**: 12-KPI filtered Executive Dashboard, animated SVG churn probability gauge, 22-metric Model Performance dashboard (incl. ECE, Kappa, FPR/FNR, threshold sweep, radar, before/after deltas), Revenue Risk redesign + Financial ROI Simulator, 7-export Batch Prediction center (verified on **5,001 rows / 11 chunks**), personalized 7-state Retention Action Plans, global search, and dark/light modes.
- **Dual XAI**: Aggregated original-feature SHAP (`TreeExplainer`), `LIME TabularExplainer`, SHAP vs LIME comparison, Permutation Importance, and PDP/ICE curves — transparently distinguishing statistical associations from causality.
- **PDF, Excel, CSV & JSON Reporting**: Live ReportLab PDF downloads (`executive`, `evaluation`, `revenue`, `customer`), Excel/CSV batch exports, PSI + Jensen-Shannon drift, live API telemetry, fairness slice auditing, and model rollback.

## Active Model Performance (Untouched 30% Test Split)

| Dataset | Active Model | Cal. | Thr | Acc | Prec | Recall | F1 | ROC-AUC | PR-AUC | Brier | ECE |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`telecom`** | **HistGradientBoosting** | isotonic | 0.415 | **98.27%** | **100.00%** | **87.74%** | **93.47%** | **0.9423** | **0.9219** | **0.0172** | **0.0068** |
| **`ibm_telco`** | **XGBoost (Paper Baseline)** | isotonic | 0.300 | **77.84%** | **56.00%** | **75.40%** | **64.27%** | **0.8499** | **0.6694** | **0.1333** | **0.0158** |

*Full 24-model matrix:* [`MODEL_COMPARISON.csv`](MODEL_COMPARISON.csv)

## Quick Start
```bash
# Reproducible ML training (fast=20, balanced=60, advanced=150 Optuna trials)
python scripts/bootstrap.py --mode balanced --include-optional

# Run Backend & Frontend locally
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
cd frontend && npm install && npm run dev

# Run full test suite (19 tests incl. 5,001-row batch stress test)
pytest tests/ -v

# Production Docker Compose (PostgreSQL 16 + FastAPI + Nginx)
docker compose up --build
```

- **App URL**: `http://127.0.0.1:5173`
- **API Docs**: `http://127.0.0.1:8000/docs`
- **Seeded local dev accounts** (override in production `.env`):
  - Admin: `admin@churninsight.ai` / `ChangeMe!Admin2026`
  - Analyst: `analyst@churninsight.ai` / `ChangeMe!Analyst2026`

## Upgrade Deliverables
- [`UPGRADE_REPORT.md`](UPGRADE_REPORT.md)
- [`MODEL_PERFORMANCE_REPORT.md`](MODEL_PERFORMANCE_REPORT.md)
- [`MODEL_COMPARISON.csv`](MODEL_COMPARISON.csv)
- [`CALIBRATION_REPORT.md`](CALIBRATION_REPORT.md)
- [`RECOMMENDATION_ENGINE_REPORT.md`](RECOMMENDATION_ENGINE_REPORT.md)
- [`REVENUE_RISK_METHODOLOGY.md`](REVENUE_RISK_METHODOLOGY.md)
- [`BUTTON_FUNCTIONALITY_AUDIT.md`](BUTTON_FUNCTIONALITY_AUDIT.md)
- [`BATCH_TEST_REPORT.md`](BATCH_TEST_REPORT.md)
- [`PERFORMANCE_REPORT.md`](PERFORMANCE_REPORT.md)
- [`TEST_RESULTS.md`](TEST_RESULTS.md)
