# ChurnInsight AI — Complete Premium Upgrade Report

**Tagline:** *Predict Smarter. Explain Clearly. Retain Better.*  
**Platform Version:** `2.0.0`  
**Upgrade Date:** `2026-12-30`

## Executive Summary
The existing ChurnInsight AI application was preserved and comprehensively upgraded across machine learning science, probability calibration, uncertainty estimation, explainable AI, retention workflow orchestration, revenue risk transparency, batch chunk processing, PDF reporting, security, and enterprise UI/UX.

## Summary of Implemented Upgrades

1. **Premium Enterprise UI Redesign**:
   - Upgraded design system: `#060914` main bg, `#0C1222` secondary bg, `#111827` cards, `#6366F1` primary indigo, `#8B5CF6` violet, `#22D3EE` AI cyan, `#243047` borders, **Plus Jakarta Sans / Inter / JetBrains Mono**, subtle neural grid background, selective glassmorphism, dark & light modes.
   - Reorganized collapsible sidebar into 6 sections (**Overview, Predictions, Explainable AI, Retention Intelligence, Machine Learning, System**), with breadcrumbs, live global search (`GET /api/search`), notifications popover, dataset selector, and theme switcher.
2. **Executive Dashboard (12 KPIs + Filters)**:
   - Displays Total Customers, Predicted Churners, Likely to Remain, Critical Risk, High Risk, Avg Churn Probability, Est. Monthly Exposure, Active Campaigns, Validated Accuracy, Churn Recall, Churn F1, and Calibration (`Brier / ECE`), plus Risk Donut, Probability Histogram, Contract/Plan/Tenure Risk Charts, Top Aggregated SHAP Drivers, Model Snapshot, and Segment/Risk/Contract filters.
3. **Dataset Quality Dashboard & Feature Engineering Ablation**:
   - Live completeness %, missing %, duplicates, outlier counts, checksums, and preprocessing steps.
   - Added `eve_usage_ratio`, `night_usage_ratio`, `account_length_group`, `has_streaming_bundle`, `has_autopay_billing`, `contract_commitment_tier` inside leak-free `ChurnFeatureEngineer`.
   - Measured 3-fold CV ablation strictly inside training data (see `MODEL_PERFORMANCE_REPORT.md`).
4. **Expanded 12-Algorithm ML Suite + 3-Way Calibration + Uncertainty + OOD**:
   - Added `HistGradientBoosting`, `Soft Voting Ensemble`, and `Stacking Ensemble` alongside the 9 prior models (**24 trained models total**, 60-trial Optuna with `MedianPruner`).
   - Implemented **Raw vs Platt (`sigmoid`) vs Isotonic** cross-validated calibration comparison using `Brier + 0.5·ECE`.
   - Added **5-member bootstrap uncertainty ensemble** (`uncertainty_models.joblib`) for real model-disagreement diagnostics and **OOD input profiler** (`ood_profile.joblib`).
   - Added **model rollback** snapshot history (`POST /api/models/{dataset_id}/rollback`).
5. **Revenue Risk Redesign & Financial ROI Simulator**:
   - Separated Total Observed MRR, Unweighted High-Risk MRR, Unweighted Critical-Risk MRR, and Probability-Weighted Monthly Billing Exposure, with explicit horizon disclaimer (`"Probability-weighted monthly billing exposure. Prediction horizon is not established."`), configurable currency symbol (`USD`, `EUR`, `GBP`, `INR` — no silent FX conversion), scatter plot, and zero-cost-safe Financial ROI Simulator (`POST /api/revenue/simulate`).
6. **Personalized Retention Action Plans & Strategy Config**:
   - Full DB-backed action workflow (`proposed`, `approved`, `assigned`, `in_progress`, `completed`, `rejected`, `follow_up_required`), department, timeframe, owner, configurable cost, SHAP support, and Strategy Config (`GET/PUT /api/strategy/config`).
7. **Batch Prediction (5,001-row Verified + 7 Exports)**:
   - Tested on real supplied CSVs (`ibm_telco_batch_20.csv`, `telecom_usage_batch_20.csv`) plus `ibm_telco_batch_20.xlsx`, `ibm_telco_batch_5001.csv` (**11 chunks, final 1-row chunk, 433.88 ms**), and `ibm_telco_batch_invalid.csv` (**3 bad rows isolated cleanly**).
8. **PDF Reporting, Monitoring & Customer CRUD**:
   - Added ReportLab PDF exports (`executive`, `evaluation`, `revenue`, `customer`), Jensen-Shannon Divergence + PSI drift + live API latency/error telemetry middleware, and authenticated Customer Create/Update/Delete (`POST/PATCH/DELETE /api/customers`).

## Before vs After Measured Highlights (Equivalent 70/30 Untouched Test Split)
- **`telecom`**: `XGBoost (Optuna Tuned, sigmoid)` → **`HistGradientBoosting (isotonic)`**
  - Accuracy: `98.27%` → `98.27%` (`0.00 pp`) | Precision: `100.00%` → `100.00%` | Recall: `87.74%` → `87.74%` | F1: `93.47%` → `93.47%`
  - **ROC-AUC**: `0.9365` → **`0.9423` (+0.0058)** | **PR-AUC**: `0.9145` → **`0.9219` (+0.0074)** | **Brier**: `0.0174` → **`0.0172` (−0.0002)** | **ECE**: **`0.0068`** | **Kappa**: **`0.9247`**
- **`ibm_telco`**: `XGBoost (Paper Baseline, raw)` → **`XGBoost (Paper Baseline, isotonic)`**
  - **Accuracy**: `74.70%` → **`77.84%` (+3.14 pp)** | **Precision**: `51.34%` → **`56.00%` (+4.66 pp)** | Recall: `82.41%` → `75.40%` (−7.01 pp) | **F1**: `63.27%` → **`64.27%` (+1.00 pp)**
  - **ROC-AUC**: `0.8497` → **`0.8499` (+0.0002)** | **Brier**: `0.1369` → **`0.1333` (−0.0036)** | **ECE**: **`0.0158`**
  - *Best alternative candidate on `ibm_telco`*: `XGBoost (Optuna Tuned, isotonic)` (`ROC-AUC 0.8534`, `Brier 0.1308`, `ECE 0.0152`, `Acc 78.69%`) and `Stacking Ensemble` (`PR-AUC 0.6838`, `ROC-AUC 0.8534`).

## Verification Summary
- **Pytest suite**: **19 / 19 passed** (`30.64s`, 1 benign loky Windows core-count warning).
- **Frontend build**: **`tsc -b && vite build` exited 0** (`30.63s`).
- **Live v2 HTTP smoke test**: **16 / 16 endpoints HTTP 200**, frontend HTTP 200, 5,001-row batch verified over HTTP in `433.88 ms`.
- **Known Environment Blocker**: Automated Chrome UI click-through could not attach because `DevToolsActivePort` was not enabled on Chrome (`chrome://inspect/#remote-debugging`).
