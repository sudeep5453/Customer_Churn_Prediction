# Model Card — ChurnInsight AI

## Model Details
- **Platform**: ChurnInsight AI — Customer Churn Prediction Model Using Explainable Machine Learning
- **Version Scheme**: `<dataset_id>-v<YYYYMMDDHHMMSS>` stored inside `artifacts/<dataset_id>/model_metadata.json`
- **Active Models (Default Selection via Out-of-Fold Validation Composite Score)**:
  - **Telecom (`telecom`)**: `XGBoost (Optuna Tuned, Sigmoid Calibrated)` — `decision_threshold=0.445` (version `telecom-v20261230070734`)
  - **IBM Telco (`ibm_telco`)**: `XGBoost (Paper Baseline)` — `decision_threshold=0.335` (version `ibm_telco-v20261230071108`)
- **Alternative Validated Candidates**: Logistic Regression, Decision Tree, Random Forest, XGBoost (Paper Baseline / Optuna Tuned), LightGBM, CatBoost, Gradient Boosting, Extra Trees (all persisted under `artifacts/<dataset_id>/candidates/`).
- **Random Seed**: `42` | **Split**: Stratified 70% train / 30% untouched test | **CV**: 5-fold stratified CV inside training split.

## Intended Use
- **Primary use**: Decision-support triage for customer retention teams (identify at-risk accounts, inspect SHAP/LIME feature associations, test editable retention scenarios, and prioritize outreach).
- **Out-of-scope**: Fully automated punitive actions (e.g., terminating accounts, altering credit terms, or denying service without human review); causal inference claims.

## Training & Evaluation Data
- **Telecom (OpenML 40701)**: 5,000 rows (3,500 train / 1,500 untouched test), 14.14% churn. `phone_number` excluded.
- **IBM Telco**: 7,043 raw → 7,021 deduplicated rows (4,914 train / 2,107 untouched test), 26.45% churn. `customerID` excluded; `gender`, `senior_citizen`, `partner`, `dependents` excluded from deployed model features by default and audited post-hoc for fairness.

## Untouched Test Set Performance

### Telecom (`telecom`, 1,500 test records)
| Model | Thr | Acc | Prec | Recall | F1 | ROC-AUC | PR-AUC | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.570 | 0.8727 | 0.5327 | 0.8066 | 0.6417 | 0.8788 | 0.5489 | 0.1260 |
| Decision Tree | 0.895 | 0.9787 | 0.9891 | 0.8585 | 0.9192 | 0.9212 | 0.8830 | 0.0406 |
| Random Forest (Cal.) | 0.440 | 0.9793 | 0.9840 | 0.8679 | 0.9223 | 0.9313 | 0.9102 | 0.0216 |
| XGBoost (Paper Baseline) | 0.300 | 0.9833 | 1.0000 | 0.8821 | 0.9373 | 0.9380 | 0.9153 | 0.0202 |
| **XGBoost (Optuna Tuned, Cal.) ★** | **0.445** | **0.9827** | **1.0000** | **0.8774** | **0.9347** | **0.9365** | **0.9145** | **0.0174** |
| LightGBM | 0.550 | 0.9787 | 0.9839 | 0.8632 | 0.9196 | 0.9377 | 0.9087 | 0.0212 |
| CatBoost | 0.525 | 0.9813 | 0.9842 | 0.8821 | 0.9303 | 0.9384 | 0.9155 | 0.0211 |
| Gradient Boosting | 0.550 | 0.9807 | 0.9893 | 0.8726 | 0.9273 | 0.9304 | 0.9051 | 0.0196 |
| Extra Trees | 0.515 | 0.9513 | 0.8492 | 0.7972 | 0.8224 | 0.9414 | 0.8777 | 0.0558 |

### IBM Telco (`ibm_telco`, 2,107 test records)
| Model | Thr | Acc | Prec | Recall | F1 | ROC-AUC | PR-AUC | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.575 | 0.7674 | 0.5446 | 0.7343 | 0.6254 | 0.8493 | 0.6749 | 0.1635 |
| Decision Tree | 0.535 | 0.7086 | 0.4664 | 0.7110 | 0.5633 | 0.7933 | 0.5591 | 0.1863 |
| Random Forest (Cal.) | 0.270 | 0.7736 | 0.5528 | 0.7522 | 0.6373 | 0.8454 | 0.6622 | 0.1358 |
| **XGBoost (Paper Baseline) ★** | **0.335** | **0.7470** | **0.5134** | **0.8241** | **0.6327** | **0.8497** | **0.6713** | **0.1369** |
| XGBoost (Optuna Tuned, Cal.) | 0.365 | 0.7879 | 0.5849 | 0.6804 | 0.6290 | 0.8514 | 0.6799 | 0.1335 |
| LightGBM (Cal.) | 0.305 | 0.7494 | 0.5175 | 0.7702 | 0.6190 | 0.8400 | 0.6502 | 0.1383 |
| CatBoost (Cal.) | 0.300 | 0.7703 | 0.5486 | 0.7397 | 0.6300 | 0.8466 | 0.6622 | 0.1357 |
| Gradient Boosting | 0.265 | 0.7480 | 0.5156 | 0.7738 | 0.6188 | 0.8427 | 0.6574 | 0.1368 |
| Extra Trees | 0.375 | 0.7532 | 0.5244 | 0.7145 | 0.6049 | 0.8218 | 0.6165 | 0.1530 |

*Note:* The IBM Telco dataset is substantially noisier / less separable than OpenML 40701; therefore ~0.85 ROC-AUC / ~0.68 PR-AUC / ~0.63–0.64 F1 represents realistic, strong generalization rather than artificially inflated accuracy. Admins may switch to `xgboost_tuned` for higher precision (58.5% vs 51.3%) and lowest Brier score (0.1335), or keep `xgboost_baseline` for higher churn recall (82.4%).

## Ethical Considerations & Limitations
- Cross-sectional snapshot datasets lack true longitudinal timestamps; drift and temporal generalization cannot be empirically guaranteed without fresh production cohorts.
- SHAP `TreeExplainer` attributions reflect **statistical model associations** (often in base-estimator log-odds space when sigmoid calibration is applied), not causal effects.
- On `telecom`, period usage charges do not constitute verified monthly subscription MRR; revenue exposure is intentionally withheld as unavailable.
