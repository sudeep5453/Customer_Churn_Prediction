# ChurnInsight AI — Reproduced Experimental Results Summary

Generated UTC: `2026-12-30T08:00:14.169671+00:00`

> All metrics below are **measured on untouched 30% stratified test partitions** (`random_state=42`).
> Original research paper benchmarks are explicitly separated below for transparency.

## Original Research Paper Reference Benchmarks (Maan & Maan, 2023)

Citation: Maan, J., & Maan, H. (2023). Customer Churn Prediction Model using Explainable Machine learning. International Journal of Computer Science Trends and Technology (IJCST), 11(1), 33-38. arXiv:2303.00960v1.

| Classifier | Paper Table 2 Accuracy | Paper Table 2 F1 |
| --- | ---: | ---: |
| Logistic Regression | 0.878 | 0.153 |
| Decision Tree | 0.922 | 0.614 |
| Random Forest | 0.954 | 0.796 |
| Xgboost | 0.962 | 0.836 |

Note: The paper prose below Table 2 reports AUC=0.79, Recall=0.83, Precision=0.54 while Table 1 shows a separate classification report on support=1000 (accuracy=0.88, churn precision=0.55, recall=0.22, F1=0.32). These are original paper figures and are clearly separated from our reproduced results.

## Dataset `telecom` — Telecom Customer Churn (OpenML 40701)

- **Active/Selected Model**: HistGradientBoosting (`hist_gradient_boosting`)
- **Model Version**: `telecom-v20261230075012`
- **Split**: 3500 train (70%) / 1500 untouched test (30%)
- **Test Churn Rate**: 14.13%
- **Majority-Class Baseline**: Acc=0.8587, F1=0.0000, PR-AUC=0.1413
- **Selection Rationale**: Selected HistGradientBoosting strictly via out-of-fold validation composite ranking (33% F1 + 27% PR-AUC + 18% Recall + 12% ROC-AUC + 10% Calibration): val F1=0.9180, val PR-AUC=0.8979, val Recall=0.8485, val Brier=0.0215, val ECE=0.0027. Final 30% test set remained untouched throughout tuning, calibration, and selection.

| Model | Thr | Acc | Prec | Recall | F1 | ROC-AUC | PR-AUC | Brier | MCC | CV F1 (mean±std) | Train (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.555 | 0.8687 | 0.5225 | 0.8208 | 0.6385 | 0.8781 | 0.5545 | 0.1250 | 0.5845 | 0.6175±0.0359 | 3.6 |
| Decision Tree | 0.895 | 0.9793 | 0.9892 | 0.8632 | 0.9219 | 0.9253 | 0.8887 | 0.0398 | 0.9129 | 0.8993±0.0281 | 3.2 |
| Random Forest | 0.430 | 0.9793 | 0.9892 | 0.8632 | 0.9219 | 0.9367 | 0.9045 | 0.0198 | 0.9129 | 0.9041±0.0262 | 55.2 |
| XGBoost (Paper Baseline) | 0.395 | 0.9833 | 1.0000 | 0.8821 | 0.9373 | 0.9382 | 0.9122 | 0.0166 | 0.9302 | 0.9159±0.0204 | 12.9 |
| XGBoost (Optuna Tuned) | 0.460 | 0.9820 | 1.0000 | 0.8726 | 0.9320 | 0.9437 | 0.9138 | 0.0173 | 0.9245 | 0.9147±0.0221 | 62.4 |
| LightGBM | 0.375 | 0.9780 | 0.9735 | 0.8679 | 0.9177 | 0.9358 | 0.9090 | 0.0206 | 0.9070 | 0.9128±0.0199 | 31.9 |
| CatBoost | 0.370 | 0.9807 | 0.9791 | 0.8821 | 0.9280 | 0.9395 | 0.9131 | 0.0178 | 0.9186 | 0.9159±0.0208 | 70.8 |
| Extra Trees | 0.500 | 0.9487 | 0.8358 | 0.7925 | 0.8136 | 0.9393 | 0.8755 | 0.0565 | 0.7842 | 0.7968±0.0196 | 11.8 |
| Gradient Boosting | 0.450 | 0.9807 | 0.9893 | 0.8726 | 0.9273 | 0.9332 | 0.9094 | 0.0194 | 0.9186 | 0.9161±0.0227 | 65.7 |
| HistGradientBoosting ★ | 0.415 | 0.9827 | 1.0000 | 0.8774 | 0.9347 | 0.9423 | 0.9219 | 0.0172 | 0.9274 | 0.9107±0.0160 | 59.4 |
| Soft Voting Ensemble | 0.385 | 0.9800 | 0.9892 | 0.8679 | 0.9246 | 0.9351 | 0.9074 | 0.0186 | 0.9157 | 0.9123±0.0178 | 56.7 |
| Stacking Ensemble | 0.615 | 0.9820 | 1.0000 | 0.8726 | 0.9320 | 0.9335 | 0.9103 | 0.0182 | 0.9245 | 0.9087±0.0155 | 113.5 |

## Dataset `ibm_telco` — IBM Telco Customer Churn

- **Active/Selected Model**: XGBoost (Paper Baseline) (`xgboost_baseline`)
- **Model Version**: `ibm_telco-v20261230075926`
- **Split**: 4914 train (70%) / 2107 untouched test (30%)
- **Test Churn Rate**: 26.44%
- **Majority-Class Baseline**: Acc=0.7356, F1=0.0000, PR-AUC=0.2644
- **Selection Rationale**: Selected XGBoost (Paper Baseline) strictly via out-of-fold validation composite ranking (33% F1 + 27% PR-AUC + 18% Recall + 12% ROC-AUC + 10% Calibration): val F1=0.6383, val PR-AUC=0.6441, val Recall=0.7685, val Brier=0.1355, val ECE=0.0126. Final 30% test set remained untouched throughout tuning, calibration, and selection.

| Model | Thr | Acc | Prec | Recall | F1 | ROC-AUC | PR-AUC | Brier | MCC | CV F1 (mean±std) | Train (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.635 | 0.7845 | 0.5816 | 0.6589 | 0.6178 | 0.8495 | 0.6721 | 0.1634 | 0.4704 | 0.6344±0.0235 | 3.1 |
| Decision Tree | 0.535 | 0.7081 | 0.4660 | 0.7145 | 0.5641 | 0.7954 | 0.5615 | 0.1863 | 0.3776 | 0.5924±0.0298 | 2.9 |
| Random Forest | 0.335 | 0.7836 | 0.5714 | 0.7253 | 0.6392 | 0.8469 | 0.6657 | 0.1347 | 0.4948 | 0.6271±0.0229 | 49.4 |
| XGBoost (Paper Baseline) ★ | 0.300 | 0.7784 | 0.5600 | 0.7540 | 0.6427 | 0.8499 | 0.6694 | 0.1333 | 0.4984 | 0.6326±0.0352 | 11.9 |
| XGBoost (Optuna Tuned) | 0.355 | 0.7869 | 0.5828 | 0.6822 | 0.6286 | 0.8534 | 0.6789 | 0.1308 | 0.4834 | 0.6327±0.0330 | 91.6 |
| LightGBM | 0.310 | 0.7570 | 0.5278 | 0.7666 | 0.6252 | 0.8390 | 0.6435 | 0.1382 | 0.4716 | 0.6175±0.0345 | 17.2 |
| CatBoost | 0.305 | 0.7636 | 0.5373 | 0.7630 | 0.6306 | 0.8464 | 0.6612 | 0.1350 | 0.4798 | 0.6205±0.0249 | 68.4 |
| Extra Trees | 0.385 | 0.7527 | 0.5236 | 0.7163 | 0.6050 | 0.8199 | 0.6152 | 0.1543 | 0.4425 | 0.6066±0.0190 | 12.5 |
| Gradient Boosting | 0.245 | 0.7475 | 0.5145 | 0.7971 | 0.6254 | 0.8420 | 0.6549 | 0.1369 | 0.4724 | 0.6168±0.0251 | 38.9 |
| HistGradientBoosting | 0.300 | 0.7589 | 0.5297 | 0.7846 | 0.6324 | 0.8423 | 0.6533 | 0.1368 | 0.4827 | 0.6153±0.0402 | 62.8 |
| Soft Voting Ensemble | 0.320 | 0.7736 | 0.5551 | 0.7235 | 0.6282 | 0.8507 | 0.6717 | 0.1330 | 0.4780 | 0.6293±0.0304 | 44.2 |
| Stacking Ensemble | 0.295 | 0.7651 | 0.5395 | 0.7594 | 0.6309 | 0.8534 | 0.6838 | 0.1326 | 0.4804 | 0.6340±0.0224 | 109.6 |
