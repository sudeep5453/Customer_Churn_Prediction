# Model Performance Report — ChurnInsight AI v2.0

All results measured on **untouched stratified 30% test partitions** (`random_state=42`). Zero test-set leakage during feature engineering, Optuna tuning (60 trials, `MedianPruner`, 5-fold CV), 3-way calibration, or threshold optimization.

Full 34-column CSV: [`MODEL_COMPARISON.csv`](MODEL_COMPARISON.csv)

## 1. Feature Engineering Ablation (3-Fold Training CV, Uncalibrated XGBoost)

| Dataset | Raw Only CV F1 | Engineered CV F1 | Delta | Raw CV ROC-AUC | Eng. CV ROC-AUC | Interpretation |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`telecom`** | 0.8194 | **0.9047** | **+8.53 pp** | 0.9105 | **0.9215** | Derived total call charge/minutes & intl interaction strongly lift separability. |
| **`ibm_telco`** | **0.6348** | 0.6299 | −0.49 pp | **0.8431** | 0.8395 | Raw features already capture nearly all linear/additive signal; slight ECE gain (`0.1291 → 0.1245`). Documented transparently. |

## 2. Telecom Dataset (`telecom`, 1,500 untouched test rows)

| Model | Cal. | Thr | Acc | Prec | Recall | Spec | F1 | ROC-AUC | PR-AUC | Bal Acc | Kappa | Brier | ECE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | raw | 0.555 | 0.8687 | 0.5225 | 0.8208 | 0.8766 | 0.6385 | 0.8781 | 0.5545 | 0.8487 | 0.5631 | 0.1250 | 0.1853 |
| Decision Tree | raw | 0.895 | 0.9793 | 0.9892 | 0.8632 | 0.9984 | 0.9219 | 0.9253 | 0.8887 | 0.9308 | 0.9101 | 0.0398 | 0.0848 |
| Random Forest | isotonic | 0.430 | 0.9793 | 0.9892 | 0.8632 | 0.9984 | 0.9219 | 0.9367 | 0.9045 | 0.9308 | 0.9101 | 0.0198 | 0.0070 |
| XGBoost (Paper Baseline) | isotonic | 0.395 | 0.9833 | 1.0000 | 0.8821 | 1.0000 | 0.9373 | 0.9382 | 0.9122 | 0.9410 | 0.9278 | 0.0166 | 0.0051 |
| XGBoost (Optuna Tuned) | isotonic | 0.460 | 0.9820 | 1.0000 | 0.8726 | 1.0000 | 0.9320 | 0.9437 | 0.9138 | 0.9363 | 0.9217 | 0.0173 | 0.0056 |
| LightGBM | isotonic | 0.375 | 0.9780 | 0.9735 | 0.8679 | 0.9961 | 0.9177 | 0.9358 | 0.9090 | 0.9320 | 0.9051 | 0.0206 | 0.0051 |
| CatBoost | isotonic | 0.370 | 0.9807 | 0.9791 | 0.8821 | 0.9969 | 0.9280 | 0.9395 | 0.9131 | 0.9395 | 0.9169 | 0.0178 | 0.0064 |
| Extra Trees | raw | 0.500 | 0.9487 | 0.8358 | 0.7925 | 0.9744 | 0.8136 | 0.9393 | 0.8755 | 0.8834 | 0.7838 | 0.0565 | 0.1105 |
| Gradient Boosting | raw | 0.450 | 0.9807 | 0.9893 | 0.8726 | 0.9984 | 0.9273 | 0.9332 | 0.9094 | 0.9355 | 0.9162 | 0.0194 | 0.0062 |
| **HistGradientBoosting ★** | **isotonic** | **0.415** | **0.9827** | **1.0000** | **0.8774** | **1.0000** | **0.9347** | **0.9423** | **0.9219** | **0.9387** | **0.9247** | **0.0172** | **0.0068** |
| Soft Voting Ensemble | isotonic | 0.385 | 0.9800 | 0.9892 | 0.8679 | 0.9984 | 0.9246 | 0.9351 | 0.9074 | 0.9332 | 0.9132 | 0.0186 | 0.0045 |
| Stacking Ensemble | raw | 0.615 | 0.9820 | 1.0000 | 0.8726 | 1.0000 | 0.9320 | 0.9335 | 0.9103 | 0.9363 | 0.9217 | 0.0182 | 0.0088 |

**Aspirational Target Check (`telecom`)**: Accuracy ≥92–96% (**98.27% ✅**), Precision ≥85% (**100.00% ✅**), Recall ≥85% (**87.74% ✅**), F1 ≥85% (**93.47% ✅**), ROC-AUC ≥0.90 (**0.9423 ✅**), Balanced Accuracy ≥85% (**93.87% ✅**).

## 3. IBM Telco Dataset (`ibm_telco`, 2,107 untouched test rows)

| Model | Cal. | Thr | Acc | Prec | Recall | Spec | F1 | ROC-AUC | PR-AUC | Bal Acc | Kappa | Brier | ECE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | raw | 0.635 | 0.7845 | 0.5816 | 0.6589 | 0.8297 | 0.6178 | 0.8495 | 0.6721 | 0.7443 | 0.4686 | 0.1634 | 0.1484 |
| Decision Tree | raw | 0.535 | 0.7081 | 0.4660 | 0.7145 | 0.7058 | 0.5641 | 0.7954 | 0.5615 | 0.7102 | 0.3590 | 0.1863 | 0.1512 |
| Random Forest | isotonic | 0.335 | 0.7836 | 0.5714 | 0.7253 | 0.8045 | 0.6392 | 0.8469 | 0.6657 | 0.7649 | 0.4878 | 0.1347 | 0.0251 |
| **XGBoost (Paper Baseline) ★** | **isotonic** | **0.300** | **0.7784** | **0.5600** | **0.7540** | **0.7871** | **0.6427** | **0.8499** | **0.6694** | **0.7706** | **0.4871** | **0.1333** | **0.0158** |
| XGBoost (Optuna Tuned) | isotonic | 0.355 | 0.7869 | 0.5828 | 0.6822 | 0.8245 | 0.6286 | 0.8534 | 0.6789 | 0.7534 | 0.4805 | 0.1308 | 0.0152 |
| LightGBM | isotonic | 0.310 | 0.7570 | 0.5278 | 0.7666 | 0.7535 | 0.6252 | 0.8390 | 0.6435 | 0.7601 | 0.4543 | 0.1382 | 0.0241 |
| CatBoost | isotonic | 0.305 | 0.7636 | 0.5373 | 0.7630 | 0.7639 | 0.6306 | 0.8464 | 0.6612 | 0.7634 | 0.4644 | 0.1350 | 0.0245 |
| Extra Trees | raw | 0.385 | 0.7527 | 0.5236 | 0.7163 | 0.7658 | 0.6050 | 0.8199 | 0.6152 | 0.7411 | 0.4313 | 0.1543 | 0.0673 |
| Gradient Boosting | raw | 0.245 | 0.7475 | 0.5145 | 0.7971 | 0.7297 | 0.6254 | 0.8420 | 0.6549 | 0.7634 | 0.4480 | 0.1369 | 0.0232 |
| HistGradientBoosting | sigmoid | 0.300 | 0.7589 | 0.5297 | 0.7846 | 0.7497 | 0.6324 | 0.8423 | 0.6533 | 0.7671 | 0.4629 | 0.1368 | 0.0226 |
| Soft Voting Ensemble | isotonic | 0.320 | 0.7736 | 0.5551 | 0.7235 | 0.7916 | 0.6282 | 0.8507 | 0.6717 | 0.7576 | 0.4695 | 0.1330 | 0.0192 |
| Stacking Ensemble | raw | 0.295 | 0.7651 | 0.5395 | 0.7594 | 0.7671 | 0.6309 | 0.8534 | 0.6838 | 0.7633 | 0.4657 | 0.1326 | 0.0223 |

## 4. Before vs After Comparison (Equivalent Test Split)
- **`telecom`**: ROC-AUC `+0.0058`, PR-AUC `+0.0074`, Brier `−0.0002`, Accuracy/F1/Recall maintained at `98.27% / 93.47% / 87.74%`.
- **`ibm_telco`**: Accuracy **`+3.14 pp`** (`74.70% → 77.84%`), Precision **`+4.66 pp`** (`51.34% → 56.00%`), F1 **`+1.00 pp`** (`63.27% → 64.27%`), Brier **`−0.0036`** (`0.1369 → 0.1333`).
