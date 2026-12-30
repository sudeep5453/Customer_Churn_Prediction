# Probability Calibration & Reliability Report — ChurnInsight AI v2.0

## Methodology
Inside the **70% training partition only** (3-fold out-of-fold cross-validation), three calibration options were evaluated per eligible classifier:
1. **Uncalibrated (raw)**
2. **Platt Scaling (`sigmoid`)** via `CalibratedClassifierCV`
3. **Isotonic Regression (`isotonic`)** via `CalibratedClassifierCV` (enabled only because training size ≥ 1,500 samples → ≥ 500 samples per calibration fold)

Selection criterion: minimize `OOF Brier Score + 0.5 × OOF ECE` while retaining `OOF PR-AUC >= raw_PR_AUC − 0.010`.

## Selected Active Model Calibration Results (OOF Training CV)

### `telecom` — `HistGradientBoosting` (Selected: **Isotonic**)
| Method | OOF Brier | OOF ECE | OOF Log Loss | OOF PR-AUC | OOF F1 | Optimal Thr |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Uncalibrated | 0.02488 | 0.01329 | 0.12449 | 0.89201 | 0.91089 | 0.895 |
| Platt (`sigmoid`) | 0.02271 | 0.01382 | 0.11846 | 0.89522 | 0.91821 | 0.290 |
| **Isotonic ★** | **0.02148** | **0.00268** | **0.10768** | **0.89786** | **0.91803** | **0.415** |

*Test set verification (`telecom`)*: Test Brier = **`0.0172`**, Test ECE = **`0.0068`** (0.68% average calibration gap).

### `ibm_telco` — `XGBoost (Paper Baseline)` (Selected: **Isotonic**)
| Method | OOF Brier | OOF ECE | OOF Log Loss | OOF PR-AUC | OOF F1 | Optimal Thr |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Uncalibrated | 0.14158 | 0.05062 | 0.43168 | 0.63856 | 0.63229 | 0.390 |
| Platt (`sigmoid`) | 0.13582 | 0.02458 | 0.42225 | 0.64608 | 0.63969 | 0.265 |
| **Isotonic ★** | **0.13550** | **0.01256** | **0.42662** | **0.64407** | **0.63834** | **0.300** |

*Test set verification (`ibm_telco`)*: Test Brier = **`0.1333`**, Test ECE = **`0.0158`** (1.58% average calibration gap).

## Uncertainty & Out-of-Distribution (OOD) Diagnostics
- **Bootstrap Ensemble Disagreement**: Every winning model ships with a 5-member bootstrap ensemble (`uncertainty_models.joblib`) trained strictly on the 70% training split, reporting `uncertainty_std` and `[min, max]` spread per prediction (labeled explicitly as model disagreement, not guaranteed probability intervals).
- **OOD Profiler (`ood_profile.joblib`)**: Flags out-of-range numeric values, `|z| > 3.5` extremes, unseen categorical levels, and missing fields — surfacing explicit `Caution` / `Moderate` reliability warnings in the UI and API.
- **Note on Raw Base vs Calibrated Probabilities**: When explaining an isotonic-calibrated model with `SHAP TreeExplainer`, SHAP explicitly labels its output space as `"base estimator log-odds (pre-calibration)"`.
