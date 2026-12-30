# Project Report — ChurnInsight AI

**Title:** Customer Churn Prediction Model Using Explainable Machine Learning (*ChurnInsight AI — Predict. Explain. Retain.*)  
**Institution:** Vasireddy Venkatadri Institute of Technology (Autonomous), Nambur, Guntur, Andhra Pradesh – 522 508  
**Department:** Department of Artificial Intelligence and Data Science  
**Batch No:** A01  
**Team:** B. Venkateswarlu (`23BQ1A5417`), Ch. Ratnanjali Sumedha (`23BQ1A5423`), D. Rajya Lakshmi (`23BQ1A5426`), G. Rajkumar (`23BQ1A5434`), G. Sreemanth (`23BQ1A5437`)  
**Guide & HoD:** Dr. T Sudhir, Professor and HoD

---

## 1. Abstract
Customer churn poses a major revenue threat for subscription businesses because acquiring a new customer typically costs five times more than retaining an existing one. **ChurnInsight AI** is an end-to-end, full-stack, explainable machine learning platform that predicts customer churn probability across two independent benchmark datasets (Telecom OpenML 40701 and IBM Telco Customer Churn), interprets individual and global model predictions using **SHAP** and **LIME**, quantifies financial exposure where verified billing data exists, supports interactive **What-If** scenario simulation, and delivers prioritized retention recommendations.

## 2. Introduction & Problem Statement
Traditional reactive churn handling detects attrition only after cancellation occurs. Black-box classifiers achieve strong predictive accuracy yet lack transparency, undermining analyst trust and regulatory auditability. We address two coupled objectives:
1. Accurate, leak-free, well-calibrated churn probability estimation across imbalanced telecom datasets.
2. Transparent, human-understandable local and global explanations paired with actionable retention workflows.

## 3. Existing System & Limitations
- Reactive spreadsheet tracking without early-warning risk scoring.
- Single-metric accuracy reporting that masks poor minority-class churn recall.
- Lack of explanation tools (`SHAP` / `LIME`), leaving stakeholders blind to risk drivers.
- No operational bridge between predictions, scenario testing, campaign tracking, or fairness auditing.

## 4. Proposed System & Advantages
ChurnInsight AI integrates a zero-leakage scikit-learn/XGBoost/Optuna ML pipeline, dual XAI (`SHAP TreeExplainer` + `LIME TabularExplainer` + Permutation Importance + PDP/ICE), a FastAPI + SQLAlchemy backend (17 normalized tables, Argon2 + JWT RBAC, background training worker), and a 26-page responsive React + TypeScript SaaS platform.

## 5. Literature Survey
Building directly on **Maan & Maan (2023)** (*Customer Churn Prediction Model using Explainable Machine learning*, IJCST 11(1), pp. 33–38, `arXiv:2303.00960v1`), and related literature surveyed therein (Wei & Chiu 2002; Burez & Van den Poel; Xie et al. 2009; Ning Lu et al. 2014; Lalwani et al. 2021; Konstantinov & Utkin 2021; Rodríguez-Pérez & Bajorath 2020), our system reproduces the paper's four mandatory classifiers and initial XGBoost configuration while extending the work with:
- Dual independent benchmark datasets (`telecom` and `ibm_telco`).
- Strict zero-leakage pipelines + Optuna 5-fold stratified CV + probability calibration + out-of-fold threshold tuning.
- Four additional ensemble algorithms (`LightGBM`, `CatBoost`, `Gradient Boosting`, `Extra Trees`).
- Side-by-side **SHAP vs LIME** comparison, PDP/ICE curves, fairness slice auditing, PSI drift monitoring, and a full-stack enterprise web application.

## 6. Software & Hardware Requirements
- **Software**: Python 3.11+, FastAPI, SQLAlchemy, Alembic, Scikit-learn 1.8, XGBoost 3.2, LightGBM 4.7, CatBoost 1.2, Optuna 5.1, SHAP 0.51, LIME 0.2, React 18, TypeScript, Vite, Tailwind CSS, Recharts, Plotly.js, Framer Motion, Docker Compose, PostgreSQL 16 (prod) / SQLite (dev).
- **Hardware**: CPU-compatible (4+ cores, 8 GB+ RAM recommended; GPU optional).

## 7. System Architecture & Design Diagrams
See [SYSTEM_ARCHITECTURE.md](./SYSTEM_ARCHITECTURE.md) for Mermaid Flowchart, DFD, Sequence Diagram, ER Diagram, UML Class Diagram, and Use Case Diagram.

## 8. Dataset Descriptions & Preprocessing Methodology
See [DATASET_DOCUMENTATION.md](./DATASET_DOCUMENTATION.md). Key rigor highlights:
- `telecom`: 5,000 rows, 14.14% churn, `phone_number` excluded.
- `ibm_telco`: 7,043 raw → 7,021 deduplicated rows (22 duplicate feature rows removed), 26.45% churn, 11 blank `total_charges` flagged as `total_charges_was_blank`, 4 sensitive demographic columns excluded by default from predictions.
- Strict 70% train / 30% untouched test stratified split (`random_state=42`). All imputers, scalers, encoders, class weights, Optuna tuning, calibration, and threshold selection fit strictly inside the training partition.

## 9. Mathematical Evaluation Metrics
- $\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}$
- $\text{Precision} = \frac{TP}{TP + FP}$, $\text{Recall} = \frac{TP}{TP + FN}$, $F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$
- $\text{Specificity} = \frac{TN}{TN + FP}$, $\text{Balanced Accuracy} = \frac{\text{Recall} + \text{Specificity}}{2}$
- $\text{MCC} = \frac{TP \cdot TN - FP \cdot FN}{\sqrt{(TP+FP)(TP+FN)(TN+FP)(TN+FN)}}$
- $\text{Brier Score} = \frac{1}{N} \sum_{i=1}^{N} (p_i - y_i)^2$, $\text{Log Loss} = -\frac{1}{N}\sum_{i=1}^{N}\left[y_i \log p_i + (1-y_i)\log(1-p_i)\right]$
- ROC-AUC and Average Precision (PR-AUC) for threshold-independent ranking.

## 10. Explainable AI Methodology (SHAP & LIME)
- **SHAP**: Computes additive Shapley contributions $\phi_j$ satisfying $f(x) = \phi_0 + \sum_{j=1}^M \phi_j$ via `TreeExplainer`, explicitly labeling whether contributions reside in log-odds (margin) or probability space.
- **LIME**: Fits a weighted local linear surrogate $g(z')$ in the neighborhood of instance $x$ using perturbed samples passed through the **same** fitted preprocessing pipeline and `predict_proba`, reporting local $R^2$ fidelity.

## 11. Experimental Results: Paper Benchmarks vs Reproduced Results

### 11.1 Original Research Paper Benchmarks (Maan & Maan, 2023 — NOT reproduced runs)
| Classifier | Table 2 Accuracy | Table 2 F1-Score |
| --- | ---: | ---: |
| Logistic Regression | 0.878 | 0.153 |
| Decision Tree | 0.922 | 0.614 |
| Random Forest | 0.954 | 0.796 |
| XGBoost Classifier | 0.962 | 0.836 |

*Scholarly note:* The original paper's prose also states AUC `0.79`, recall `0.83`, precision `0.54`, while Table 1 lists a separate 1,000-row report (accuracy `0.88`, churn precision `0.55`, recall `0.22`, F1 `0.32`). These discrepancies are preserved verbatim for academic transparency.

### 11.2 Locally Reproduced Results on Untouched 30% Test Partitions
Full CSV saved in [`reports/model_comparison.csv`](../reports/model_comparison.csv) and summarized in [MODEL_CARD.md](./MODEL_CARD.md). Highlights:
- **Telecom (`telecom`)**: Active **XGBoost (Optuna Tuned, Calibrated)** achieved **98.27% accuracy**, **100.00% precision**, **87.74% recall**, **93.47% F1**, **0.9365 ROC-AUC**, **0.9145 PR-AUC**, and **0.0174 Brier score** (exceeding all aspirational objectives!).
- **IBM Telco (`ibm_telco`)**: Active **XGBoost (Paper Baseline)** achieved **74.70% accuracy**, **51.34% precision**, **82.41% recall**, **63.27% F1**, **0.8497 ROC-AUC**, and **0.6713 PR-AUC**. **XGBoost (Optuna Tuned, Calibrated)** achieved **78.79% accuracy**, **0.8514 ROC-AUC**, **0.6799 PR-AUC**, and **0.1335 Brier score** (available for one-click admin activation).

## 12. Limitations & Future Enhancements
- Snapshot datasets lack timestamped longitudinal trajectories (preventing true temporal splits or real historical trendlines).
- Statistical associations from SHAP/LIME do not prove causal mechanisms.
- Future enhancements: uplift modeling for treatment-effect estimation, survival analysis for time-to-churn, adversarial debiasing extensions, and streaming event ingestion (Kafka/Redis).

## 13. Conclusion
ChurnInsight AI successfully bridges academic explainable churn research and production-ready SaaS engineering, delivering honest, verified metrics, dual interpretability, actionable retention workflows, and full reproducibility.

## 14. References
1. Maan, J., & Maan, H. (2023). *Customer Churn Prediction Model using Explainable Machine learning*. IJCST, 11(1), 33–38. `arXiv:2303.00960v1`.
2. Lundberg, S. M., & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions*. NeurIPS.
3. Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). *"Why Should I Trust You?": Explaining the Predictions of Any Classifier*. KDD.
4. Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. KDD.
5. OpenML Dataset 40701 (`churn`): https://www.openml.org/search?type=data&id=40701
6. IBM Telco Customer Churn: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
