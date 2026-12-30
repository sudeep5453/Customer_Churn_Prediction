# Viva Voce Questions & Model Answers — ChurnInsight AI

1. **Why is retaining an existing customer emphasized over acquiring a new one?**
   Customer acquisition typically costs ~5× more than retaining an existing customer (Maan & Maan, 2023), and churn directly reduces recurring revenue and lifetime value.

2. **Why do you maintain two separate preprocessing pipelines and models instead of merging Telecom (OpenML 40701) and IBM Telco?**
   Their feature spaces, measurement units, and populations are incompatible (e.g., period call minutes/charges vs. contractual subscription flags and recurring monthly charges). Merging them would introduce massive artificial missingness and corrupt model semantics.

3. **Why is Accuracy alone misleading for customer churn prediction?**
   In imbalanced datasets (e.g., Telecom has only 14.14% churn), a naive majority-class model predicting "Stay" for everyone achieves ~85.9% accuracy with 0% recall and 0% F1 on actual churners. Therefore, we prioritize churn **F1-score**, **PR-AUC**, **Recall**, **ROC-AUC**, and **Brier calibration score**.

4. **How did you prevent data leakage?**
   We executed a stratified 70/30 split *before* any fitting. Imputers, `StandardScaler`, `OneHotEncoder`, class oversampling, Optuna hyperparameter tuning, probability calibration, and decision-threshold selection run strictly inside the 70% training partition / CV folds. The 30% test partition stays completely untouched until final reporting.

5. **What is the difference between the decision threshold and risk bands?**
   The **decision threshold** (e.g., 0.365–0.500, selected on out-of-fold validation predictions to optimize churn F1) determines the binary class (`Churn` vs `Retain`). **Risk bands** (Low `<30%`, Moderate `30–59%`, High `60–79%`, Critical `≥80%`) are operational triage tiers for prioritizing retention outreach.

6. **How do SHAP and LIME differ?**
   **SHAP** (`TreeExplainer`) computes exact/approximated game-theoretic Shapley additive attributions relative to a background distribution (log-odds space for gradient-boosted trees). **LIME** (`TabularExplainer`) fits a local sparse linear surrogate model to randomly perturbed instances around the customer (probability space) and reports an R² local fidelity score. Disagreements reflect sampling noise, discretization, and output-space differences.

7. **Do SHAP values prove why a customer churned?**
   No. They reveal **statistical associations** used by the model to arrive at its score, not proven causal effects. Retention teams must validate actions against business context and customer feedback.

8. **Why were `gender`, `senior_citizen`, `partner`, and `dependents` excluded from default IBM Telco predictions?**
   To reduce demographic bias risk in automated scoring (aligned with Maan & Maan 2023 future work on fairness), those columns are excluded from deployed features by default and retained strictly for post-hoc fairness slice auditing (FPR, FNR, and recall gaps).

9. **What are those 11 blank `TotalCharges` records in IBM Telco?**
   They correspond to brand-new customers with `tenure == 0` who have not yet completed a billed month. Instead of silently dropping them, we flag them with `total_charges_was_blank` and impute cleanly inside the pipeline.

10. **Why is monthly revenue exposure shown as N/A for the Telecom dataset?**
    OpenML 40701 contains usage period charges (day/eve/night/intl) rather than a contractual monthly recurring subscription fee. Inventing MRR would misrepresent financial risk, so revenue exposure is reported only for IBM Telco (`Σ P_churn × monthly_charges`) with explicit assumptions.
