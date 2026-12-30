# Revenue Risk & Financial Simulation Methodology — ChurnInsight AI v2.0

## Core Financial Formulas (IBM Telco Dataset Only)
For datasets containing contractual recurring `monthly_charges`:

- **Total Monthly Recurring Revenue (MRR)** = $\sum_i \text{monthly\_charges}_i$
  - Live measured (`ibm_telco`, 7,021 clean records): **`$455,325.15`**
- **High-Risk Customer MRR (Unweighted)** = $\sum_{i \in \text{High}} \text{monthly\_charges}_i$
  - Live measured: **`$57,840.50`**
- **Critical-Risk Customer MRR (Unweighted)** = $\sum_{i \in \text{Critical}} \text{monthly\_charges}_i$
  - Live measured: **`$15,696.80`**
- **Customer-Level Billing Exposure** = $\text{calibrated\_churn\_prob}_i \times \text{monthly\_charges}_i$
- **Portfolio Probability-Weighted Monthly Billing Exposure** = $\sum_i (\text{calibrated\_churn\_prob}_i \times \text{monthly\_charges}_i)$
  - Live measured (isotonic-calibrated `XGBoost Paper Baseline`): **`$139,469.49`** (`30.63%` of MRR)
  - *Notice*: Calibration lowered exposure from the uncalibrated `$165,852.74` estimate to a better-calibrated `$139,469.49`, consistent with the observed `26.45%` historical churn rate weighted toward higher-paying Fiber optic/Month-to-month accounts.

## Mandatory Horizon Disclaimer
> **"Probability-weighted monthly billing exposure. Prediction horizon is not established."**

The source datasets do not define a fixed forward prediction window (e.g., 30-day vs 90-day churn). Accordingly, exposure is never misrepresented as guaranteed next-month financial loss.

## Dataset Without Monthly Charges (`telecom` OpenML 40701)
`telecom` reports period call charges (day/evening/night/international), **not** a recurring contractual subscription fee. `/api/analytics/revenue?dataset_id=telecom` strictly returns `has_monthly_charges: false` and `estimated_monthly_revenue_exposure: null`.

## Financial ROI Simulator (`POST /api/revenue/simulate`)
- $\text{Potential Retained Revenue} = (\text{Monthly Revenue} \times N) \times \max(0, P_{\text{base}} - P_{\text{scenario}}) \times \text{Effectiveness} \times \text{Months}$
- $\text{Total Investment} = (\text{Intervention Cost} \times N \times \text{Multiplier}) + (\text{Discount} \times N \times \text{Months})$ (no double-counting!)
- $\text{Net Retention Benefit} = \text{Potential Retained Revenue} - \text{Total Investment}$
- $\text{Scenario ROI (\%)} = \frac{\text{Net Benefit}}{\text{Total Investment}} \times 100$ (returns `null` / `"N/A (0 cost)"` when `Total Investment == 0`)
- Currency selector (`USD`, `EUR`, `GBP`, `INR`) changes display formatting only; no silent FX conversion is performed.
