# Dataset Documentation — ChurnInsight AI

Two **independent** telecom customer churn benchmark datasets are supported. They are **never concatenated** because their feature definitions, billing granularity, and populations differ fundamentally.

## 1. Telecom Customer Churn (`telecom`)
- **Source**: [OpenML Dataset 40701](https://www.openml.org/search?type=data&id=40701) (`https://openml.org/data/v1/download/4965302/churn.arff`)
- **Records**: 5,000 raw / 5,000 prepared (0 duplicates, 0 missing target, 0 missing values)
- **Target**: `churn` (`1` = Churned: 707 records / **14.14%**, `0` = Retained: 4,293 records / **85.86%**)
- **Raw Features**: `state`, `account_length`, `area_code`, `international_plan`, `voice_mail_plan`, `number_vmail_messages`, day/eve/night/intl minutes, calls & charges, `customer_service_calls`
- **Excluded Identifier**: `phone_number` (removed prior to modeling; opaque `customer_id` generated solely for tracking)
- **Derived Features (in-pipeline, row-wise)**: `total_call_minutes`, `total_call_calls`, `total_call_charge`, `avg_call_duration`, `intl_usage_ratio`, `day_usage_ratio`, `service_calls_per_account_month`, `high_service_calls_flag`, `intl_plan_x_intl_mins`
- **Revenue Exposure Policy**: Dataset contains usage-based period charges only, **not** contractual recurring monthly subscription fees. Revenue exposure is therefore marked unavailable rather than fabricated.

## 2. IBM Telco Customer Churn (`ibm_telco`)
- **Source**: [Kaggle blastchar/telco-customer-churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) / [IBM-Labs public CSV](https://raw.githubusercontent.com/IBM-Labs/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv)
- **Records**: 7,043 raw / **7,021 prepared** (22 feature-level duplicate rows detected and dropped; 0 missing target)
- **Target**: `churn` (`1` = Churned: 1,857 records / **26.45%**, `0` = Retained: 5,164 records / **73.55%**)
- **Data Quality Finding**: 11 blank/whitespace entries in `total_charges` correspond to new customers with `tenure == 0`. These are coerced to `NaN`, flagged via `total_charges_was_blank`, and handled cleanly inside the preprocessing pipeline (`0.0` for `tenure <= 0`, median imputer inside training folds otherwise).
- **Excluded Identifier**: `customerID` (retained only for lookup/UI, never used as an ML feature).
- **Sensitive Demographic Attributes**: `gender`, `senior_citizen`, `partner`, `dependents` are **excluded from default deployed model features** and retained strictly for fairness slice auditing (FPR, FNR, recall disparity gaps).
- **Derived Features (in-pipeline, row-wise)**: `total_charges_was_blank`, `num_subscribed_services`, `avg_historical_monthly_billing`, `monthly_charge_per_service`, `charge_delta_vs_avg`, `has_internet_no_support`, `has_internet_no_security`, `is_fiber_month_to_month`, `tenure_group`
- **Revenue Exposure Policy**: Uses verified `monthly_charges`: `estimated_monthly_revenue_exposure = sum(P_churn * monthly_charges)`.
