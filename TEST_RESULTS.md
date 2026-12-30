# Automated Test Results — ChurnInsight AI v2.0

## Pytest Execution (`python -m pytest tests/ -v --tb=short`)
- **Result**: **19 passed, 0 failed** (1 benign joblib/loky physical-core warning on Windows)
- **Duration**: **`30.64 s`**

### Test Breakdown
1. `tests/test_api_integration.py::test_health_endpoint` — **PASS**
2. `tests/test_api_integration.py::test_auth_register_login_and_rbac` — **PASS**
3. `tests/test_api_integration.py::test_datasets_and_dashboard_overview` — **PASS**
4. `tests/test_api_integration.py::test_prediction_explain_simulate_batch_and_export` — **PASS**
5. `tests/test_api_integration.py::test_campaign_crud_requires_auth` — **PASS**
6. `tests/test_ml_pipeline.py::test_risk_bands_distinct_boundaries` — **PASS**
7. `tests/test_ml_pipeline.py::test_processed_dataset_exists_and_clean[telecom]` — **PASS**
8. `tests/test_ml_pipeline.py::test_processed_dataset_exists_and_clean[ibm_telco]` — **PASS**
9. `tests/test_ml_pipeline.py::test_sensitive_attributes_excluded_by_default` — **PASS**
10. `tests/test_ml_pipeline.py::test_preprocessing_no_leakage_fit_transform_separation` — **PASS**
11. `tests/test_ml_pipeline.py::test_metrics_and_validation_threshold_optimizer` — **PASS**
12. `tests/test_ml_pipeline.py::test_inference_shap_lime_when_trained[telecom]` — **PASS**
13. `tests/test_ml_pipeline.py::test_inference_shap_lime_when_trained[ibm_telco]` — **PASS**
14. `tests/test_upgrade_features.py::test_calibration_ece_and_extended_metrics` — **PASS**
15. `tests/test_upgrade_features.py::test_drift_jsd_and_ood_detection` — **PASS**
16. `tests/test_upgrade_features.py::test_financial_roi_simulator_and_zero_cost_safety` — **PASS**
17. `tests/test_upgrade_features.py::test_batch_fixtures_including_5001_rows_and_invalid` — **PASS**
18. `tests/test_upgrade_features.py::test_pdf_reports_global_search_strategy_and_customer_crud` — **PASS**
19. `tests/test_upgrade_features.py::test_dashboard_filters_and_revenue_horizon_disclaimer` — **PASS**

## Additional Verification
- **Frontend `tsc -b && vite build`**: **PASS** (0 errors, `30.63 s`).
- **Live HTTP v2 smoke test**: **16 / 16 endpoints HTTP 200**, frontend HTTP 200.
- **Browser QA (`chrome_devtools`)**: **Blocked** — Chrome remote debugging port (`DevToolsActivePort`) not enabled on host machine. Enable via `chrome://inspect/#remote-debugging` to run interactive DOM click-through verification.
