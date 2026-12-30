# REST API Documentation — ChurnInsight AI

Base URL (local): `http://127.0.0.1:8000/api`
Interactive Swagger UI: `http://127.0.0.1:8000/docs`
ReDoc: `http://127.0.0.1:8000/redoc`

## Authentication & Security
- Passwords hashed with **Argon2** (`argon2-cffi`).
- Stateless **JWT Bearer tokens** (`Authorization: Bearer <token>`).
- Role-based access control: `analyst` (default for registration) and `admin` (required for dataset upload, training start/cancel, model activation, and raw artifact download).

## Endpoint Summary

| Method | Path | Auth | Description |
| --- | --- | --- | --- |
| `GET` | `/api/health` | Public | Health check & model readiness status |
| `POST` | `/api/auth/register` | Public | Register analyst account, returns JWT |
| `POST` | `/api/auth/login` | Public | Verify credentials, returns JWT |
| `GET` | `/api/auth/me` | Bearer | Current authenticated user profile |
| `GET` | `/api/dashboard/overview` | Public | Real KPIs, risk bands, segments, top SHAP factors |
| `GET` | `/api/datasets` | Public | List registered datasets & versions |
| `POST` | `/api/datasets/upload` | Admin | Upload & version labeled CSV/XLSX dataset |
| `GET` | `/api/datasets/{id}/statistics` | Public | Metadata, validation report, prepared & EDA JSON |
| `GET` | `/api/datasets/{id}/schema` | Public | Feature schema & input defaults |
| `GET` | `/api/datasets/{id}/template` | Public | Downloadable batch CSV template |
| `POST` | `/api/predict` | Optional | Single customer prediction (+ optional SHAP/LIME + recs) |
| `POST` | `/api/predict/batch` | Optional | Chunked CSV/XLSX batch scoring + downloadable exports |
| `GET` | `/api/predictions/history` | Public | Paginated prediction log |
| `GET` | `/api/predictions/{id}` | Public | Single prediction + saved explanations |
| `POST` | `/api/explain/shap` | Public | Local SHAP attributions, waterfall & narrative |
| `POST` | `/api/explain/lime` | Public | Local LIME weights & R² fidelity |
| `POST` | `/api/explain/compare` | Public | Side-by-side SHAP vs LIME comparison |
| `GET` | `/api/explain/global` | Public | Global SHAP, beeswarm, permutation importance, PDP/ICE |
| `POST` | `/api/simulate` | Public | What-If scenario simulation on editable levers |
| `GET` | `/api/models` | Public | Registered DB model versions & metrics |
| `GET` | `/api/models/metrics` | Public | Full evaluation metrics JSON for active dataset |
| `GET` | `/api/models/comparison` | Public | Cross-model comparison + paper benchmarks |
| `POST` | `/api/models/{id}/activate` | Admin | Promote validated candidate model to active |
| `GET` | `/api/models/{dataset_id}/download` | Admin | Download active `model.joblib` artifact |
| `POST` | `/api/training/start` | Admin | Launch background training job |
| `GET` | `/api/training/jobs` | Public | List recent training jobs |
| `GET` | `/api/training/{id}/status` | Public | Real progress & status for training job |
| `GET` | `/api/training/{id}/logs` | Public | Live persisted log entries |
| `POST` | `/api/training/{id}/cancel` | Admin | Request cancellation of running job |
| `GET` | `/api/customers` | Public | Paginated, searchable, filterable customer list |
| `GET` | `/api/customers/high-risk` | Public | Top High + Critical risk accounts |
| `GET` | `/api/customers/{id}` | Public | Full profile, notes & prediction history |
| `POST` | `/api/customers/{id}/notes` | Bearer | Add analyst note to customer profile |
| `GET` | `/api/recommendations/{customer_id}` | Public | Explainability-driven retention actions |
| `PATCH` | `/api/recommendations/{rec_id}/status` | Bearer | Track recommendation acceptance/outcome |
| `POST` | `/api/campaigns` | Bearer | Create retention campaign |
| `GET` | `/api/campaigns` | Public | List campaigns & follow-up status breakdown |
| `PATCH` | `/api/campaigns/{id}` | Bearer | Update campaign status/metadata |
| `GET` | `/api/analytics/risk` | Public | Probability histogram & dimension churn rates |
| `GET` | `/api/analytics/revenue` | Public | Monthly exposure (only if `monthly_charges` exists) |
| `GET` | `/api/monitoring` | Public | PSI drift, latency telemetry & fairness slices |
| `GET` | `/api/reports/export` | Optional | Export CSV, XLSX, or JSON reports |
| `GET` | `/api/reports/history` | Public | List generated report export records |
| `GET` | `/api/audit-logs` | Bearer | Retrieve recent security/admin audit events |
| `GET` | `/api/reports/media/{cat}/{ds}/{file}` | Public | Serve generated EDA, evaluation & XAI PNG charts |
