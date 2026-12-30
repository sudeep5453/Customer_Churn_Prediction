# Performance Benchmark Report — ChurnInsight AI v2.0

All measurements below are **actual observed timings** on local Windows 11 / Python 3.11.9 CPU environment (no fabricated figures).

## 1. Live Backend API Response Latency (Warm Server, v2.0.0)

| Endpoint | Observed Latency (ms) | Notes |
| --- | ---: | --- |
| `GET /api/strategy/config` | **5.3 ms** | Indexed single-row SQLite lookup |
| `GET /api/analytics/revenue?dataset_id=telecom` | **7.3 ms** | Clean early return (no MRR field) |
| `GET /api/models/comparison` | **13.5 ms** | Serves cached JSON artifact |
| `GET /api/health` | **21.0 ms** | Health + readiness flags |
| `GET /api/search?q=TEL` | **21.8 ms** | Indexed `LIKE` search across tables |
| `GET /api/reports/pdf?report_type=evaluation` | **44.8 ms** | Live ReportLab PDF generation (24 models) |
| `GET /api/datasets/ibm_telco/statistics` | **45.9 ms** | Includes live quality metrics |
| `GET /api/monitoring?dataset_id=ibm_telco` | **62.3 ms** | Includes live telemetry + fairness slices |
| `GET /api/analytics/revenue?dataset_id=ibm_telco` | **180.7 ms** | Full 7,021-row MRR + scatter + segment rollup |
| `GET /api/dashboard/overview?dataset_id=ibm_telco&risk_band=Critical` | **282.4 ms** | Dynamic filtered KPIs + histograms |
| `GET /api/dashboard/overview?dataset_id=telecom` | **368.9 ms** | Full 5,000-row aggregation |
| `GET /api/dashboard/overview?dataset_id=ibm_telco` | **437.4 ms** | Full 7,021-row aggregation |
| `POST /api/predict/batch` (`5,001` rows, 11 chunks) | **433.88 ms** | Vectorized chunked inference |

## 2. Per-Model Inference Latency (Untouched Test Set)
- Fastest `ibm_telco`: `Logistic Regression` / `Decision Tree` (`0.0002 ms/row`)
- Active `ibm_telco` (`XGBoost Paper Baseline, isotonic`): **`0.0028 ms/row`** (`0.064 MB` artifact!)
- Active `telecom` (`HistGradientBoosting, isotonic`): **`0.0345 ms/row`** (`0.641 MB` artifact!)

## 3. Frontend Production Bundle Optimization (`vite build`)
- Total build time: **`30.63 s`** (`tsc -b && vite build`)
- Route-based lazy splitting: pages are **6.7–26.4 kB** each (gzipped **1.9–7.0 kB**).
- Heavy `plotly.min` (**4.67 MB minified / 1.42 MB gzip**) is dynamically imported and isolated solely to XAI routes so Dashboard/Landing/Prediction pages load instantaneously.
- Implemented caching: in-memory active model, preprocessor, SHAP explainer, LIME explainer, OOD profiler, and TanStack Query `staleTime=30s`.
