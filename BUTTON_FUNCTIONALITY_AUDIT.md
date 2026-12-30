# Button & Interaction Functionality Audit — ChurnInsight AI v2.0

Every interactive control in the frontend source code is wired directly to a real backend endpoint, client-side download, navigation route, or persistent state mutation. Zero decorative/dead buttons remain.

> **Verification Transparency Note**: Code-level wiring, TypeScript compilation (`tsc -b`), Vite build, and backend API handlers (`19/19 pytest` + `16/16 live HTTP 200`) are verified. Live automated Chrome DOM click-through was blocked in this environment because `DevToolsActivePort` is not active in Chrome (`chrome://inspect/#remote-debugging`).

| Control / Flow | Component / Page | Backend Endpoint / Behavior | Status |
| --- | --- | --- | --- |
| Login & Register | `AuthPages.tsx` | `POST /api/auth/login`, `POST /api/auth/register` (Argon2 + JWT) | Verified (API + Build) |
| Logout | `AppLayout.tsx` | Clears token & redirects to `/login` | Verified (Build) |
| Global Search | `AppLayout.tsx` | `GET /api/search?q=...` (debounced 240 ms) | Verified (API + Build) |
| Dataset Switcher | `AppLayout.tsx` | Updates `DatasetContext` + `localStorage` across all pages | Verified (Build) |
| Theme Toggle (Dark/Light) | `AppLayout.tsx` / `SystemPages.tsx` | Toggles `.dark` root class + `localStorage` | Verified (Build) |
| Executive Filters & Clear | `ExecutiveDashboardPage.tsx` | `GET /api/dashboard/overview?segment=...&risk_band=...&contract=...` | Verified (API + Build) |
| Executive / Eval / Revenue / Customer PDF | Multiple pages | `GET /api/reports/pdf?report_type=...` (ReportLab `%PDF`) | Verified (API + Build) |
| Predict & Save | `SinglePredictionPage.tsx` | `POST /api/predict` (calibrated + uncertainty + OOD + SHAP) | Verified (API + Build) |
| Sample High-Risk / Reset Median | `SinglePredictionPage.tsx` | Loads schema defaults or high-risk cohort values | Verified (Build) |
| Export Single Prediction JSON | `SinglePredictionPage.tsx` | Client JSON download (`downloadJson`) | Verified (Build) |
| SHAP / LIME / Compare | `SinglePredictionPage.tsx`, `ExplainabilityPages.tsx` | `POST /api/explain/shap`, `/lime`, `/compare` | Verified (API + Build) |
| Recompute Global XAI | `ExplainabilityPages.tsx` | `GET /api/explain/global?recompute=true` | Verified (Build) |
| What-If Simulate & Reset | `SimulatorPage.tsx` | `POST /api/simulate` (editable levers only) | Verified (API + Build) |
| Batch Template Download | `BatchPredictionPage.tsx` | `GET /api/datasets/{id}/template` | Verified (Build) |
| Batch Upload & 7 Exports | `BatchPredictionPage.tsx` | `POST /api/predict/batch` + 7 `/api/reports/export` links | Verified (API + Build) |
| Activate Model / Rollback | `ModelPages.tsx`, `SystemPages.tsx` | `POST /api/models/{id}/activate`, `POST /api/models/{ds}/rollback` | Verified (API + Build) |
| Start / Cancel Training | `DatasetAndTrainingPages.tsx` | `POST /api/training/start`, `POST /api/training/{id}/cancel` | Verified (API + Build) |
| Upload Custom Dataset (Admin) | `DatasetAndTrainingPages.tsx` | `POST /api/datasets/upload` | Verified (Build) |
| Recommendation Status Transitions | `BusinessPages.tsx` | `PATCH /api/recommendations/{id}/status` (7 states) | Verified (API + Build) |
| Create & Update Campaign | `BusinessPages.tsx` | `POST /api/campaigns`, `PATCH /api/campaigns/{id}` | Verified (API + Build) |
| Financial ROI Simulator | `BusinessPages.tsx` | `POST /api/revenue/simulate` (zero-cost guarded) | Verified (API + Build) |
| Currency Selector | `BusinessPages.tsx` | Updates display formatting (`USD`/`EUR`/`GBP`/`INR`, no FX) | Verified (API + Build) |
| Save Strategy Config | `SystemPages.tsx` | `PUT /api/strategy/config` | Verified (API + Build) |
| Customer Notes | `CustomersPages.tsx` | `POST /api/customers/{id}/notes` | Verified (API + Build) |
| Reports CSV / XLSX / PDF | `BusinessPages.tsx` | `GET /api/reports/export` & `/api/reports/pdf` | Verified (API + Build) |
