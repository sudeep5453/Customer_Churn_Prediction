# System Architecture — ChurnInsight AI

**Brand:** ChurnInsight AI · **Tagline:** *Predict. Explain. Retain.*

## 1. High-Level Architecture

```mermaid
flowchart LR
    subgraph Client["Frontend (React + TypeScript + Vite)"]
        UI["26 SaaS Pages & Lazy Routes"]
        Charts["Recharts & Plotly.js Visualizations"]
        RQ["TanStack Query + Axios JWT Client"]
    end

    subgraph API["Backend (FastAPI + Uvicorn)"]
        Auth["Argon2 + JWT RBAC"]
        Routes["REST API Routers (/api/*)"]
        Worker["Background Training Worker"]
        Cache["In-Memory Model & Explainer Cache"]
    end

    subgraph ML["ML & XAI Engine (Python 3.11)"]
        Prep["Zero-Leakage ColumnTransformer Pipelines"]
        Models["LR / DT / RF / XGB / LGBM / CatBoost / GB / ET"]
        XAI["SHAP TreeExplainer + LIME + PDP/ICE"]
        Recs["Retention Recommendation Engine"]
    end

    subgraph Storage["Persistence & Artifacts"]
        DB["SQLite (dev) / PostgreSQL (prod)"]
        Art["artifacts/ (joblib + json schemas)"]
        Data["data/ (raw / processed / metadata)"]
        Rep["reports/ (EDA / Eval / XAI / CSV)"]
    end

    UI --> Charts
    UI --> RQ
    RQ -->|"HTTP/JSON + Bearer JWT"| Routes
    Routes --> Auth
    Routes --> Cache
    Routes --> DB
    Routes --> Worker
    Worker --> Models
    Models --> Art
    Prep --> Art
    Cache --> Art
    Cache --> XAI
    Cache --> Recs
    Models --> Rep
    Data --> Prep
```

## 2. Data Flow Diagram (DFD)

```mermaid
flowchart TD
    Ext1["OpenML 40701 & IBM GitHub CSV"] --> D1["download_datasets.py"]
    D1 --> D2["data/raw/ + SHA-256 metadata"]
    D2 --> V1["validate_datasets.py"]
    V1 --> P1["prepare_dataset.py (normalize + dedup only)"]
    P1 --> S1["Stratified 70/30 Split (random_state=42)"]
    S1 --> T1["Training Partition (70%): 5-Fold CV + Optuna + Threshold Opt"]
    S1 --> E1["Untouched Test Partition (30%): Final Evaluation Only"]
    T1 --> A1["artifacts/<dataset>/ (model, preprocessor, threshold, metadata)"]
    E1 --> M1["metrics.json + reports/evaluation/ + Fairness Slices"]
    A1 --> INF["Single / Batch / What-If Inference + SHAP & LIME"]
    INF --> DB2["SQLAlchemy Database + Exports (CSV/XLSX/JSON)"]
```

## 3. Sequence Diagram — Single Prediction + Explainability

```mermaid
sequenceDiagram
    actor Analyst
    participant FE as React Frontend
    participant API as FastAPI Backend
    participant INF as Model Cache & Predictor
    participant XAI as SHAP / LIME Engine
    participant DB as SQLAlchemy DB

    Analyst->>FE: Submit customer features
    FE->>API: POST /api/predict (include_shap=true)
    API->>INF: Load cached model + preprocessor
    INF-->>API: churn_probability, risk_band, class, latency_ms
    API->>XAI: explain_instance_shap(features)
    XAI-->>API: local attributions, waterfall, human_explanation
    API->>API: generate_retention_recommendations(...)
    API->>DB: Persist Prediction + Explanation rows
    API-->>FE: Return score + SHAP + recommendations
    FE-->>Analyst: Render gauge, waterfall chart & action plan
```

## 4. Entity-Relationship (ER) Diagram

```mermaid
erDiagram
    ROLES ||--o{ USERS : assigns
    DATASETS ||--o{ DATASET_VERSIONS : versions
    CUSTOMERS ||--o{ PREDICTIONS : receives
    CUSTOMERS ||--o{ CUSTOMER_NOTES : tracks
    USERS ||--o{ PREDICTIONS : submits
    PREDICTIONS ||--o{ EXPLANATIONS : explains
    MODEL_VERSIONS ||--o{ MODEL_METRICS : measures
    TRAINING_JOBS ||--o{ TRAINING_LOGS : emits
    RETENTION_CAMPAIGNS ||--o{ CAMPAIGN_CUSTOMERS : enrolls
    USERS ||--o{ RETENTION_CAMPAIGNS : creates
    USERS ||--o{ AUDIT_LOGS : generates
```

## 5. UML Class Diagram (Core ML & Service Layer)

```mermaid
classDiagram
    class ChurnFeatureEngineer {
        +str dataset_id
        +bool include_engineered
        +fit(X, y)
        +transform(X) DataFrame
    }
    class PredictorService {
        +load_active_artifact(dataset_id) dict
        +predict_single(dataset_id, features) dict
        +predict_batch_dataframe(dataset_id, df, chunk_size) tuple
    }
    class ExplainerService {
        +explain_instance_shap(dataset_id, features, top_k) dict
        +explain_instance_lime(dataset_id, features, num_samples) dict
        +compare_shap_and_lime(shap_res, lime_res) dict
        +compute_global_explainability(dataset_id) dict
    }
    class TrainingWorker {
        +start_training_job(config, user_id) str
        +request_job_cancel(job_uid) bool
    }
    PredictorService --> ChurnFeatureEngineer : uses fitted Pipeline
    ExplainerService --> PredictorService : shares artifact & predict_proba
    TrainingWorker --> ChurnFeatureEngineer : fits strictly per fold
```

## 6. Use Case Summary

```mermaid
flowchart LR
    Analyst(["Retention Analyst"])
    Admin(["System Administrator"])
    Analyst --> UC1["Predict single & batch churn"]
    Analyst --> UC2["Inspect SHAP, LIME & comparison"]
    Analyst --> UC3["Run What-If simulations"]
    Analyst --> UC4["Review retention recommendations & campaigns"]
    Analyst --> UC5["Export CSV / XLSX / JSON reports"]
    Admin --> UC6["Upload labeled custom datasets"]
    Admin --> UC7["Launch & cancel training jobs"]
    Admin --> UC8["Activate validated model versions"]
    Admin --> UC9["Audit fairness, drift & access logs"]
```
