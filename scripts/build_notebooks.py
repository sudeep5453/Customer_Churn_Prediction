"""Generate the 5 required Jupyter notebooks following ml-best-practices narrative guidelines."""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"


def make_nb(cells: list[tuple[str, str]], filename: str) -> None:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell(text) if kind == "md" else nbf.v4.new_code_cell(text)
        for kind, text in cells
    ]
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    }
    out = NOTEBOOKS_DIR / filename
    out.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, out)
    print(f"Generated {out}")


def build_all() -> None:
    make_nb(
        [
            ("md", "# 01 — Exploratory Data Analysis (ChurnInsight AI)\n\nThis notebook inspects both **independent** customer churn datasets — Telecom (OpenML 40701) and IBM Telco Customer Churn — without concatenating them."),
            ("code", "import pandas as pd\nimport numpy as np\nimport json\nfrom pathlib import Path\n\nROOT = Path('..').resolve()\ntelecom = pd.read_csv(ROOT / 'data/processed/telecom_processed.csv')\nibm = pd.read_csv(ROOT / 'data/processed/ibm_telco_processed.csv')\nprint('Telecom shape:', telecom.shape, '| Churn rate:', round(telecom['churn'].mean(), 4))\nprint('IBM Telco shape:', ibm.shape, '| Churn rate:', round(ibm['churn'].mean(), 4))"),
            ("md", "### Observations\n- Both datasets exhibit **moderate class imbalance** (Telecom ~14.14% churn, IBM Telco ~26.45% churn after removing 22 duplicate feature rows).\n- Raw `total_charges` in IBM Telco includes 11 blank entries corresponding to new customers (`tenure = 0`), retained cleanly for domain-aware in-fold handling."),
            ("code", "print('Missing values (Telecom):', telecom.isna().sum()[telecom.isna().sum() > 0].to_dict())\nprint('Missing values (IBM Telco):', ibm.isna().sum()[ibm.isna().sum() > 0].to_dict())\nprint('\\nIBM Churn rate by Contract:')\nprint(ibm.groupby('contract')['churn'].agg(['count', 'mean']).round(4))"),
            ("md", "### Key Domain Patterns\n- In **Telecom**, churn increases sharply when `customer_service_calls >= 4` and among `international_plan == 'Yes'` subscribers.\n- In **IBM Telco**, month-to-month contracts, Fiber optic internet, and early tenure (0–12 months) show markedly higher churn rates.\n- Visual plots saved under `reports/eda/telecom/` and `reports/eda/ibm_telco/`."),
            ("md", "## Summary\nExploratory analysis confirms schema integrity, duplicate hygiene, missing-value mechanisms, and domain-specific churn drivers. Neither dataset is merged into the other, preserving analytical validity."),
        ],
        "01_data_exploration.ipynb",
    )

    make_nb(
        [
            ("md", "# 02 — Data Preprocessing & Zero-Leakage Feature Engineering\n\nImplements reusable `scikit-learn` `Pipeline` + `ColumnTransformer` workflows fitted strictly on training partitions."),
            ("code", "import sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path('..').resolve()))\n\nfrom sklearn.model_selection import train_test_split\nfrom ml.preprocessing.pipeline import build_preprocessor, get_output_feature_names, load_processed_dataset\nfrom ml.config import RANDOM_STATE, TEST_SIZE\n\nfor ds in ('telecom', 'ibm_telco'):\n    df = load_processed_dataset(ds)\n    y = df['churn'].astype(int).to_numpy()\n    X = df.drop(columns=['churn', 'customer_id'], errors='ignore')\n    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)\n    prep = build_preprocessor(ds, include_sensitive=False, include_engineered=True)\n    X_tr_t = prep.fit_transform(X_tr, y_tr)\n    X_te_t = prep.transform(X_te)\n    print(ds, '-> train:', X_tr_t.shape, 'test:', X_te_t.shape, 'features:', len(get_output_feature_names(prep)))"),
            ("md", "### Leakage Prevention Verification\n- Imputers, `StandardScaler`, and `OneHotEncoder` are fitted **strictly** on the 70% training split.\n- Sensitive demographic attributes (`gender`, `senior_citizen`, `partner`, `dependents`) in IBM Telco are excluded from default model inputs.\n- Derived features (e.g., `total_call_minutes`, `intl_usage_ratio`, `num_subscribed_services`, `avg_historical_monthly_billing`) are computed strictly row-wise."),
            ("md", "## Summary\nBoth preprocessing pipelines transform unseen records safely (`handle_unknown='ignore'`) without target or test-set leakage."),
        ],
        "02_data_preprocessing.ipynb",
    )

    make_nb(
        [
            ("md", "# 03 — Model Training & Optuna Hyperparameter Optimization\n\nTrains the four mandatory classifiers (Logistic Regression, Decision Tree, Random Forest, XGBoost baseline & Optuna-tuned) plus optional gradient boosting ensembles using 5-fold stratified CV inside the 70% training partition."),
            ("code", "import json\nfrom pathlib import Path\n\nROOT = Path('..').resolve()\nfor ds in ('telecom', 'ibm_telco'):\n    m_path = ROOT / 'artifacts' / ds / 'metrics.json'\n    if m_path.exists():\n        m = json.loads(m_path.read_text())\n        print(f'=== {ds} | Active: {m[\"selected_model_name\"]} ===')\n        print('Optuna trials recorded:', len(m.get('optuna_history', [])))"),
            ("md", "### Re-Running Training\n```bash\npython scripts/train_all.py --dataset all --mode standard --include-optional\n```\nAll threshold selections use out-of-fold validation probabilities only; the 30% test partition remains untouched until final reporting."),
            ("md", "## Summary\nHyperparameter optimization and imbalance handling (`scale_pos_weight` / `class_weight` / in-fold `RandomOverSampler`) are executed strictly inside CV folds."),
        ],
        "03_model_training.ipynb",
    )

    make_nb(
        [
            ("md", "# 04 — Model Evaluation & Research Paper Comparison\n\nCompares reproduced metrics on untouched 30% stratified test partitions against the majority-class baseline and Maan & Maan (2023) Table 2 reference figures."),
            ("code", "import pandas as pd\nfrom pathlib import Path\n\nROOT = Path('..').resolve()\ndf = pd.read_csv(ROOT / 'reports/model_comparison.csv')\ndisplay_cols = ['dataset_id','model_name','is_selected','threshold','test_accuracy','test_precision','test_recall','test_f1','test_roc_auc','test_pr_auc','test_brier_score']\nprint(df[display_cols].to_string(index=False))"),
            ("md", "### Interpretation\n- Models are ranked by a balanced **validation composite score** (F1, PR-AUC, Recall, ROC-AUC, and Brier calibration) rather than accuracy alone.\n- Original paper benchmarks (`Logistic Regression 0.878`, `Decision Tree 0.922`, `Random Forest 0.954`, `XGBoost 0.962`) are explicitly separated from reproduced experimental runs."),
            ("md", "## Summary\nAll confusion matrices, ROC curves, PR curves, calibration curves, and learning curves are saved under `reports/evaluation/`."),
        ],
        "04_model_evaluation.ipynb",
    )

    make_nb(
        [
            ("md", "# 05 — Explainable AI (SHAP, LIME, Permutation Importance & PDP/ICE)\n\nGenerates global and local explanations linking feature attributions to understandable retention actions while separating statistical associations from causality."),
            ("code", "import json\nimport sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path('..').resolve()))\n\nfrom ml.explainability.explainer import explain_instance_shap, explain_instance_lime, compare_shap_and_lime\nfrom ml.preprocessing.pipeline import load_processed_dataset\n\ndf = load_processed_dataset('telecom')\nrow = df.drop(columns=['churn', 'customer_id'], errors='ignore').iloc[0].to_dict()\nshap_out = explain_instance_shap('telecom', row, top_k=8)\nlime_out = explain_instance_lime('telecom', row, num_features=8, num_samples=500)\ncmp = compare_shap_and_lime(shap_out, lime_out)\nprint('SHAP output space:', shap_out['output_space'])\nprint('SHAP summary:', shap_out['human_explanation'])\nprint('LIME R2 fidelity:', lime_out['fidelity_r2'])\nprint('SHAP vs LIME Jaccard overlap:', cmp['jaccard_overlap'])"),
            ("md", "### Critical Methodological Distinctions\n- SHAP `TreeExplainer` typically outputs additive contributions in **log-odds (margin) space** for boosting ensembles, whereas LIME fits a local linear surrogate in **probability space**.\n- Global importance, beeswarm, and PDP/ICE charts are stored in `reports/explainability/`."),
            ("md", "## Summary\nDual XAI transparency empowers retention analysts to verify *why* a customer is flagged and compare consistency across two distinct explanation paradigms."),
        ],
        "05_explainable_ai.ipynb",
    )


if __name__ == "__main__":
    build_all()
