"""Generate consolidated evaluation summary reports from real trained artifacts."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.config import ARTIFACTS_DIR, PAPER_BENCHMARKS, REPORTS_DIR
from ml.training.trainer import update_model_comparison_csv


def generate_summary_report() -> Path:
    csv_path = update_model_comparison_csv()
    lines = [
        "# ChurnInsight AI — Reproduced Experimental Results Summary",
        "",
        f"Generated UTC: `{datetime.now(timezone.utc).isoformat()}`",
        "",
        "> All metrics below are **measured on untouched 30% stratified test partitions** (`random_state=42`).",
        "> Original research paper benchmarks are explicitly separated below for transparency.",
        "",
        "## Original Research Paper Reference Benchmarks (Maan & Maan, 2023)",
        "",
        f"Citation: {PAPER_BENCHMARKS['citation']}",
        "",
        "| Classifier | Paper Table 2 Accuracy | Paper Table 2 F1 |",
        "| --- | ---: | ---: |",
    ]
    for k, v in PAPER_BENCHMARKS["table_2_metrics"].items():
        lines.append(f"| {k.replace('_', ' ').title()} | {v['accuracy']:.3f} | {v['f1_score']:.3f} |")
    lines.append("")
    lines.append(f"Note: {PAPER_BENCHMARKS['paper_xgboost_prose_notes']['note']}")
    lines.append("")

    for ds_id in ("telecom", "ibm_telco"):
        m_path = ARTIFACTS_DIR / ds_id / "metrics.json"
        if not m_path.exists():
            lines.append(f"## Dataset `{ds_id}` — Model Not Trained")
            lines.append("")
            continue
        m = json.loads(m_path.read_text(encoding="utf-8"))
        lines.append(f"## Dataset `{ds_id}` — {m['display_name']}")
        lines.append("")
        lines.append(f"- **Active/Selected Model**: {m['selected_model_name']} (`{m['selected_model_key']}`)")
        lines.append(f"- **Model Version**: `{m['model_version']}`")
        lines.append(f"- **Split**: {m['split']['train_rows']} train (70%) / {m['split']['test_rows']} untouched test (30%)")
        lines.append(f"- **Test Churn Rate**: {m['split']['test_churn_rate']:.2%}")
        mb = m["majority_class_baseline"]
        lines.append(f"- **Majority-Class Baseline**: Acc={mb['accuracy']:.4f}, F1={mb['f1_score']:.4f}, PR-AUC={mb['pr_auc']:.4f}")
        lines.append(f"- **Selection Rationale**: {m['selection_rationale']}")
        lines.append("")
        lines.append("| Model | Thr | Acc | Prec | Recall | F1 | ROC-AUC | PR-AUC | Brier | MCC | CV F1 (mean±std) | Train (s) |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for k, info in m["models"].items():
            tm = info["test_metrics"]
            cv = info["cv_summary"]
            star = " ★" if k == m["selected_model_key"] else ""
            lines.append(
                f"| {info['display_name']}{star} | {tm['threshold']:.3f} | {tm['accuracy']:.4f} | "
                f"{tm['precision']:.4f} | {tm['recall']:.4f} | {tm['f1_score']:.4f} | "
                f"{tm['roc_auc']:.4f} | {tm['pr_auc']:.4f} | {tm['brier_score']:.4f} | "
                f"{tm['mcc']:.4f} | {cv['f1_mean']:.4f}±{cv['f1_std']:.4f} | {info['training_duration_s']:.1f} |"
            )
        lines.append("")

    out_md = REPORTS_DIR / "experimental_summary.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"Reports updated: {csv_path} and {out_md}")
    return out_md


if __name__ == "__main__":
    generate_summary_report()
