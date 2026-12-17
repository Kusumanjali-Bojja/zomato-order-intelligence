
"""
Consolidate Part B cancellation-risk reports.

Run from the repository root:
    python scripts/partB_consolidate_cancel_report.py

Preserves the original reports and combines their
contents into a single consolidated Markdown report.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports"
OUTPUT_PATH = REPORT_DIR / "partB_cancel_risk.md"

SOURCE_REPORTS = [
    (
        "Class Imbalance and Baseline",
        "partB_cancel_risk_audit.md",
    ),
    (
        "Data Leakage Prevention",
        "partB_cancel_leakage_audit.md",
    ),
    (
        "Logistic Regression",
        "partB_logistic_regression.md",
    ),
    (
        "Decision Tree and Pruning",
        "partB_decision_tree_pruning.md",
    ),
    (
        "Imbalance Handling and Cross-Validation",
        "partB_imbalance_cv.md",
    ),
    (
        "Cancellation Model Comparison",
        "partB_cancel_model_comparison.md",
    ),
    (
        "Cost-Sensitive Threshold Tuning",
        "partB_cancel_threshold_tuning.md",
    ),
    (
        "SHAP Explainability",
        "partB_cancel_shap_explanation.md",
    ),
]

# Validate all source files before writing anything.
for _, filename in SOURCE_REPORTS:
    path = REPORT_DIR / filename

    if not path.is_file():
        raise FileNotFoundError(path)

    if not path.read_text(encoding="utf-8").strip():
        raise ValueError(f"Empty source report: {path}")

sections = [
    "# Part B — Cancellation Risk Classification",
    (
        "This report consolidates the cancellation-risk "
        "classification experiments, evaluation results, "
        "business-cost analysis and model explanations."
    ),
    "## Contents",
]

for number, (title, _) in enumerate(SOURCE_REPORTS, 1):
    sections.append(f"{number}. {title}")

print("\nCONSOLIDATING CANCELLATION RISK REPORTS")

for number, (title, filename) in enumerate(
    SOURCE_REPORTS, 1
):
    source_path = REPORT_DIR / filename
    content = source_path.read_text(
        encoding="utf-8"
    ).strip()

    # Demote source headings to fit the combined report.
    content = re.sub(
        r"^(#{1,4})(?= )",
        lambda match: "##" + match.group(1),
        content,
        flags=re.MULTILINE,
    )

    sections.extend([
        "---",
        f"## {number}. {title}",
        f"Source report: `{filename}`",
        content,
    ])

    print(f"[OK] Section {number}: {filename}")

report = "\n\n".join(sections) + "\n"

OUTPUT_PATH.write_text(report, encoding="utf-8")

print("\nCONSOLIDATION COMPLETE")
print("Source reports:", len(SOURCE_REPORTS))
print("Output:", OUTPUT_PATH)
print("Output size:", OUTPUT_PATH.stat().st_size, "bytes")
print("Original reports preserved: YES")
