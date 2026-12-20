"""Consolidate the corrected Stage 2 cancellation-risk reports."""

import re
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports"
OUTPUT_PATH = REPORT_DIR / "partB_cancel_risk.md"

SOURCE_REPORTS = [
    (
        "Task 9 - Class Imbalance and Baseline",
        "partB_cancel_risk_audit.md",
    ),
    (
        "Task 10 - Leakage Audit and Evidence",
        "partB_cancel_leakage_audit.md",
    ),
    (
        "Task 11 - Logistic Regression",
        "partB_logistic_regression.md",
    ),
    (
        "Task 12 - Imbalance Handling and Cross-Validation",
        "partB_imbalance_cv.md",
    ),
    (
        "Task 13 - Decision Tree and Pruning",
        "partB_decision_tree_pruning.md",
    ),
    (
        "Task 14 - Cost-Sensitive Threshold Tuning",
        "partB_cancel_threshold_tuning.md",
    ),
    (
        "Task 15 - SHAP Explainability",
        "partB_cancel_shap_explanation.md",
    ),
    (
        "Task 16 - Final Pipeline and Artifact Verification",
        "partB_cancel_pipeline_verification.md",
    ),
]


def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def main():

    print("=" * 65)
    print("CONSOLIDATING CORRECTED CANCELLATION REPORT")
    print("=" * 65)

    source_hashes = {}

    for _, filename in SOURCE_REPORTS:

        path = REPORT_DIR / filename

        if not path.is_file():
            raise FileNotFoundError(path)

        if not path.read_text(
            encoding="utf-8-sig"
        ).strip():
            raise ValueError(
                f"Empty source report: {path}"
            )

        source_hashes[path] = sha256(path)

    sections = [
        "# Part B - Cancellation Risk Classification",
        "",
        "## Stage 2 - Cancellation-risk classifier",
        "",
        "This report consolidates the corrected classical "
        "cancellation-risk experiments for Tasks 9 to 16.",
        "",
        "## Executive Summary",
        "",
        "- Positive class: cancelled = 1.",
        "- Training orders: 9,568.",
        "- Test orders: 2,392.",
        "- Selected classifier: Default Logistic Regression.",
        "- Selection criterion: training CV average precision.",
        "- Selected business threshold: 0.10.",
        "- Threshold selected using training out-of-fold predictions.",
        "- Test results are audit re-evaluations, not tuning inputs.",
        "- SHAP explains a separate XGBoost classifier.",
        "- Stage 3 neural challenger comparison is reported separately.",
        "",
        "## Contents",
    ]

    for number, (title, _) in enumerate(
        SOURCE_REPORTS, 1
    ):
        sections.append(f"{number}. {title}")

    for title, filename in SOURCE_REPORTS:

        source_path = REPORT_DIR / filename

        content = source_path.read_text(
            encoding="utf-8-sig"
        ).strip()

        # Demote headings within each source report.
        content = re.sub(
            r"^(#{1,6})(?= )",
            lambda match: "#" * min(
                len(match.group(1)) + 2, 6
            ),
            content,
            flags=re.MULTILINE,
        )

        sections.extend([
            "---",
            f"## {title}",
            f"Source report: `{filename}`",
            content,
        ])

        print(f"[OK] {title}")

    sections.extend([
        "---",
        "## Independent artifact verification",
        "",
        "- Saved model loaded successfully from the repository root.",
        "- Saved model loaded successfully from a different working directory.",
        "- Both runs reproduced the same test metrics and predictions.",
        "- Training script was not imported during loading.",
        "- Artifact hashes and modification times remained unchanged.",
        "- The model and threshold metadata refer to the same classifier.",
        "",
        "Verification command:",
        "",
        "```powershell",
        "python scripts/test_load_cancel_pipeline.py",
        "```",
        "",
        "## Limitations and deployment considerations",
        "",
        "- Cancellation is a rare event; accuracy alone is misleading.",
        "- Preparation time and rider load must be available at prediction time.",
        "- The synthetic dataset does not establish real production availability.",
        "- SHAP importance does not establish causal relationships.",
        "- The test set was previously evaluated during earlier experiments.",
        "- Local API integration has been verified in Part E. Fresh-environment compatibility was verified using Python 3.14.2 in a separate working copy on the same Windows computer. Independent-machine and Docker compatibility remain unverified.",
        "- Never load joblib artifacts from untrusted sources.",
    ])

    report = "\n\n".join(sections) + "\n"

    for task in range(9, 17):
        assert f"## Task {task} -" in report

    assert "partB_cancel_model_comparison.md" not in report
    assert "partB_cancel_pipeline_verification.md" in report

    OUTPUT_PATH.write_text(
        report,
        encoding="utf-8",
    )

    for path, original_hash in source_hashes.items():
        assert sha256(path) == original_hash

    print("\nCONSOLIDATION COMPLETE")
    print("Source reports:", len(SOURCE_REPORTS))
    print("Task coverage: 9 through 16")
    print("Historical comparison excluded: YES")
    print("Final pipeline verification included: YES")
    print("Original source reports unchanged: PASSED")
    print("Output:", OUTPUT_PATH)
    print("Output size:", OUTPUT_PATH.stat().st_size)
    print("Output SHA-256:", sha256(OUTPUT_PATH))
    print("ALL CONSOLIDATION CHECKS: PASSED")


if __name__ == "__main__":
    main()
