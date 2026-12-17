
"""Task 21: compare locked classical and neural models on test data."""

import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    accuracy_score,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cancel_mlp import CancelRiskMLP

from scripts.partB_cancel_neural_network import (
    transform_features,
)

from scripts.partB_neural_threshold_tuning import (
    predict_probabilities,
    evaluate_threshold,
)

PIPELINE_PATH = ROOT / "models/cancel_pipeline.joblib"
CLASSICAL_THRESHOLD_PATH = ROOT / "models/cancel_threshold.json"

NEURAL_PATH = ROOT / "models/cancel_mlp.pt"
NEURAL_METRICS_PATH = ROOT / "reports/partB_neural_metrics.json"

NEURAL_THRESHOLD_PATH = (
    ROOT / "reports/partB_neural_threshold_metrics.json"
)

CLASSICAL_METRICS_PATH = (
    ROOT / "reports/partB_cancel_threshold_metrics.json"
)

TRAIN_PATH = ROOT / "data/train.csv"
TEST_PATH = ROOT / "data/test.csv"

REPORT_PATH = ROOT / "reports/partB_neural_challenger.md"

COMPARISON_PATH = (
    ROOT / "reports/partB_cancel_model_comparison.md"
)

OUTPUT_PATH = (
    ROOT / "reports/partB_neural_comparison_metrics.json"
)

MARKER = "## Task 21 - Model Comparison"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def calculate_metrics(
    name,
    y_true,
    probabilities,
    threshold,
):

    result = evaluate_threshold(
        y_true,
        probabilities,
        threshold,
    )

    predictions = (
        probabilities >= threshold
    ).astype(int)

    result.update({
        "model": name,
        "pr_auc": float(
            average_precision_score(
                y_true,
                probabilities,
            )
        ),
        "roc_auc": float(
            roc_auc_score(
                y_true,
                probabilities,
            )
        ),
        "accuracy": float(
            accuracy_score(
                y_true,
                predictions,
            )
        ),
    })

    return result


def main():

    torch.set_num_threads(1)
    torch.manual_seed(42)

    print("=" * 65)
    print("TASK 21 - CLASSICAL VS NEURAL COMPARISON")
    print("=" * 65)

    protected_paths = [
        PIPELINE_PATH,
        CLASSICAL_THRESHOLD_PATH,
        NEURAL_PATH,
        NEURAL_METRICS_PATH,
        NEURAL_THRESHOLD_PATH,
        CLASSICAL_METRICS_PATH,
        TRAIN_PATH,
        TEST_PATH,
    ]

    before = {
        path: sha256(path)
        for path in protected_paths
    }

    classical_metadata = load_json(
        CLASSICAL_THRESHOLD_PATH
    )

    classical_previous = load_json(
        CLASSICAL_METRICS_PATH
    )

    neural_metadata = load_json(
        NEURAL_METRICS_PATH
    )

    neural_threshold_metadata = load_json(
        NEURAL_THRESHOLD_PATH
    )

    # ----------------------------------------------
    # 1. VERIFY LOCKED ARTIFACTS
    # ----------------------------------------------

    assert (
        before[PIPELINE_PATH]
        == classical_metadata["model_sha256"]
        == neural_metadata["pipeline_sha256"]
        == neural_threshold_metadata["pipeline_sha256"]
    )

    assert (
        before[NEURAL_PATH]
        == neural_metadata["model_sha256"]
        == neural_threshold_metadata["model_sha256"]
    )

    assert (
        before[TRAIN_PATH]
        == classical_metadata["train_sha256"]
        == neural_metadata["train_sha256"]
        == neural_threshold_metadata["train_sha256"]
    )

    assert (
        before[TEST_PATH]
        == classical_metadata["test_sha256"]
    )

    assert neural_metadata["test_accessed"] is False

    assert (
        neural_threshold_metadata["test_accessed"]
        is False
    )

    for metadata in [
        classical_metadata,
        neural_threshold_metadata,
    ]:

        assert metadata["false_negative_cost_inr"] == 120
        assert metadata["false_positive_cost_inr"] == 15

    classical_threshold = float(
        classical_metadata["threshold"]
    )

    neural_threshold = float(
        neural_threshold_metadata["threshold"]
    )

    assert classical_threshold == 0.10

    assert neural_threshold == 0.71

    assert neural_threshold == (
        neural_threshold_metadata[
            "selected_validation"
        ]["threshold"]
    )

    print("\nLOCKED THRESHOLDS")
    print("Logistic Regression:", classical_threshold)
    print("Neural Network:", neural_threshold)
    print("Artifact identity checks: PASSED")

    # ----------------------------------------------
    # 2. LOAD IDENTICAL TEST DATA
    # ----------------------------------------------

    test = pd.read_csv(TEST_PATH)

    X_test = test.drop(columns=["cancelled"])

    y_test = test["cancelled"].astype(int).to_numpy()

    assert len(test) == 2392
    assert int(y_test.sum()) == 157

    print("\nTEST DATA")
    print("Test rows:", len(test))
    print("Positive cases:", int(y_test.sum()))
    print("Negative cases:", len(test) - int(y_test.sum()))

    # ----------------------------------------------
    # 3. CLASSICAL MODEL INFERENCE
    # ----------------------------------------------

    pipeline = joblib.load(PIPELINE_PATH)

    assert type(
        pipeline.named_steps["model"]
    ).__name__ == "LogisticRegression"

    assert np.array_equal(
        pipeline.named_steps["model"].classes_,
        np.array([0, 1]),
    )

    classical_probabilities = pipeline.predict_proba(
        X_test
    )[:, 1]

    # ----------------------------------------------
    # 4. NEURAL MODEL INFERENCE
    # ----------------------------------------------

    encoded_test = transform_features(
        pipeline,
        X_test,
    )

    assert (
        encoded_test.shape[1]
        == neural_metadata["input_dim"]
    )

    neural_model = CancelRiskMLP(
        encoded_test.shape[1]
    )

    neural_model.load_state_dict(
        torch.load(
            NEURAL_PATH,
            map_location="cpu",
            weights_only=True,
        ),
        strict=True,
    )

    neural_probabilities = predict_probabilities(
        neural_model,
        encoded_test,
    )

    for probabilities in [
        classical_probabilities,
        neural_probabilities,
    ]:

        assert len(probabilities) == len(y_test)

        assert np.isfinite(probabilities).all()

        assert (
            (probabilities >= 0)
            & (probabilities <= 1)
        ).all()

    # ----------------------------------------------
    # 5. COMPUTE TEST METRICS
    # ----------------------------------------------

    classical = calculate_metrics(
        "Logistic Regression",
        y_test,
        classical_probabilities,
        classical_threshold,
    )

    neural = calculate_metrics(
        "Neural Network",
        y_test,
        neural_probabilities,
        neural_threshold,
    )

    # Reproduce previously verified Stage 2 results.

    previous = classical_previous["selected_test"]

    for current_key, previous_key in [
        ("tn", "TN"),
        ("fp", "FP"),
        ("fn", "FN"),
        ("tp", "TP"),
    ]:

        assert (
            classical[current_key]
            == previous[previous_key]
        )

    assert abs(
        classical["pr_auc"]
        - classical_previous["test_pr_auc"]
    ) <= 1e-10

    assert abs(
        classical["cost_per_1000"]
        - previous["Cost per 1000"]
    ) <= 1e-8

    print("\nStage 2 benchmark reproduction: PASSED")

    results = pd.DataFrame([
        classical,
        neural,
    ])

    columns = [
        "model",
        "threshold",
        "pr_auc",
        "precision",
        "recall",
        "f1",
        "accuracy",
        "roc_auc",
        "cost_per_1000",
    ]

    print("\nFINAL TEST COMPARISON")

    print(
        results[columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )

    print("\nCONFUSION MATRICES")

    for result in [classical, neural]:

        print("\n", result["model"])

        for key in ["tn", "fp", "fn", "tp"]:

            print(key.upper(), result[key])

        assert sum(
            result[key]
            for key in ["tn", "fp", "fn", "tp"]
        ) == len(y_test)

    cost_difference = (
        neural["cost_per_1000"]
        - classical["cost_per_1000"]
    )

    pr_auc_difference = (
        neural["pr_auc"]
        - classical["pr_auc"]
    )

    print("\nNEURAL MINUS CLASSICAL")
    print("PR-AUC difference:", pr_auc_difference)
    print("Cost difference per 1000:", cost_difference)

    # ----------------------------------------------
    # 6. RETROSPECTIVE RECOMMENDATION
    # ----------------------------------------------

    cheaper = (
        "Neural Network"
        if cost_difference < 0
        else "Logistic Regression"
        if cost_difference > 0
        else "Neither model"
    )

    if cost_difference < 0:
        cost_statement = (
            "Neural Network has the lower observed operating cost. "
        )
    elif cost_difference > 0:
        cost_statement = (
            "Logistic Regression has the lower observed operating cost. "
        )
    else:
        cost_statement = (
            "Both models have equal observed operating cost. "
        )

    recommendation = (
        "Retain Logistic Regression as the production "
        "model selected by Stage 2 training-only "
        "cross-validation. On the shared test set, "
        f"Logistic Regression achieves PR-AUC "
        f"{classical['pr_auc']:.4f}, accuracy "
        f"{classical['accuracy']:.4f}, and cost "
        f"INR {classical['cost_per_1000']:.2f} per "
        "1,000 orders. The neural challenger achieves "
        f"PR-AUC {neural['pr_auc']:.4f}, accuracy "
        f"{neural['accuracy']:.4f}, and cost "
        f"INR {neural['cost_per_1000']:.2f}. "
        f"{cost_statement}"
        "Logistic Regression offers simpler coefficient "
        "interpretation and deployment. Treat the test "
        "comparison as retrospective evidence, not a "
        "new model-selection procedure. Any production "
        "switch requires confirmation using independent "
        "validation data."
    )
    assert len(recommendation.split()) <= 150

    print("\nRECOMMENDATION")
    print(recommendation)
    print("Recommendation words:", len(recommendation.split()))

    # ----------------------------------------------
    # 7. PROTECT PRODUCTION ARTIFACTS
    # ----------------------------------------------

    after = {
        path: sha256(path)
        for path in protected_paths
    }

    assert before == after

    # ----------------------------------------------
    # 8. GENERATE REPORT
    # ----------------------------------------------

    lines = [
        MARKER,
        "",
        "### Evaluation Protocol",
        "",
        "- Identical held-out test set: 2,392 orders.",
        "- Positive cases: 157.",
        "- Same fitted Stage 2 preprocessing.",
        "- Classical threshold selected by training OOF cost.",
        "- Neural threshold selected by validation cost.",
        "- Both thresholds fixed before test evaluation.",
        "- False negative cost: INR 120.",
        "- False positive cost: INR 15.",
        "- No model fitting or threshold tuning on test data.",
        "",
        "### Test Results",
        "",
        "| Metric | Logistic Regression | Neural Network |",
        "|---|---:|---:|",
    ]

    for label, key in [
        ("Threshold", "threshold"),
        ("PR-AUC", "pr_auc"),
        ("ROC-AUC", "roc_auc"),
        ("Accuracy", "accuracy"),
        ("Precision", "precision"),
        ("Recall", "recall"),
        ("F1-score", "f1"),
        ("Cost per 1,000 orders (INR)", "cost_per_1000"),
    ]:

        lines.append(
            f"| {label} "
            f"| {classical[key]:.6f} "
            f"| {neural[key]:.6f} |"
        )

    lines.extend([
        "",
        "### Confusion Matrices",
        "",
        "| Outcome | Logistic Regression | Neural Network |",
        "|---|---:|---:|",
    ])

    for key in ["tn", "fp", "fn", "tp"]:

        lines.append(
            f"| {key.upper()} "
            f"| {classical[key]} "
            f"| {neural[key]} |"
        )

    lines.extend([
        "",
        "### Operating Cost Comparison",
        "",
        f"- Neural minus classical cost per 1,000: "
        f"INR {cost_difference:.6f}",
        f"- Neural minus classical PR-AUC: "
        f"{pr_auc_difference:.6f}",
        "",
        "### Recommendation",
        "",
        recommendation,
        "",
        f"Word count: {len(recommendation.split())}",
        "",
        "### Limitations",
        "",
        "- Neural validation was reused for early stopping "
        "and threshold selection.",
        "- Fitted preprocessing includes neural validation rows.",
        "- The classical and neural fitting budgets differ.",
        "- The test set was evaluated in earlier project runs.",
        "- The current comparison is an audit re-evaluation.",
        "- Production model and threshold remain unchanged.",
        "",
    ])

    section = "\n".join(lines)

    existing_report = REPORT_PATH.read_text(
        encoding="utf-8"
    )

    assert MARKER in existing_report

    # Replace Task 21 instead of appending duplicates.

    prefix = existing_report.split(
        MARKER,
        maxsplit=1,
    )[0].rstrip()

    REPORT_PATH.write_text(
        prefix + "\n\n" + section,
        encoding="utf-8",
    )

    COMPARISON_PATH.write_text(
        "# Part B - Cancellation Model Comparison\n\n"
        + section,
        encoding="utf-8",
    )

    payload = {
        "test_rows": len(test),
        "positive_cases": int(y_test.sum()),
        "classical": classical,
        "neural": neural,
        "neural_minus_classical_cost": cost_difference,
        "neural_minus_classical_pr_auc": pr_auc_difference,
        "recommendation": recommendation,
        "recommendation_word_count": len(
            recommendation.split()
        ),
        "pipeline_sha256": before[PIPELINE_PATH],
        "neural_sha256": before[NEURAL_PATH],
        "test_sha256": before[TEST_PATH],
        "thresholds_locked_before_test": True,
        "test_used_for_tuning": False,
        "production_model_changed": False,
    }

    OUTPUT_PATH.write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )

    print("\nFINAL VERIFICATION")
    print("Identical test rows: PASSED")
    print("Classical benchmark reproduced: PASSED")
    print("Thresholds locked: PASSED")
    print("Protected artifacts unchanged: PASSED")
    print("Models retrained: NO")
    print("Test threshold tuning: NO")
    print("Production model changed: NO")

    print("\nSaved:", REPORT_PATH)
    print("Saved:", COMPARISON_PATH)
    print("Saved:", OUTPUT_PATH)

    print("\nTASK 21 COMPARISON COMPLETE")


if __name__ == "__main__":
    main()
