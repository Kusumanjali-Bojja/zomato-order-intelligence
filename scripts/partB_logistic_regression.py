"""Cancellation classification using default and balanced logistic regression."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cancel_features import TARGET, FEATURES
from src.cancel_preprocessing import make_cancel_pipeline

REPORT_PATH = ROOT / "reports" / "partB_logistic_regression.md"


def evaluate_model(name, pipeline, X_test, y_test):

    probabilities = pipeline.predict_proba(X_test)[:, 1]
    predictions = pipeline.predict(X_test)

    cm = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test, predictions, zero_division=0
    )

    recall = recall_score(
        y_test, predictions, zero_division=0
    )

    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    manual_accuracy = (tn + tp) / cm.sum()

    manual_precision = (
        tp / (tp + fp) if tp + fp else 0
    )

    manual_recall = (
        tp / (tp + fn) if tp + fn else 0
    )

    manual_f1 = (
        2 * tp / (2 * tp + fp + fn)
        if 2 * tp + fp + fn else 0
    )

    assert np.isclose(accuracy, manual_accuracy)
    assert np.isclose(precision, manual_precision)
    assert np.isclose(recall, manual_recall)
    assert np.isclose(f1, manual_f1)

    assert cm.sum() == len(y_test)
    assert tp + fn == int(y_test.sum())
    assert np.isfinite(probabilities).all()

    assert (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all()

    pr_auc = average_precision_score(
        y_test, probabilities
    )

    roc_auc = roc_auc_score(
        y_test, probabilities
    )

    cost = (
        120 * fn + 15 * fp
    ) / len(y_test) * 1000

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    print("Confusion matrix:")
    print(cm)

    print("TN:", tn, "FP:", fp)
    print("FN:", fn, "TP:", tp)

    print("Accuracy:", round(accuracy, 6))
    print("Precision:", round(precision, 6))
    print("Recall:", round(recall, 6))
    print("F1:", round(f1, 6))
    print("PR-AUC:", round(pr_auc, 6))
    print("ROC-AUC:", round(roc_auc, 6))
    print("Cost per 1000 orders:", round(cost, 2))

    print("Manual accuracy:", round(manual_accuracy, 6))
    print("Manual precision:", round(manual_precision, 6))
    print("Manual recall:", round(manual_recall, 6))
    print("Manual F1:", round(manual_f1, 6))

    print("Manual metric assertions: PASSED")

    return {
        "Model": name,
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "PR-AUC": pr_auc,
        "ROC-AUC": roc_auc,
        "Cost per 1000": cost,
        "predictions": predictions,
        "probabilities": probabilities,
        "cm": cm,
    }


def main():

    train = pd.read_csv(ROOT / "data" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv")

    X_train = train.drop(columns=[TARGET])
    y_train = train[TARGET].astype(int)

    X_test = test.drop(columns=[TARGET])
    y_test = test[TARGET].astype(int)

    assert len(train) == 9568
    assert len(test) == 2392

    assert set(train["order_id"]).isdisjoint(
        test["order_id"]
    )

    print("Training rows:", len(train))
    print("Test rows:", len(test))
    print("Approved features:", FEATURES)

    models = {
        "Default Logistic Regression":
            LogisticRegression(max_iter=2000),

        "Balanced Logistic Regression":
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
            ),
    }

    results = []

    for name, classifier in models.items():

        pipeline = make_cancel_pipeline(
            classifier,
            linear=True,
        )

        pipeline.fit(X_train, y_train)

        selected = pipeline.named_steps[
            "build_features"
        ].transform(X_train)

        encoded = pipeline.named_steps[
            "preprocessor"
        ].transform(selected)

        design = np.column_stack([
            np.ones(len(encoded)),
            encoded,
        ])

        rank = np.linalg.matrix_rank(design)

        assert rank == design.shape[1]

        print("\nDesign matrix rank:",
              rank, "/", design.shape[1])

        results.append(
            evaluate_model(
                name,
                pipeline,
                X_test,
                y_test,
            )
        )

    columns = [
        "Model", "TN", "FP", "FN", "TP",
        "Accuracy", "Precision", "Recall", "F1",
        "PR-AUC", "ROC-AUC", "Cost per 1000",
    ]

    comparison = pd.DataFrame([
        {key: result[key] for key in columns}
        for result in results
    ])

    print("\nMODEL COMPARISON")
    print(comparison.round(4).to_string(index=False))

    default = results[0]
    balanced = results[1]

    examples = pd.DataFrame({
        "order_id": test["order_id"].head(5).values,
        "actual": y_test.head(5).values,
        "default_probability": default["probabilities"][:5],
        "default_prediction": default["predictions"][:5],
        "balanced_probability": balanced["probabilities"][:5],
        "balanced_prediction": balanced["predictions"][:5],
    })

    print("\nFIVE TEST ORDER PREDICTIONS")
    print(examples.round(6).to_string(index=False))

    report = [
        "# Part B - Logistic Regression Cancellation Classification",
        "",
        "## Dataset and methodology",
        "",
        "- Training rows: 9568",
        "- Test rows: 2392",
        "- Target: cancelled",
        "- Approved features: 9",
        "- Classification threshold: 0.50",
        "- Source: cleaned train.csv and test.csv",
        "- Median/mode imputation fitted on training only.",
        "- Numeric features standardized.",
        "- One-hot encoding uses drop-first.",
        "- Full design matrix rank verified.",
        "- Test data used for evaluation only.",
        "- Preparation time and rider load are assumed available at prediction time.",
        "",
        "## Model comparison",
        "",
        comparison.to_markdown(
            index=False, floatfmt=".6f"
        ),
        "",
    ]

    for result in results:

        tn = result["TN"]
        fp = result["FP"]
        fn = result["FN"]
        tp = result["TP"]

        report.extend([
            f"## {result['Model']}",
            "",
            "Confusion matrix: rows actual, columns predicted.",
            "",
            "```text",
            str(result["cm"]),
            "```",
            "",
            "### Manual metric verification",
            "",
            f"- Accuracy: ({tn} + {tp}) / {tn+fp+fn+tp} = {result['Accuracy']:.6f}",
            f"- Precision: {tp} / ({tp} + {fp}) = {result['Precision']:.6f}",
            f"- Recall: {tp} / ({tp} + {fn}) = {result['Recall']:.6f}",
            f"- F1: (2 x {tp}) / (2 x {tp} + {fp} + {fn}) = {result['F1']:.6f}",
            "- All manual metric assertions: PASSED",
            "",
        ])

    report.extend([
        "## Five test order predictions",
        "",
        examples.to_markdown(
            index=False, floatfmt=".6f"
        ),
        "",
        "## Interpretation",
        "",
        f"- Default recall: {default['Recall']:.6f}",
        f"- Balanced recall: {balanced['Recall']:.6f}",
        f"- Default false negatives: {default['FN']}",
        f"- Balanced false negatives: {balanced['FN']}",
        "- Class weighting increases the importance of cancellation cases.",
        "- Accuracy alone is insufficient for this imbalanced problem.",
        "- Business cost uses INR 120 per FN and INR 15 per FP.",
        "- Final model selection will use training cross-validation.",
        "- These results are audit re-evaluations of a previously examined test set.",
        "",
    ])

    REPORT_PATH.write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    print("\nReport saved:", REPORT_PATH)
    print("ALL LOGISTIC REGRESSION CHECKS: PASSED")
    print("Final model artifact overwritten: NO")


if __name__ == "__main__":
    main()
