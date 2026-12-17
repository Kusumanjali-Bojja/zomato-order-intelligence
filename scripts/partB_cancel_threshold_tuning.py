"""Fold-safe business-cost threshold tuning for cancellation risk."""

from pathlib import Path
import sys
import json
import hashlib

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
)
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cancel_features import TARGET
from src.cancel_preprocessing import make_cancel_pipeline

REPORT_PATH = ROOT / "reports" / "partB_cancel_threshold_tuning.md"

METRICS_PATH = ROOT / "reports" / "partB_cancel_threshold_metrics.json"

CV_PATH = ROOT / "reports" / "partB_cancel_cv_metrics.json"

TRAIN_PATH = ROOT / "data" / "train.csv"
TEST_PATH = ROOT / "data" / "test.csv"

FN_COST = 120
FP_COST = 15
SEED = 42


def calculate_metrics(y_true, probabilities, threshold):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    total_cost = FN_COST * fn + FP_COST * fp

    return {
        "Threshold": float(threshold),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "Precision": float(precision_score(
            y_true, predictions, zero_division=0
        )),
        "Recall": float(recall_score(
            y_true, predictions, zero_division=0
        )),
        "F1": float(f1_score(
            y_true, predictions, zero_division=0
        )),
        "Total Cost INR": int(total_cost),
        "Cost per 1000": float(
            total_cost / len(y_true) * 1000
        ),
    }


def main():

    cv_results = json.loads(
        CV_PATH.read_text(encoding="utf-8")
    )

    assert cv_results["selected_model"] == (
        "Logistic Regression - Default"
    )

    train = pd.read_csv(TRAIN_PATH)

    X_train = train.drop(columns=[TARGET])
    y_train = train[TARGET].astype(int)

    assert len(train) == 9568
    assert int(y_train.sum()) == 626

    pipeline = make_cancel_pipeline(
        LogisticRegression(max_iter=2000),
        linear=True,
    )

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED,
    )

    print("=" * 65)
    print("FOLD-SAFE BUSINESS COST THRESHOLD TUNING")
    print("=" * 65)

    print("Selected model: Default Logistic Regression")
    print("Training rows:", len(train))
    print("Generating out-of-fold probabilities...")

    oof_probabilities = cross_val_predict(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]

    assert len(oof_probabilities) == len(train)
    assert np.isfinite(oof_probabilities).all()

    assert (
        (oof_probabilities >= 0)
        & (oof_probabilities <= 1)
    ).all()

    print("OOF probability count:", len(oof_probabilities))
    print("OOF probability verification: PASSED")

    thresholds = np.round(
        np.arange(0.05, 0.951, 0.01),
        2,
    )

    sweep = pd.DataFrame([
        calculate_metrics(
            y_train,
            oof_probabilities,
            threshold,
        )
        for threshold in thresholds
    ])

    assert len(sweep) == 91

    best = sweep.sort_values(
        ["Total Cost INR", "Threshold"],
        ascending=[True, True],
    ).iloc[0]

    best_threshold = float(best["Threshold"])

    best_oof = calculate_metrics(
        y_train,
        oof_probabilities,
        best_threshold,
    )

    default_oof = calculate_metrics(
        y_train,
        oof_probabilities,
        0.50,
    )

    print("\nTOP 10 LOWEST-COST THRESHOLDS")

    print(
        sweep.sort_values(
            ["Total Cost INR", "Threshold"]
        ).head(10).round(6).to_string(index=False)
    )

    print("\nSELECTED THRESHOLD:", best_threshold)

    print("Selected OOF cost per 1000:",
          round(best_oof["Cost per 1000"], 2))

    print("Default OOF cost per 1000:",
          round(default_oof["Cost per 1000"], 2))

    print("Test accessed during selection: NO")

    # Threshold is fixed before accessing test data.
    test = pd.read_csv(TEST_PATH)

    X_test = test.drop(columns=[TARGET])
    y_test = test[TARGET].astype(int)

    assert len(test) == 2392
    assert int(y_test.sum()) == 157

    assert set(train["order_id"]).isdisjoint(
        test["order_id"]
    )

    pipeline.fit(X_train, y_train)

    test_probabilities = pipeline.predict_proba(
        X_test
    )[:, 1]

    assert np.isfinite(test_probabilities).all()

    assert (
        (test_probabilities >= 0)
        & (test_probabilities <= 1)
    ).all()

    selected_test = calculate_metrics(
        y_test,
        test_probabilities,
        best_threshold,
    )

    default_test = calculate_metrics(
        y_test,
        test_probabilities,
        0.50,
    )

    dummy_cost = (
        FN_COST * int(y_test.sum())
        / len(y_test) * 1000
    )

    pr_auc = float(average_precision_score(
        y_test, test_probabilities
    ))

    roc_auc = float(roc_auc_score(
        y_test, test_probabilities
    ))

    comparison = pd.DataFrame([
        {
            "Scenario": "Default threshold",
            **default_test,
        },
        {
            "Scenario": "Optimized threshold",
            **selected_test,
        },
    ])

    savings = (
        default_test["Cost per 1000"]
        - selected_test["Cost per 1000"]
    )

    savings_percent = (
        savings
        / default_test["Cost per 1000"]
        * 100
    )

    baseline_savings = (
        dummy_cost
        - selected_test["Cost per 1000"]
    ) / dummy_cost * 100

    print("\nTEST THRESHOLD COMPARISON")

    print(comparison.round(6).to_string(index=False))

    print("\nTest PR-AUC:", round(pr_auc, 6))
    print("Test ROC-AUC:", round(roc_auc, 6))

    print("Dummy cost per 1000:", round(dummy_cost, 2))
    print("Cost savings per 1000:", round(savings, 2))

    print("Savings versus default threshold:",
          round(savings_percent, 4), "%")

    print("Savings versus dummy baseline:",
          round(baseline_savings, 4), "%")

    report = [
        "# Part B - Cancellation Threshold Optimization",
        "",
        "## Methodology",
        "",
        "- Model: Default Logistic Regression",
        "- Selection: highest mean training CV average precision.",
        "- Training rows: 9568",
        "- Test rows: 2392",
        "- Stratified five-fold CV, shuffle=True, seed=42.",
        "- Fold-safe imputation, scaling and encoding.",
        "- Threshold selected using training OOF probabilities.",
        "- Threshold range: 0.05 to 0.95, step 0.01.",
        "- Ties resolved using the lower threshold.",
        "- False negative cost: INR 120.",
        "- False positive cost: INR 15.",
        "- Test data accessed only after threshold selection.",
        "",
        "## Complete OOF threshold sweep",
        "",
        sweep.to_markdown(
            index=False, floatfmt=".6f"
        ),
        "",
        "## Selected threshold",
        "",
        f"- Threshold: {best_threshold:.2f}",
        f"- Selected OOF cost per 1000: INR {best_oof['Cost per 1000']:.2f}",
        f"- Default OOF cost per 1000: INR {default_oof['Cost per 1000']:.2f}",
        "",
        "## Test evaluation",
        "",
        comparison.to_markdown(
            index=False, floatfmt=".6f"
        ),
        "",
        f"- Test PR-AUC: {pr_auc:.6f}",
        f"- Test ROC-AUC: {roc_auc:.6f}",
        f"- Dummy baseline cost per 1000: INR {dummy_cost:.2f}",
        f"- Savings per 1000 versus default threshold: INR {savings:.2f}",
        f"- Savings versus default threshold: {savings_percent:.4f}%",
        f"- Savings versus dummy baseline: {baseline_savings:.4f}%",
        "",
        "## Limitations",
        "",
        "- Costs are project assumptions, not observed financial losses.",
        "- The test set has been examined in earlier experiments.",
        "- Results are audit re-evaluations, not pristine holdout estimates.",
        "- OOF threshold-selection cost is not an independent estimate.",
        "- The production model and threshold remain unchanged pending final serialization.",
        "",
    ]

    REPORT_PATH.write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    payload = {
        "model": "LogisticRegression",
        "model_parameters": {
            "max_iter": 2000,
        },
        "selection_method": (
            "5-fold out-of-fold business cost minimization"
        ),
        "threshold": best_threshold,
        "false_negative_cost_inr": FN_COST,
        "false_positive_cost_inr": FP_COST,
        "oof_cost_inr_per_1000_orders": (
            best_oof["Cost per 1000"]
        ),
        "threshold_range": [0.05, 0.95],
        "threshold_step": 0.01,
        "cv_splits": 5,
        "cv_shuffle": True,
        "cv_random_state": SEED,
        "train_sha256": hashlib.sha256(
            TRAIN_PATH.read_bytes()
        ).hexdigest(),
        "test_sha256": hashlib.sha256(
            TEST_PATH.read_bytes()
        ).hexdigest(),
        "selected_oof": best_oof,
        "default_oof": default_oof,
        "selected_test": selected_test,
        "default_test": default_test,
        "test_pr_auc": pr_auc,
        "test_roc_auc": roc_auc,
        "dummy_cost_per_1000": dummy_cost,
        "savings_percent": savings_percent,
        "baseline_savings_percent": baseline_savings,
    }

    METRICS_PATH.write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )

    print("\nReport saved:", REPORT_PATH)
    print("Metrics saved:", METRICS_PATH)

    print("Threshold candidates evaluated:", len(sweep))
    print("ALL THRESHOLD TUNING CHECKS: PASSED")
    print("Production model overwritten: NO")
    print("Production threshold overwritten: NO")


if __name__ == "__main__":
    main()
