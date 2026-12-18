
"""Part E3: Automated data, model and output release gates."""

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    mean_squared_error,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Release acceptance criteria
EXPECTED_RAW_COLUMNS = 17
EXPECTED_ETA_FEATURES = 31
EXPECTED_CANCEL_FEATURES = 34

DEFAULT_MINORITY_SHARE = 0.05
MIN_ETA_IMPROVEMENT = 0.30
MIN_PR_AUC_MULTIPLIER = 2.0


def record_check(checks, name, passed, reason):
    """Store the outcome and reason for an individual check."""
    checks.append({
        "name": name,
        "passed": bool(passed),
        "reason": reason,
    })


def print_gate(name, checks):
    """Print all checks and return the overall gate status."""
    print("\n" + "=" * 65)
    print(name)
    print("=" * 65)

    for check in checks:
        status = "PASS" if check["passed"] else "FAIL"

        print(
            f"[{status}] {check['name']}: "
            f"{check['reason']}"
        )

    passed = all(check["passed"] for check in checks)

    print(
        f"\nGate result: {'PASS' if passed else 'FAIL'}"
    )

    return passed


def data_quality_gate(
    train,
    eta_pipeline,
    cancel_pipeline,
    minority_threshold,
):
    """Validate training data and fitted preprocessing."""

    checks = []

    record_check(
        checks,
        "Raw column count",
        train.shape[1] == EXPECTED_RAW_COLUMNS,
        f"Actual={train.shape[1]}, "
        f"expected={EXPECTED_RAW_COLUMNS}",
    )

    target = train["cancelled"]

    binary_target = (
        target.notna().all()
        and set(target.unique()) == {0, 1}
    )

    record_check(
        checks,
        "Binary cancellation target",
        binary_target,
        f"Unique values={target.unique().tolist()}",
    )

    minority_share = (
        target.value_counts(normalize=True).min()
        if binary_target else 0.0
    )

    record_check(
        checks,
        "Minority-class share",
        minority_share >= minority_threshold,
        f"Actual={minority_share:.4%}, "
        f"minimum={minority_threshold:.2%}",
    )

    # Check raw predictor columns, excluding identifiers,
    # targets, outcomes and audit-only fields.
    excluded_columns = [
        "order_id",
        "customer_id",
        "delivery_time_min",
        "cancelled",
        "refund_issued",
        "is_value_outlier",
    ]

    raw_features = train.drop(
        columns=excluded_columns,
        errors="ignore",
    )

    constant_raw = [
        col for col in raw_features.columns
        if raw_features[col].nunique(dropna=True) <= 1
    ]

    record_check(
        checks,
        "Constant raw features",
        len(constant_raw) == 0,
        f"Constant columns={constant_raw}",
    )

    pipelines = [
        ("ETA", eta_pipeline, EXPECTED_ETA_FEATURES),
        (
            "Cancellation",
            cancel_pipeline,
            EXPECTED_CANCEL_FEATURES,
        ),
    ]

    for name, pipeline, expected_count in pipelines:

        transformed = pipeline[:-1].transform(train)

        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()

        transformed = np.asarray(transformed)

        actual_count = transformed.shape[1]

        model_count = (
            pipeline.steps[-1][1].n_features_in_
        )

        record_check(
            checks,
            f"{name} feature count",
            actual_count == expected_count == model_count,
            f"Actual={actual_count}, "
            f"expected={expected_count}, "
            f"model={model_count}",
        )

        missing_count = int(
            np.isnan(transformed).sum()
        )

        infinite_count = int(
            np.isinf(transformed).sum()
        )

        record_check(
            checks,
            f"{name} missing values after preprocessing",
            missing_count == 0,
            f"Missing values={missing_count}",
        )

        record_check(
            checks,
            f"{name} finite features",
            infinite_count == 0,
            f"Infinite values={infinite_count}",
        )

        constant_indices = np.where(
            np.ptp(transformed, axis=0) == 0
        )[0].tolist()

        record_check(
            checks,
            f"{name} constant encoded features",
            len(constant_indices) == 0,
            f"Constant indices={constant_indices}",
        )

    return checks


def model_gate(
    train,
    test,
    eta_predictions,
    cancel_probabilities,
):
    """Validate predictive performance on held-out test data."""

    checks = []

    # Baseline predicts the training target mean.
    baseline_predictions = np.full(
        len(test),
        train["delivery_time_min"].mean(),
    )

    baseline_rmse = np.sqrt(
        mean_squared_error(
            test["delivery_time_min"],
            baseline_predictions,
        )
    )

    eta_finite = np.isfinite(eta_predictions).all()

    if eta_finite:

        eta_rmse = np.sqrt(
            mean_squared_error(
                test["delivery_time_min"],
                eta_predictions,
            )
        )

        improvement = 1 - eta_rmse / baseline_rmse

    else:

        eta_rmse = float("inf")
        improvement = float("-inf")

    record_check(
        checks,
        "ETA RMSE improvement",
        improvement >= MIN_ETA_IMPROVEMENT,
        f"Baseline RMSE={baseline_rmse:.6f}, "
        f"model RMSE={eta_rmse:.6f}, "
        f"improvement={improvement:.2%}, "
        f"required={MIN_ETA_IMPROVEMENT:.0%}",
    )

    nan_count = int(
        np.isnan(cancel_probabilities).sum()
    )

    record_check(
        checks,
        "Cancellation probability NaN check",
        nan_count == 0,
        f"NaN probabilities={nan_count}",
    )

    valid_probabilities = (
        np.isfinite(cancel_probabilities).all()
        and np.all(cancel_probabilities >= 0)
        and np.all(cancel_probabilities <= 1)
    )

    record_check(
        checks,
        "Cancellation probability range",
        valid_probabilities,
        "All probabilities must be finite and within [0, 1]",
    )

    positive_rate = test["cancelled"].mean()

    required_pr_auc = (
        MIN_PR_AUC_MULTIPLIER * positive_rate
    )

    if valid_probabilities:

        pr_auc = average_precision_score(
            test["cancelled"],
            cancel_probabilities,
        )

    else:

        pr_auc = float("nan")

    record_check(
        checks,
        "Cancellation PR-AUC",
        valid_probabilities and pr_auc >= required_pr_auc,
        f"Average precision={pr_auc:.6f}, "
        f"positive rate={positive_rate:.6f}, "
        f"required={required_pr_auc:.6f}",
    )

    return checks


def output_gate(eta_predictions, cancel_labels):
    """Validate the final model outputs."""

    checks = []

    unique_labels = set(
        np.unique(cancel_labels).tolist()
    )

    record_check(
        checks,
        "Cancellation output labels",
        unique_labels.issubset({0, 1}),
        f"Unique labels={sorted(unique_labels)}",
    )

    valid_eta = (
        np.isfinite(eta_predictions).all()
        and np.all(eta_predictions > 0)
    )

    record_check(
        checks,
        "Positive ETA predictions",
        valid_eta,
        f"Minimum ETA={np.min(eta_predictions):.6f}, "
        f"maximum ETA={np.max(eta_predictions):.6f}",
    )

    return checks


def main():

    parser = argparse.ArgumentParser(
        description="Run model release gates"
    )

    parser.add_argument(
        "--simulate-failure",
        action="store_true",
        help="Introduce a constant training feature",
    )

    parser.add_argument(
        "--minority-threshold",
        type=float,
        default=DEFAULT_MINORITY_SHARE,
        help="Minimum acceptable minority-class share",
    )

    args = parser.parse_args()

    if not 0 <= args.minority_threshold <= 0.5:
        parser.error(
            "Minority threshold must be between 0 and 0.5"
        )

    print("=" * 65)
    print("PART E3 - AUTOMATED RELEASE GATES")
    print("=" * 65)

    train = pd.read_csv(ROOT / "data" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv")

    eta_pipeline = joblib.load(
        ROOT / "models" / "eta_pipeline.joblib"
    )

    cancel_pipeline = joblib.load(
        ROOT / "models" / "cancel_pipeline.joblib"
    )

    with open(
        ROOT / "models" / "cancel_threshold.json",
        encoding="utf-8",
    ) as file:
        threshold = float(json.load(file)["threshold"])

    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Invalid cancellation threshold")

    print("Training rows:", len(train))
    print("Testing rows:", len(test))
    print("Cancellation threshold:", threshold)
    print(
        "Minimum minority share:",
        f"{args.minority_threshold:.2%}",
    )

    # The failure simulation never changes the original CSV.
    gate_train = train.copy()

    if args.simulate_failure:

        print("\nMode: DELIBERATE FAILURE")
        print("Setting order_value_inr to a constant")

        gate_train["order_value_inr"] = 500.0

    else:

        print("\nMode: NORMAL RELEASE CHECK")

    data_checks = data_quality_gate(
        gate_train,
        eta_pipeline,
        cancel_pipeline,
        args.minority_threshold,
    )

    data_passed = print_gate(
        "GATE 1 - DATA QUALITY",
        data_checks,
    )

    # Evaluate saved models without retraining.
    eta_predictions = eta_pipeline.predict(test)

    cancel_probabilities = (
        cancel_pipeline.predict_proba(test)[:, 1]
    )

    cancel_labels = (
        cancel_probabilities >= threshold
    ).astype(int)

    model_checks = model_gate(
        train,
        test,
        eta_predictions,
        cancel_probabilities,
    )

    model_passed = print_gate(
        "GATE 2 - MODEL QUALITY",
        model_checks,
    )

    output_checks = output_gate(
        eta_predictions,
        cancel_labels,
    )

    output_passed = print_gate(
        "GATE 3 - OUTPUT QUALITY",
        output_checks,
    )

    all_passed = all([
        data_passed,
        model_passed,
        output_passed,
    ])

    print("\n" + "=" * 65)
    print("FINAL RELEASE DECISION")
    print("=" * 65)

    print("Data quality:", "PASS" if data_passed else "FAIL")
    print("Model quality:", "PASS" if model_passed else "FAIL")
    print("Output quality:", "PASS" if output_passed else "FAIL")

    print(
        "Release:",
        "APPROVED" if all_passed else "BLOCKED",
    )

    exit_code = 0 if all_passed else 1

    print("Exit code:", exit_code)

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
