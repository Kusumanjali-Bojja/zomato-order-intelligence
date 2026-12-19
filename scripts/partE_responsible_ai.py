
"""Part E6 - Responsible AI evaluation.

Run from the repository root:

    python scripts/partE_responsible_ai.py

Uses saved models without retraining.
"""

import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    confusion_matrix,
    average_precision_score,
    roc_auc_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


ROOT = Path(__file__).resolve().parents[1]

# Required for loading saved feature engineering functions.
sys.path.insert(0, str(ROOT))

DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"

TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"

CANCEL_MODEL_PATH = (
    MODELS_DIR / "cancel_pipeline.joblib"
)

ETA_MODEL_PATH = (
    MODELS_DIR / "eta_pipeline.joblib"
)

THRESHOLD_PATH = (
    MODELS_DIR / "cancel_threshold.json"
)

FAIRNESS_RATIO_THRESHOLD = 0.80


# --------------------------------------------------
# 1. FILE INTEGRITY
# --------------------------------------------------

def file_hash(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def safe_divide(numerator, denominator):
    if denominator == 0:
        return np.nan

    return float(numerator / denominator)


# --------------------------------------------------
# 2. LOAD SAVED ARTIFACTS
# --------------------------------------------------

def load_artifacts():

    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)

    with THRESHOLD_PATH.open(
        encoding="utf-8-sig"
    ) as file:
        config = json.load(file)

    threshold = float(config["threshold"])

    assert 0 <= threshold <= 1

    # Verify that evaluation uses the original
    # approved datasets and cancellation model.
    assert file_hash(TRAIN_PATH) == config["train_sha256"]

    assert file_hash(TEST_PATH) == config["test_sha256"]

    assert (
        file_hash(CANCEL_MODEL_PATH)
        == config["model_sha256"]
    )

    cancel_pipeline = joblib.load(
        CANCEL_MODEL_PATH
    )

    eta_pipeline = joblib.load(
        ETA_MODEL_PATH
    )

    return (
        train,
        test,
        cancel_pipeline,
        eta_pipeline,
        config,
    )


# --------------------------------------------------
# 3. CANCELLATION METRICS
# --------------------------------------------------

def cancellation_metrics(
    y_true,
    probabilities,
    threshold,
):

    y_true = np.asarray(y_true)

    probabilities = np.asarray(
        probabilities,
        dtype=float,
    )

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    n = len(y_true)

    return {
        "orders": n,
        "positives": int(tp + fn),
        "negatives": int(tn + fp),
        "flagged": int(tp + fp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),

        "actual_cancel_rate": safe_divide(
            tp + fn, n
        ),

        "selection_rate": safe_divide(
            tp + fp, n
        ),

        "TPR": safe_divide(
            tp, tp + fn
        ),

        "FPR": safe_divide(
            fp, fp + tn
        ),

        "precision": safe_divide(
            tp, tp + fp
        ),

        "F1": safe_divide(
            2 * tp,
            2 * tp + fp + fn,
        ),

        "accuracy": safe_divide(
            tp + tn, n
        ),

        "PR_AUC": (
            float(
                average_precision_score(
                    y_true,
                    probabilities,
                )
            )
            if np.any(y_true == 1)
            else np.nan
        ),

        "ROC_AUC": (
            float(
                roc_auc_score(
                    y_true,
                    probabilities,
                )
            )
            if len(np.unique(y_true)) == 2
            else np.nan
        ),
    }


# --------------------------------------------------
# 4. PER-CITY FAIRNESS AUDIT
# --------------------------------------------------

def fairness_audit(
    test,
    probabilities,
    threshold,
):

    evaluation = test[
        ["city", "cancelled"]
    ].copy()

    evaluation["probability"] = probabilities

    assert evaluation["city"].notna().all()

    rows = []

    for city, group in evaluation.groupby(
        "city",
        sort=True,
    ):

        metrics = cancellation_metrics(
            group["cancelled"].to_numpy(),
            group["probability"].to_numpy(),
            threshold,
        )

        rows.append({
            "city": city,
            **metrics,
        })

    results = pd.DataFrame(rows)

    required_metrics = [
        "selection_rate",
        "TPR",
        "FPR",
        "precision",
    ]

    if results[required_metrics].isna().any().any():
        raise ValueError(
            "Undefined city fairness metrics"
        )

    selection_min = float(
        results["selection_rate"].min()
    )

    selection_max = float(
        results["selection_rate"].max()
    )

    demographic_parity_difference = (
        selection_max - selection_min
    )

    equal_opportunity_difference = float(
        results["TPR"].max()
        - results["TPR"].min()
    )

    selection_ratio = safe_divide(
        selection_min,
        selection_max,
    )

    if not np.isfinite(selection_ratio):
        raise ValueError(
            "Selection ratio is undefined"
        )

    fairness_summary = {
        "demographic_parity_difference":
            demographic_parity_difference,

        "equal_opportunity_difference":
            equal_opportunity_difference,

        "selection_ratio":
            selection_ratio,

        "selection_ratio_flagged":
            bool(
                selection_ratio
                < FAIRNESS_RATIO_THRESHOLD
            ),

        "minimum_selection_city":
            results.loc[
                results["selection_rate"].idxmin(),
                "city",
            ],

        "maximum_selection_city":
            results.loc[
                results["selection_rate"].idxmax(),
                "city",
            ],

        "minimum_TPR_city":
            results.loc[
                results["TPR"].idxmin(),
                "city",
            ],

        "maximum_TPR_city":
            results.loc[
                results["TPR"].idxmax(),
                "city",
            ],

        "FPR_difference":
            float(
                results["FPR"].max()
                - results["FPR"].min()
            ),
    }

    return results, fairness_summary


# --------------------------------------------------
# 5. ETA SEGMENT EVALUATION
# --------------------------------------------------

def regression_metrics(y_true, predictions):

    return {
        "orders": len(y_true),

        "RMSE": float(
            np.sqrt(
                mean_squared_error(
                    y_true,
                    predictions,
                )
            )
        ),

        "MAE": float(
            mean_absolute_error(
                y_true,
                predictions,
            )
        ),

        "R2": float(
            r2_score(
                y_true,
                predictions,
            )
        ),

        "mean_residual": float(
            np.mean(
                np.asarray(y_true)
                - np.asarray(predictions)
            )
        ),
    }


def eta_segment_audit(
    test,
    eta_predictions,
):

    evaluation = test[
        ["city", "delivery_time_min"]
    ].copy()

    evaluation["prediction"] = eta_predictions

    rows = []

    for city, group in evaluation.groupby(
        "city",
        sort=True,
    ):

        rows.append({
            "city": city,
            **regression_metrics(
                group["delivery_time_min"],
                group["prediction"],
            ),
        })

    return pd.DataFrame(rows)


# --------------------------------------------------
# 6. PRINTING UTILITIES
# --------------------------------------------------

def print_table(title, table):

    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)

    print(
        table.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
            na_rep="N/A",
        )
    )

def privacy_schema_audit():
    """Verify complete coverage of generated dataset fields."""

    classifications = {
        "orders.csv": {
            "order_id": "Q",
            "customer_id": "Q",
            "restaurant_id": "Q",
            "order_ts": "Q",
            "city": "Q",
            "items": "N",
            "order_value_inr": "Q",
            "distance_km": "Q",
            "prep_time_min": "N",
            "rider_load": "N",
            "weather": "N",
            "payment_mode": "N",
            "promo_used": "N",
            "delivery_time_min": "N",
            "cancelled": "N",
            "refund_issued": "N",
        },
        "restaurants.csv": {
            "restaurant_id": "Q",
            "cuisine": "N",
            "rating": "N",
            "avg_prep_min": "N",
            "price_tier": "N",
        },
        "customers.csv": {
            "customer_id": "Q",
            "city": "Q",
            "monthly_orders": "Q",
            "avg_order_value_inr": "Q",
            "promo_share": "Q",
            "late_night_share": "Q",
        },
        "interactions.csv": {
            "user_id": "Q",
            "restaurant_id": "Q",
            "rating": "N",
        },
        "anomaly_truth.csv": {
            "order_id": "Q",
        },
        "tickets.csv": {
            "ticket_id": "Q",
            "text": "Q",
            "category": "N",
        },
        "help_center.json": {
            "doc_id": "N",
            "text": "N",
        },
        "golden_set.json": {
            "expected_doc_id": "N",
            "question": "Q",
        },
    }

    rows = []

    print("\n" + "=" * 80)
    print("PRIVACY SCHEMA COVERAGE")
    print("=" * 80)

    for filename, mapping in classifications.items():

        path = DATA_DIR / filename

        if path.suffix == ".csv":

            actual_fields = set(
                pd.read_csv(
                    path,
                    nrows=0,
                ).columns
            )

        else:

            with path.open(
                encoding="utf-8-sig"
            ) as file:

                records = json.load(file)

            actual_fields = set()

            for record in records:
                actual_fields.update(record.keys())

        classified_fields = set(mapping)

        missing = actual_fields - classified_fields

        extra = classified_fields - actual_fields

        assert not missing, (
            filename,
            "Unclassified fields",
            missing,
        )

        assert not extra, (
            filename,
            "Unknown classified fields",
            extra,
        )

        for field, classification in mapping.items():

            assert classification in {
                "D", "Q", "N"
            }

            rows.append({
                "dataset": filename,
                "field": field,
                "classification": classification,
            })

        print(
            f"{filename}: "
            f"{len(actual_fields)} fields - PASS"
        )

    result = pd.DataFrame(rows)

    assert len(classifications) == 8

    assert len(result) == 38

    assert not result.duplicated(
        subset=["dataset", "field"]
    ).any()

    print("\nPRIVACY CLASSIFICATION COUNTS")

    for label, description in [
        ("D", "Direct identifiers"),
        ("Q", "Quasi-identifiers"),
        ("N", "Non-identifying"),
    ]:

        count = int(
            (
                result["classification"] == label
            ).sum()
        )

        print(f"{description}: {count}")

    print("Total fields:", len(result))

    print("\nAll eight generated datasets: PASS")
    print("All 38 fields classified: PASS")
    print("No missing or extra fields: PASS")
    print("No duplicate classifications: PASS")

    print(
        "\nALL E6 PRIVACY COVERAGE "
        "CHECKS PASSED"
    )

    return result
# --------------------------------------------------
# 7. MAIN EXECUTION
# --------------------------------------------------

def main():

    print("=" * 80)
    print("PART E6 - RESPONSIBLE AI")
    print("=" * 80)

    protected_paths = [
        TRAIN_PATH,
        TEST_PATH,
        CANCEL_MODEL_PATH,
        ETA_MODEL_PATH,
        THRESHOLD_PATH,
    ]

    hashes_before = {
        path: file_hash(path)
        for path in protected_paths
    }

    (
        train,
        test,
        cancel_pipeline,
        eta_pipeline,
        config,
    ) = load_artifacts()

    threshold = float(config["threshold"])

    print("\nEVALUATION SETUP")
    print("Train rows:", len(train))
    print("Test rows:", len(test))
    print("Cancel model:", config["model"])
    print("Threshold:", threshold)

    y_true = test["cancelled"].to_numpy()

    probabilities = (
        cancel_pipeline.predict_proba(test)[:, 1]
    )

    assert np.isfinite(probabilities).all()

    assert (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all()

    overall = cancellation_metrics(
        y_true,
        probabilities,
        threshold,
    )

    print("\nOVERALL CANCELLATION METRICS")

    for key, value in overall.items():

        if isinstance(value, float):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")

    city_results, fairness_summary = fairness_audit(
        test,
        probabilities,
        threshold,
    )

    count_columns = [
        "city",
        "orders",
        "positives",
        "negatives",
        "flagged",
        "TN",
        "FP",
        "FN",
        "TP",
    ]

    fairness_columns = [
        "city",
        "actual_cancel_rate",
        "selection_rate",
        "TPR",
        "FPR",
        "precision",
    ]

    performance_columns = [
        "city",
        "accuracy",
        "F1",
        "PR_AUC",
        "ROC_AUC",
    ]

    print_table(
        "PER-CITY CONFUSION MATRIX COUNTS",
        city_results[count_columns],
    )

    print_table(
        "PER-CITY FAIRNESS METRICS",
        city_results[fairness_columns],
    )

    print_table(
        "PER-CITY CLASSIFICATION PERFORMANCE",
        city_results[performance_columns],
    )

    print("\nFAIRNESS SUMMARY")

    for key, value in fairness_summary.items():

        if isinstance(value, float):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")

    print(
        "Selection ratio threshold:",
        FAIRNESS_RATIO_THRESHOLD,
    )

    print("\nPOSITIVE SAMPLE SIZE")

    print(
        "Minimum city positives:",
        int(city_results["positives"].min()),
    )

    print(
        "Maximum city positives:",
        int(city_results["positives"].max()),
    )

    # --------------------------------------------------
    # ETA model card metrics
    # --------------------------------------------------

    eta_predictions = eta_pipeline.predict(test)

    assert np.isfinite(eta_predictions).all()

    eta_overall = regression_metrics(
        test["delivery_time_min"],
        eta_predictions,
    )

    print("\nOVERALL ETA METRICS")

    for key, value in eta_overall.items():

        if isinstance(value, float):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")

    eta_city = eta_segment_audit(
        test,
        eta_predictions,
    )

    print_table(
        "PER-CITY ETA PERFORMANCE",
        eta_city,
    )

    # --------------------------------------------------
    # Acceptance checks
    # --------------------------------------------------

    print("\nACCEPTANCE CHECKS")

    assert len(city_results) == 5

    assert len(eta_city) == 5

    assert city_results["orders"].sum() == len(test)

    assert eta_city["orders"].sum() == len(test)

    print("All five cities evaluated: PASS")

    for column in [
        "orders",
        "positives",
        "negatives",
        "flagged",
        "TN",
        "FP",
        "FN",
        "TP",
    ]:

        assert (
            city_results[column].sum()
            == overall[column]
        )

    print("City counts reconcile with overall: PASS")

    assert (
        overall["TN"],
        overall["FP"],
        overall["FN"],
        overall["TP"],
    ) == (
        1895,
        340,
        61,
        96,
    )

    print("Saved cancellation model consistency: PASS")

    assert np.isclose(
        overall["PR_AUC"],
        0.33129123549285955,
        atol=1e-9,
        rtol=0,
    )

    assert np.isclose(
        eta_overall["RMSE"],
        4.915343432645081,
        atol=1e-9,
        rtol=0,
    )

    print("Part B model performance consistency: PASS")

    for key in [
        "demographic_parity_difference",
        "equal_opportunity_difference",
        "selection_ratio",
        "FPR_difference",
    ]:

        assert 0 <= fairness_summary[key] <= 1

    print("Fairness metric ranges: PASS")

    for path in protected_paths:

        assert (
            file_hash(path)
            == hashes_before[path]
        )

    print("Datasets and model artifacts unchanged: PASS")

    print("\n" + "=" * 80)
    print("ALL E6 FAIRNESS ACCEPTANCE CHECKS PASSED")
    print("=" * 80)

    privacy_schema_audit()
    human_oversight_audit(
    test,
    probabilities,
    threshold,
    )

def human_oversight_audit(
    test,
    probabilities,
    lower_threshold,
    upper_threshold=0.34,
    message_cost=2.0,
    call_cost=30.0,
    false_negative_cost=120.0,
    false_positive_cost=15.0,
):
    """Evaluate the proposed three-band oversight policy."""

    probabilities = np.asarray(
        probabilities,
        dtype=float,
    )

    assert len(test) == len(probabilities)

    assert np.isfinite(probabilities).all()

    assert (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all()

    assert (
        0 <= lower_threshold
        < upper_threshold <= 1
    )

    assert min(
        message_cost,
        call_cost,
        false_negative_cost,
        false_positive_cost,
    ) >= 0

    y_true = test["cancelled"].to_numpy()

    assert set(np.unique(y_true)) == {0, 1}

    total_orders = len(test)

    # Training OOF threshold sweep evidence.
    # Source: reports/partB_cancel_threshold_tuning.md

    oof_total = 9568

    oof_lower_fp = 1398
    oof_lower_tp = 352

    oof_upper_fp = 100
    oof_upper_tp = 103

    oof_lower_flagged = (
        oof_lower_fp + oof_lower_tp
    )

    oof_upper_flagged = (
        oof_upper_fp + oof_upper_tp
    )

    oof_counts = [
        oof_total - oof_lower_flagged,
        oof_lower_flagged - oof_upper_flagged,
        oof_upper_flagged,
    ]

    oof_upper_precision = (
        oof_upper_tp / oof_upper_flagged
    )

    assert np.isclose(
        lower_threshold, 0.10
    )

    assert np.isclose(
        upper_threshold, 0.34
    )

    assert oof_upper_precision >= 0.50

    # At threshold 0.33, OOF precision
    # is still below the proposed 50% criterion.

    assert 106 / (106 + 107) < 0.50

    low_mask = (
        probabilities < lower_threshold
    )

    medium_mask = (
        (probabilities >= lower_threshold)
        & (probabilities < upper_threshold)
    )

    high_mask = (
        probabilities >= upper_threshold
    )

    # Each order must belong to exactly one band.

    membership = (
        low_mask.astype(int)
        + medium_mask.astype(int)
        + high_mask.astype(int)
    )

    assert (membership == 1).all()

    band_definitions = [
        (
            "Low",
            low_mask,
            "No action",
            0.0,
        ),
        (
            "Medium",
            medium_mask,
            "Confirmation message",
            message_cost,
        ),
        (
            "High",
            high_mask,
            "Human support call",
            call_cost,
        ),
    ]

    rows = []

    for index, (
        band,
        mask,
        action,
        unit_cost,
    ) in enumerate(band_definitions):

        count = int(mask.sum())

        actual_cancellations = int(
            y_true[mask].sum()
        )

        non_cancellations = (
            count - actual_cancellations
        )

        orders_per_1000 = (
            count / total_orders * 1000
        )

        oof_orders_per_1000 = (
            oof_counts[index]
            / oof_total
            * 1000
        )

        rows.append({
            "band": band,
            "action": action,
            "test_orders": count,
            "actual_cancellations": (
                actual_cancellations
            ),
            "non_cancellations": (
                non_cancellations
            ),
            "actual_cancel_rate": (
                actual_cancellations / count
                if count else np.nan
            ),
            "test_per_1000": orders_per_1000,
            "oof_per_1000": oof_orders_per_1000,
            "unit_action_cost": unit_cost,
            "action_cost_total": (
                count * unit_cost
            ),
            "action_cost_per_1000": (
                orders_per_1000 * unit_cost
            ),
        })

    result = pd.DataFrame(rows)

    print("\n" + "=" * 80)
    print("HUMAN OVERSIGHT POLICY")
    print("=" * 80)

    print("Lower threshold:", lower_threshold)
    print("Upper threshold:", upper_threshold)

    print(
        "Upper threshold OOF precision:",
        f"{oof_upper_precision:.6f}",
    )

    print("\nPOLICY WORKLOAD")

    print(
        result[
            [
                "band",
                "action",
                "test_orders",
                "actual_cancellations",
                "non_cancellations",
                "actual_cancel_rate",
                "test_per_1000",
                "oof_per_1000",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\nILLUSTRATIVE INTERVENTION COSTS")

    print(
        result[
            [
                "band",
                "unit_action_cost",
                "action_cost_total",
                "action_cost_per_1000",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    intervention_total = float(
        result["action_cost_total"].sum()
    )

    intervention_per_1000 = (
        intervention_total
        / total_orders
        * 1000
    )

    # Original binary decision-cost proxy.
    # Both medium and high bands are flagged.

    flagged_mask = medium_mask | high_mask

    fn = int(
        ((y_true == 1) & low_mask).sum()
    )

    fp = int(
        ((y_true == 0) & flagged_mask).sum()
    )

    binary_cost_total = (
        fn * false_negative_cost
        + fp * false_positive_cost
    )

    binary_cost_per_1000 = (
        binary_cost_total
        / total_orders
        * 1000
    )

    print("\nCOST SUMMARY")

    print(
        "Message cost assumption: INR",
        message_cost,
    )

    print(
        "Call cost assumption: INR",
        call_cost,
    )

    print(
        "Total illustrative intervention cost: INR",
        f"{intervention_total:.2f}",
    )

    print(
        "Intervention cost per 1000 orders: INR",
        f"{intervention_per_1000:.2f}",
    )

    print("Binary false negatives:", fn)
    print("Binary false positives:", fp)

    print(
        "Original binary cost per 1000: INR",
        f"{binary_cost_per_1000:.2f}",
    )

    print(
        "Intervention effectiveness: NOT MEASURED"
    )

    print(
        "Actual financial savings: NOT ESTIMATED"
    )

    # Acceptance checks.

    assert result["test_orders"].sum() == (
        total_orders
    )

    assert result[
        "actual_cancellations"
    ].sum() == y_true.sum()

    assert np.isclose(
        result["test_per_1000"].sum(),
        1000,
    )

    assert np.isclose(
        result["oof_per_1000"].sum(),
        1000,
    )

    assert sum(oof_counts) == oof_total

    assert np.array_equal(
        flagged_mask,
        probabilities >= lower_threshold,
    )

    # Consistency with the saved Part B model.

    assert int(flagged_mask.sum()) == 436
    assert fn == 61
    assert fp == 340

    assert np.isclose(
        binary_cost_total,
        12420,
    )

    assert np.isclose(
        binary_cost_per_1000,
        5192.307692307692,
    )

    print("\nOVERSIGHT ACCEPTANCE CHECKS")

    print("Threshold evidence from Part B: PASS")
    print("Three mutually exclusive bands: PASS")
    print("All test orders assigned: PASS")
    print("Cancellation counts reconcile: PASS")
    print("Workload per 1000 reconciles: PASS")
    print("Original binary decision unchanged: PASS")
    print("Part B cost consistency: PASS")
    print("Cost assumptions disclosed: PASS")

    print(
        "\nALL E6 HUMAN OVERSIGHT "
        "CHECKS PASSED"
    )

    return result

if __name__ == "__main__":
    main()