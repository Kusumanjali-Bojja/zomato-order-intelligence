
"""Final ETA model refitting and audit re-evaluation."""

import sys
import json
import hashlib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.linear_model import Lasso
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

from src.features import build_features
from src.eta_preprocessing import (
    make_eta_pipeline,
    make_eta_preprocessor
)


ALPHA = 0.021544346900318832

TRAIN_PATH = PROJECT_ROOT / "data" / "train.csv"
TEST_PATH = PROJECT_ROOT / "data" / "test.csv"

MODEL_PATH = (
    PROJECT_ROOT / "models" / "eta_pipeline.joblib"
)

RESULT_PATH = (
    PROJECT_ROOT / "reports" / "partB_eta_final_metrics.json"
)

LOG_PATH = (
    PROJECT_ROOT / "experiments" / "experiment_log.csv"
)

FINAL_LOG_PATH = (
    PROJECT_ROOT / "experiments" / "eta_final_corrected.csv"
)


def calculate_metrics(y_true, predictions):

    return {
        "rmse": float(np.sqrt(
            mean_squared_error(y_true, predictions)
        )),
        "mae": float(
            mean_absolute_error(y_true, predictions)
        ),
        "r2": float(
            r2_score(y_true, predictions)
        )
    }


def file_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def group_metrics(frame, group_column):

    rows = []

    for name, group in frame.groupby(
        group_column,
        observed=True,
        dropna=False
    ):

        metrics = calculate_metrics(
            group["actual"],
            group["predicted"]
        )

        rows.append({
            group_column: str(name),
            "rows": len(group),
            "rmse": metrics["rmse"],
            "mae": metrics["mae"]
        })

    return pd.DataFrame(rows)


def main():

    print("=" * 65)
    print("FINAL ETA MODEL - LASSO REGRESSION")
    print("=" * 65)

    # 1. Load training data

    train = pd.read_csv(TRAIN_PATH)

    train_hash = file_hash(TRAIN_PATH)
    test_hash = file_hash(TEST_PATH)
    original_log_hash = file_hash(LOG_PATH)

    X_train = train.drop(
        columns=["delivery_time_min"]
    )

    y_train = train["delivery_time_min"]

    print("Training rows:", len(train))
    print("Selected alpha:", ALPHA)
    print("Training SHA256:", train_hash)

    # 2. Reproduce selected validation performance

    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.2,
        random_state=42
    )

    validation_pipeline = make_eta_pipeline(
        Lasso(
            alpha=ALPHA,
            max_iter=10000
        ),
        linear_family=True
    )

    validation_pipeline.fit(X_fit, y_fit)

    validation_metrics = calculate_metrics(
        y_val,
        validation_pipeline.predict(X_val)
    )

    print("\n--- VALIDATION REPRODUCTION ---")

    for name, value in validation_metrics.items():
        print(name.upper(), round(value, 6))

    assert np.isclose(
        validation_metrics["rmse"],
        4.774776,
        atol=1e-6,
        rtol=0
    )

    print("Selected validation result: VERIFIED")

    # 3. Calculate full-training frequencies

    freq_counts = (
        X_train["restaurant_id"]
        .value_counts()
        .to_dict()
    )

    assert sum(freq_counts.values()) == len(train)

    print("\nRestaurant count:", len(freq_counts))
    print("Frequency total:", sum(freq_counts.values()))

    # 4. Construct final production pipeline

    feature_transformer = FunctionTransformer(
        build_features,
        kw_args={"freq_counts": freq_counts},
        validate=False
    )

    eta_pipeline = Pipeline([
        ("features", feature_transformer),
        (
            "preprocessor",
            make_eta_preprocessor(
                linear_family=True
            )
        ),
        (
            "model",
            Lasso(
                alpha=ALPHA,
                max_iter=10000
            )
        )
    ])

    print("\n--- FINAL MODEL REFITTING ---")

    eta_pipeline.fit(X_train, y_train)

    print("Full training fit: COMPLETED")

    # 5. Verify actual fitted design matrix

    encoded_train = eta_pipeline[:-1].transform(
        X_train
    )

    if hasattr(encoded_train, "toarray"):
        encoded_train = encoded_train.toarray()

    design_matrix = np.column_stack([
        np.ones(len(encoded_train)),
        encoded_train
    ])

    rank = int(
        np.linalg.matrix_rank(design_matrix)
    )

    expected_rank = design_matrix.shape[1]

    print("\n--- ACTUAL DESIGN MATRIX CHECK ---")

    print("Rows:", design_matrix.shape[0])
    print("Encoded features:", encoded_train.shape[1])
    print("Columns including intercept:", expected_rank)
    print("Matrix rank:", rank)

    assert rank == expected_rank

    feature_names = (
        eta_pipeline.named_steps["preprocessor"]
        .get_feature_names_out()
    )

    assert "numeric__is_rain" not in feature_names

    excluded = [
        "order_id",
        "customer_id",
        "restaurant_id",
        "order_ts",
        "delivery_time_min",
        "cancelled",
        "refund_issued",
        "is_value_outlier"
    ]

    for column in excluded:

        assert not any(
            name.split("__", 1)[-1] == column
            or name.split("__", 1)[-1].startswith(
                column + "_"
            )
            for name in feature_names
        )

    print("Full rank: PASSED")
    print("Leakage column exclusion: PASSED")

    # 6. Final coefficient analysis

    coefficients = (
        eta_pipeline.named_steps["model"].coef_
    )

    zero_count = int(
        np.sum(np.abs(coefficients) <= 1e-8)
    )

    nonzero_count = len(coefficients) - zero_count

    coefficient_table = pd.DataFrame({
        "feature": feature_names,
        "coefficient": coefficients
    })

    print("\n--- FINAL LASSO COEFFICIENTS ---")

    print("Total features:", len(coefficients))
    print("Zero coefficients:", zero_count)
    print("Non-zero coefficients:", nonzero_count)

    print(
        "Feature elimination (%):",
        round(
            100 * zero_count / len(coefficients),
            4
        )
    )

    print(
        coefficient_table.round(6)
        .to_string(index=False)
    )

    # 7. Evaluate previously used held-out test set
    # No further model selection using test results

    test = pd.read_csv(TEST_PATH)

    assert set(train["order_id"]).isdisjoint(
        test["order_id"]
    )

    X_test = test.drop(
        columns=["delivery_time_min"]
    )

    y_test = test["delivery_time_min"]

    predictions = eta_pipeline.predict(X_test)

    assert np.isfinite(predictions).all()

    test_metrics = calculate_metrics(
        y_test,
        predictions
    )

    baseline_predictions = np.full(
        len(y_test),
        y_train.mean()
    )

    baseline_metrics = calculate_metrics(
        y_test,
        baseline_predictions
    )

    improvement = 100 * (
        1 - test_metrics["rmse"]
        / baseline_metrics["rmse"]
    )

    print("\n--- FINAL TEST AUDIT RESULTS ---")

    print("Test rows:", len(test))

    for name, value in test_metrics.items():
        print("TEST", name.upper(), round(value, 6))

    print(
        "Baseline test RMSE:",
        round(baseline_metrics["rmse"], 6)
    )

    print(
        "Baseline improvement (%):",
        round(improvement, 4)
    )

    # 8. Residual analysis

    residuals = y_test.to_numpy() - predictions

    residual_summary = {
        "mean": float(np.mean(residuals)),
        "std": float(np.std(residuals)),
        "min": float(np.min(residuals)),
        "max": float(np.max(residuals))
    }

    print("\n--- RESIDUAL ANALYSIS ---")

    for name, value in residual_summary.items():
        print(name, round(value, 6))

    # 9. Group-level evaluation

    evaluation = pd.DataFrame({
        "city": test["city"],
        "distance_km": test["distance_km"],
        "actual": y_test,
        "predicted": predictions
    })

    city_summary = group_metrics(
        evaluation,
        "city"
    )

    evaluation["distance_band"] = pd.cut(
        evaluation["distance_km"],
        bins=[0, 3, 8, np.inf],
        labels=[
            "short (0-3 km)",
            "medium (3-8 km)",
            "long (>8 km)"
        ],
        include_lowest=True
    ).astype("object")

    evaluation.loc[
        evaluation["distance_km"].isna(),
        "distance_band"
    ] = "missing distance"

    distance_summary = group_metrics(
        evaluation,
        "distance_band"
    )

    assert city_summary["rows"].sum() == len(test)
    assert distance_summary["rows"].sum() == len(test)

    print("\n--- TEST PERFORMANCE BY CITY ---")

    print(
        city_summary.round(6)
        .to_string(index=False)
    )

    print("\n--- TEST PERFORMANCE BY DISTANCE ---")

    print(
        distance_summary.round(6)
        .to_string(index=False)
    )

    # 10. Sample predictions

    sample_predictions = pd.DataFrame({
        "actual": y_test.iloc[:5].to_numpy(),
        "predicted": predictions[:5],
        "absolute_error": np.abs(
            residuals[:5]
        )
    })

    print("\n--- FIVE SAMPLE PREDICTIONS ---")

    print(
        sample_predictions.round(6)
        .to_string(index=False)
    )

    # 11. Save candidate and verify reload

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    candidate_path = MODEL_PATH.with_name(
        "eta_pipeline_candidate.joblib"
    )

    joblib.dump(
        eta_pipeline,
        candidate_path
    )

    reloaded = joblib.load(candidate_path)

    np.testing.assert_allclose(
        reloaded.predict(X_test),
        predictions,
        rtol=1e-10,
        atol=1e-10
    )

    assert candidate_path.stat().st_size < 25_000_000

    print("\n--- MODEL SERIALIZATION CHECK ---")

    print("Reload prediction equivalence: PASSED")

    # Confirm data and historical log remain unchanged

    assert file_hash(TRAIN_PATH) == train_hash
    assert file_hash(TEST_PATH) == test_hash
    assert file_hash(LOG_PATH) == original_log_hash

    # Promote verified candidate to final model

    candidate_path.replace(MODEL_PATH)

    model_hash = file_hash(MODEL_PATH)

    print("Model:", MODEL_PATH.relative_to(PROJECT_ROOT))
    print("Model size (bytes):", MODEL_PATH.stat().st_size)
    print("Model SHA256:", model_hash)

    # 12. Save machine-readable evaluation results

    results = {
        "model": "Lasso",
        "alpha": ALPHA,
        "training_rows": len(train),
        "test_rows": len(test),
        "train_sha256": train_hash,
        "test_sha256": test_hash,
        "model_sha256": model_hash,
        "validation": validation_metrics,
        "test": test_metrics,
        "baseline_test": baseline_metrics,
        "baseline_improvement_pct": improvement,
        "design_matrix_rank": rank,
        "design_matrix_columns": expected_rank,
        "zero_coefficients": zero_count,
        "nonzero_coefficients": nonzero_count,
        "residuals": residual_summary,
        "city_metrics": city_summary.to_dict(
            orient="records"
        ),
        "distance_metrics": distance_summary.to_dict(
            orient="records"
        ),
        "sample_predictions": sample_predictions.to_dict(
            orient="records"
        ),
        "evaluation_note": (
            "Audit re-evaluation of previously used "
            "held-out test data. Model selected using "
            "validation RMSE before test evaluation."
        )
    }

    RESULT_PATH.write_text(
        json.dumps(
            results,
            indent=2,
            allow_nan=False
        ) + "\n",
        encoding="utf-8"
    )

    # 13. Save corrected final experiment separately

    final_record = {
        "run_id": "FINAL_ETA_V2",
        "model": "Lasso",
        "data_version": train_hash,
        "params_json": json.dumps({
            "alpha": ALPHA,
            "max_iter": 10000
        }),
        "cv_rmse_mean": np.nan,
        "cv_rmse_std": np.nan,
        "val_rmse": validation_metrics["rmse"],
        "test_rmse": test_metrics["rmse"],
        "test_mae": test_metrics["mae"],
        "test_r2": test_metrics["r2"],
        "notes": (
            "Corrected final model; selected on "
            "validation RMSE; test audit re-evaluation"
        )
    }

    final_log = pd.DataFrame([final_record])

    assert final_log.columns.tolist() == (
        pd.read_csv(LOG_PATH).columns.tolist()
    )

    final_log.to_csv(
        FINAL_LOG_PATH,
        index=False
    )

    print("\n--- FINAL OUTPUTS ---")

    print(RESULT_PATH.relative_to(PROJECT_ROOT))
    print(FINAL_LOG_PATH.relative_to(PROJECT_ROOT))

    print("Original experiment log unchanged: PASSED")
    print("Training and test files unchanged: PASSED")

    print("\nFINAL ETA EVALUATION COMPLETED")


if __name__ == "__main__":
    main()
