
"""Independently verify the saved ETA model and design matrix."""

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
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Lasso
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)


MODEL_PATH = (
    PROJECT_ROOT / "models" / "eta_pipeline.joblib"
)

TRAIN_PATH = PROJECT_ROOT / "data" / "train.csv"
TEST_PATH = PROJECT_ROOT / "data" / "test.csv"

METRICS_PATH = (
    PROJECT_ROOT / "reports"
    / "partB_eta_final_metrics.json"
)


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def main():

    print("=" * 65)
    print("INDEPENDENT ETA MODEL VERIFICATION")
    print("=" * 65)

    # 1. Load saved artifacts

    pipeline = joblib.load(MODEL_PATH)

    metrics = json.loads(
        METRICS_PATH.read_text(encoding="utf-8")
    )

    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)

    X_train = train.drop(
        columns=["delivery_time_min"]
    )

    X_test = test.drop(
        columns=["delivery_time_min"]
    )

    y_test = test["delivery_time_min"]

    # 2. Verify pipeline architecture

    assert isinstance(pipeline, Pipeline)

    assert list(pipeline.named_steps) == [
        "features",
        "preprocessor",
        "model"
    ]

    features = pipeline.named_steps["features"]
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]

    assert isinstance(features, FunctionTransformer)
    assert isinstance(preprocessor, ColumnTransformer)
    assert isinstance(model, Lasso)

    print("\n--- PIPELINE ARCHITECTURE ---")

    for name, step in pipeline.steps:
        print(name, ":", type(step).__name__)

    print("Architecture: PASSED")

    # 3. Verify dataset and model fingerprints

    assert sha256(TRAIN_PATH) == metrics["train_sha256"]
    assert sha256(TEST_PATH) == metrics["test_sha256"]
    assert sha256(MODEL_PATH) == metrics["model_sha256"]

    print("\n--- SHA256 VERIFICATION ---")

    print("Training dataset: PASSED")
    print("Test dataset: PASSED")
    print("Saved model: PASSED")
    print("Model SHA256:", sha256(MODEL_PATH))

    # 4. Verify training-only frequency dictionary

    saved_counts = features.kw_args["freq_counts"]

    expected_counts = (
        train["restaurant_id"]
        .value_counts()
        .to_dict()
    )

    assert saved_counts == expected_counts
    assert sum(saved_counts.values()) == len(train)

    print("\n--- RESTAURANT FREQUENCY ---")

    print("Restaurants:", len(saved_counts))
    print("Frequency total:", sum(saved_counts.values()))
    print("Training-only dictionary: PASSED")

    # 5. Transform using the actual saved pipeline

    encoded = pipeline[:-1].transform(X_train)

    if hasattr(encoded, "toarray"):
        encoded = encoded.toarray()

    matrix = np.column_stack([
        np.ones(len(encoded)),
        encoded
    ])

    rank = int(np.linalg.matrix_rank(matrix))

    expected_rank = matrix.shape[1]

    assert rank == expected_rank
    assert rank == metrics["design_matrix_rank"]

    print("\n--- ACTUAL SAVED DESIGN MATRIX ---")

    print("Training rows:", matrix.shape[0])
    print("Encoded features:", encoded.shape[1])
    print("Columns including intercept:", expected_rank)
    print("Matrix rank:", rank)
    print("Rank deficiency:", expected_rank - rank)
    print("Full rank: PASSED")

    # 6. Verify excluded features

    names = preprocessor.get_feature_names_out()

    excluded = [
        "order_id",
        "customer_id",
        "restaurant_id",
        "order_ts",
        "delivery_time_min",
        "cancelled",
        "refund_issued",
        "is_value_outlier",
        "is_rain"
    ]

    for column in excluded:

        assert not any(
            name.split("__", 1)[-1] == column
            or name.split("__", 1)[-1].startswith(
                column + "_"
            )
            for name in names
        )

    print("\nLeakage and redundant feature exclusion: PASSED")

    # 7. Verify final Lasso configuration

    assert np.isclose(
        model.alpha,
        metrics["alpha"]
    )

    assert len(model.coef_) == len(names)

    zero_count = int(
        np.sum(np.abs(model.coef_) <= 1e-8)
    )

    assert zero_count == metrics["zero_coefficients"]

    print("\n--- LASSO CONFIGURATION ---")

    print("Alpha:", model.alpha)
    print("Total coefficients:", len(model.coef_))
    print("Zero coefficients:", zero_count)
    print("Non-zero coefficients:",
          len(model.coef_) - zero_count)

    # 8. Independently reproduce test metrics

    predictions = pipeline.predict(X_test)

    assert np.isfinite(predictions).all()

    actual_metrics = {
        "rmse": float(np.sqrt(
            mean_squared_error(y_test, predictions)
        )),
        "mae": float(
            mean_absolute_error(y_test, predictions)
        ),
        "r2": float(
            r2_score(y_test, predictions)
        )
    }

    print("\n--- INDEPENDENT TEST METRICS ---")

    for name, value in actual_metrics.items():

        np.testing.assert_allclose(
            value,
            metrics["test"][name],
            rtol=1e-10,
            atol=1e-10
        )

        print(name.upper(), round(value, 6))

    print("Test metric reproduction: PASSED")

    # 9. Verify sample predictions

    expected_predictions = [
        row["predicted"]
        for row in metrics["sample_predictions"]
    ]

    np.testing.assert_allclose(
        predictions[:5],
        expected_predictions,
        rtol=1e-10,
        atol=1e-10
    )

    print("Five sample predictions: PASSED")

    # 10. Verify model artifact size

    size = MODEL_PATH.stat().st_size

    assert size < 25_000_000

    print("\nModel size (bytes):", size)
    print("Model size requirement: PASSED")

    print("\nModel retrained: NO")
    print("Model overwritten: NO")
    print("Experiment log overwritten: NO")

    print("\nALL ETA MODEL VERIFICATION CHECKS PASSED")


if __name__ == "__main__":
    main()
