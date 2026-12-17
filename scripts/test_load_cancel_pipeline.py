"""Independent read-only verification of the cancellation artifacts."""

from pathlib import Path
import sys
import json
import hashlib
import contextlib
import io

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    confusion_matrix,
    average_precision_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODEL_PATH = ROOT / "models" / "cancel_pipeline.joblib"
THRESHOLD_PATH = ROOT / "models" / "cancel_threshold.json"

TRAIN_PATH = ROOT / "data" / "train.csv"
TEST_PATH = ROOT / "data" / "test.csv"

METRICS_PATH = (
    ROOT / "reports" / "partB_cancel_threshold_metrics.json"
)


def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def snapshot(path):
    return {
        "sha256": sha256(path),
        "size": path.stat().st_size,
        "modified_ns": path.stat().st_mtime_ns,
    }


def main():

    print("=" * 65)
    print("INDEPENDENT CANCELLATION ARTIFACT VERIFICATION")
    print("=" * 65)

    tracked_paths = [
        MODEL_PATH,
        THRESHOLD_PATH,
        TRAIN_PATH,
        TEST_PATH,
        METRICS_PATH,
    ]

    before = {
        path: snapshot(path)
        for path in tracked_paths
    }

    metadata = json.loads(
        THRESHOLD_PATH.read_text(encoding="utf-8")
    )

    metrics = json.loads(
        METRICS_PATH.read_text(encoding="utf-8")
    )

    assert sha256(MODEL_PATH) == metadata["model_sha256"]
    assert sha256(TRAIN_PATH) == metadata["train_sha256"]
    assert sha256(TEST_PATH) == metadata["test_sha256"]

    assert MODEL_PATH.stat().st_size < 25_000_000

    print("Artifact and dataset hashes: PASSED")

    # Load only our locally created, trusted artifact.
    # Capture unexpected output during deserialization.
    stdout = io.StringIO()
    stderr = io.StringIO()

    with contextlib.redirect_stdout(stdout):
        with contextlib.redirect_stderr(stderr):
            pipeline = joblib.load(MODEL_PATH)

    assert not stdout.getvalue().strip(), (
        stdout.getvalue()
    )

    assert not stderr.getvalue().strip(), (
        stderr.getvalue()
    )

    print("Silent model loading: PASSED")

    assert "scripts.partB_cancel_pipeline" not in sys.modules

    print("Training script not imported: PASSED")

    assert list(pipeline.named_steps) == [
        "build_features",
        "preprocessor",
        "model",
    ]

    model = pipeline.named_steps["model"]

    assert type(model).__name__ == metadata["model"]
    assert type(model).__name__ == "LogisticRegression"

    print("Classifier identity: PASSED")

    feature_step = pipeline.named_steps[
        "build_features"
    ]

    assert feature_step.func.__module__ == "src.features"
    assert feature_step.func.__name__ == "build_features"

    print("Shared feature function: PASSED")

    train = pd.read_csv(TRAIN_PATH)

    expected_counts = (
        train["restaurant_id"]
        .value_counts()
        .to_dict()
    )

    stored_counts = feature_step.kw_args[
        "freq_counts"
    ]

    assert stored_counts == expected_counts
    assert sum(stored_counts.values()) == 9568

    print("Stored restaurant frequencies: PASSED")

    preprocessor = pipeline.named_steps[
        "preprocessor"
    ]

    selected_columns = []

    for name, transformer, columns in (
        preprocessor.transformers_
    ):
        if name != "remainder":
            selected_columns.extend(columns)

    assert set(selected_columns) == set(
        metadata["approved_features"]
    )

    assert not set(selected_columns).intersection({
        "cancelled",
        "refund_issued",
        "delivery_time_min",
        "order_id",
        "customer_id",
        "restaurant_id",
        "order_ts",
        "is_value_outlier",
    })

    print("Leak-free classifier inputs: PASSED")

    assert model.n_features_in_ == 34

    assert np.array_equal(
        model.classes_,
        np.array([0, 1]),
    )

    threshold = float(metadata["threshold"])

    assert 0 <= threshold <= 1
    assert threshold == metrics["threshold"]

    print("Model-threshold consistency: PASSED")

    test = pd.read_csv(TEST_PATH)

    X_test = test.drop(columns=["cancelled"])
    y_test = test["cancelled"].astype(int)

    probabilities = pipeline.predict_proba(
        X_test
    )[:, 1]

    assert len(probabilities) == 2392
    assert np.isfinite(probabilities).all()

    assert (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all()

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1],
    ).ravel()

    expected = metrics["selected_test"]

    assert [tn, fp, fn, tp] == [
        expected["TN"],
        expected["FP"],
        expected["FN"],
        expected["TP"],
    ]

    pr_auc = average_precision_score(
        y_test, probabilities
    )

    roc_auc = roc_auc_score(
        y_test, probabilities
    )

    cost = (
        metadata["false_negative_cost_inr"] * fn
        + metadata["false_positive_cost_inr"] * fp
    ) / len(test) * 1000

    assert np.isclose(
        pr_auc, metrics["test_pr_auc"]
    )

    assert np.isclose(
        roc_auc, metrics["test_roc_auc"]
    )

    assert np.isclose(
        cost, expected["Cost per 1000"]
    )

    print("Saved model test metrics: PASSED")

    print("\nClassifier:", type(model).__name__)
    print("Threshold:", threshold)
    print("TN:", tn, "FP:", fp)
    print("FN:", fn, "TP:", tp)
    print("PR-AUC:", round(pr_auc, 6))
    print("ROC-AUC:", round(roc_auc, 6))
    print("Cost per 1000:", round(cost, 2))

    # Independent five-row prediction.
    sample = X_test.head(5)

    sample_probabilities = pipeline.predict_proba(
        sample
    )[:, 1]

    np.testing.assert_allclose(
        sample_probabilities,
        probabilities[:5],
        rtol=1e-10,
        atol=1e-12,
    )

    examples = pd.DataFrame({
        "order_id": test["order_id"].head(5).values,
        "actual": y_test.head(5).values,
        "probability": sample_probabilities,
        "flagged": (
            sample_probabilities >= threshold
        ).astype(int),
    })

    print("\nFIVE INDEPENDENT PREDICTIONS")
    print(examples.to_string(index=False))

    after = {
        path: snapshot(path)
        for path in tracked_paths
    }

    assert before == after

    print("\nArtifact hashes unchanged: PASSED")
    print("Artifact modification times unchanged: PASSED")
    print("Dataset files unchanged: PASSED")
    print("Training script imported: NO")
    print("Classifier fitted by verification script: NO")
    print("Model overwritten: NO")
    print("Threshold overwritten: NO")

    print("\nModel size:", MODEL_PATH.stat().st_size)
    print("Model SHA-256:", sha256(MODEL_PATH))

    print("\nALL INDEPENDENT VERIFICATION CHECKS: PASSED")


if __name__ == "__main__":
    main()
