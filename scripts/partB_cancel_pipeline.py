"""Train and serialize the selected cancellation classifier."""

from pathlib import Path
import sys
import json
import hashlib
import tempfile

import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    average_precision_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features import build_features

from src.cancel_features import (
    TARGET,
    FEATURES,
    EXCLUDED_FEATURES,
)

from src.cancel_preprocessing import (
    make_cancel_preprocessor,
    make_cancel_pipeline,
)

TRAIN_PATH = ROOT / "data" / "train.csv"
TEST_PATH = ROOT / "data" / "test.csv"

MODEL_PATH = ROOT / "models" / "cancel_pipeline.joblib"
THRESHOLD_PATH = ROOT / "models" / "cancel_threshold.json"

CV_PATH = ROOT / "reports" / "partB_cancel_cv_metrics.json"

METRICS_PATH = (
    ROOT / "reports" / "partB_cancel_threshold_metrics.json"
)

REPORT_PATH = (
    ROOT / "reports" / "partB_cancel_pipeline_verification.md"
)


def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def main():

    print("=" * 65)
    print("FINAL CANCELLATION PIPELINE")
    print("=" * 65)

    cv_metrics = json.loads(
        CV_PATH.read_text(encoding="utf-8")
    )

    metrics = json.loads(
        METRICS_PATH.read_text(encoding="utf-8")
    )

    assert cv_metrics["selected_model"] == (
        "Logistic Regression - Default"
    )

    assert metrics["model"] == "LogisticRegression"

    assert sha256(TRAIN_PATH) == metrics["train_sha256"]
    assert sha256(TEST_PATH) == metrics["test_sha256"]

    print("Dataset hash verification: PASSED")

    threshold = float(metrics["threshold"])

    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)

    X_train = train.drop(columns=[TARGET])
    y_train = train[TARGET].astype(int)

    X_test = test.drop(columns=[TARGET])
    y_test = test[TARGET].astype(int)

    assert len(train) == 9568
    assert len(test) == 2392

    assert set(train["order_id"]).isdisjoint(
        test["order_id"]
    )

    freq_counts = (
        train["restaurant_id"]
        .value_counts()
        .to_dict()
    )

    assert sum(freq_counts.values()) == len(train)

    print("Training rows:", len(train))
    print("Test rows:", len(test))
    print("Selected classifier: LogisticRegression")
    print("Selected threshold:", threshold)
    print("Restaurant frequency entries:", len(freq_counts))

    # Reference pipeline from corrected CV experiment.
    reference = make_cancel_pipeline(
        LogisticRegression(max_iter=2000),
        linear=True,
    )

    reference.fit(X_train, y_train)

    reference_probabilities = reference.predict_proba(
        X_test
    )[:, 1]

    # Final pipeline follows the shared feature contract.
    pipeline = Pipeline([
        (
            "build_features",
            FunctionTransformer(
                build_features,
                kw_args={
                    "freq_counts": freq_counts,
                },
                validate=False,
            ),
        ),
        (
            "preprocessor",
            make_cancel_preprocessor(linear=True),
        ),
        (
            "model",
            LogisticRegression(max_iter=2000),
        ),
    ])

    pipeline.fit(X_train, y_train)

    probabilities = pipeline.predict_proba(
        X_test
    )[:, 1]

    np.testing.assert_allclose(
        probabilities,
        reference_probabilities,
        rtol=1e-10,
        atol=1e-12,
    )

    print("Reference prediction equivalence: PASSED")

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

    pr_auc = float(average_precision_score(
        y_test, probabilities
    ))

    roc_auc = float(roc_auc_score(
        y_test, probabilities
    ))

    fn_cost = metrics["false_negative_cost_inr"]
    fp_cost = metrics["false_positive_cost_inr"]

    cost = (
        fn_cost * fn + fp_cost * fp
    ) / len(test) * 1000

    expected = metrics["selected_test"]

    assert [tn, fp, fn, tp] == [
        expected["TN"],
        expected["FP"],
        expected["FN"],
        expected["TP"],
    ]

    assert np.isclose(
        pr_auc, metrics["test_pr_auc"]
    )

    assert np.isclose(
        roc_auc, metrics["test_roc_auc"]
    )

    assert np.isclose(
        cost, expected["Cost per 1000"]
    )

    print("Threshold experiment equivalence: PASSED")

    engineered = pipeline.named_steps[
        "build_features"
    ].transform(X_train)

    preprocessor = pipeline.named_steps[
        "preprocessor"
    ]

    encoded = preprocessor.transform(engineered)

    selected_features = []

    for name, transformer, columns in (
        preprocessor.transformers_
    ):
        if name != "remainder":
            selected_features.extend(columns)

    assert set(selected_features) == set(FEATURES)

    assert not set(selected_features).intersection(
        EXCLUDED_FEATURES
    )

    design = np.column_stack([
        np.ones(len(encoded)),
        encoded,
    ])

    rank = np.linalg.matrix_rank(design)

    assert rank == design.shape[1]

    print("Approved feature verification: PASSED")
    print("Encoded training shape:", encoded.shape)
    print("Design matrix rank:", rank, "/", design.shape[1])

    # Verify candidate artifacts before replacing originals.
    with tempfile.TemporaryDirectory(
        dir=MODEL_PATH.parent
    ) as temp_dir:

        candidate_model = (
            Path(temp_dir) / MODEL_PATH.name
        )

        candidate_threshold = (
            Path(temp_dir) / THRESHOLD_PATH.name
        )

        joblib.dump(
            pipeline,
            candidate_model,
            compress=3,
        )

        size_bytes = candidate_model.stat().st_size

        assert size_bytes < 25_000_000

        model_hash = sha256(candidate_model)

        loaded = joblib.load(candidate_model)

        assert type(
            loaded.named_steps["model"]
        ).__name__ == metrics["model"]

        np.testing.assert_allclose(
            loaded.predict_proba(X_test)[:, 1],
            probabilities,
            rtol=0,
            atol=0,
        )

        print("Candidate serialization check: PASSED")

        threshold_data = {
            key: metrics[key]
            for key in [
                "model",
                "model_parameters",
                "selection_method",
                "threshold",
                "false_negative_cost_inr",
                "false_positive_cost_inr",
                "oof_cost_inr_per_1000_orders",
                "threshold_range",
                "threshold_step",
                "cv_splits",
                "cv_shuffle",
                "cv_random_state",
                "train_sha256",
                "test_sha256",
            ]
        }

        threshold_data.update({
            "model_file": MODEL_PATH.name,
            "model_sha256": model_hash,
            "feature_function": "src.features.build_features",
            "approved_features": FEATURES,
            "encoded_feature_count": int(encoded.shape[1]),
            "decision_rule": "probability >= threshold",
        })

        candidate_threshold.write_text(
            json.dumps(threshold_data, indent=2),
            encoding="utf-8",
        )

        candidate_model.replace(MODEL_PATH)
        candidate_threshold.replace(THRESHOLD_PATH)

    assert sha256(MODEL_PATH) == model_hash

    print("\nFINAL TEST METRICS")
    print("TN:", tn, "FP:", fp)
    print("FN:", fn, "TP:", tp)
    print("PR-AUC:", round(pr_auc, 6))
    print("ROC-AUC:", round(roc_auc, 6))
    print("Cost per 1000:", round(cost, 2))

    examples = pd.DataFrame({
        "order_id": test["order_id"].head(5).values,
        "actual": y_test.head(5).values,
        "probability": probabilities[:5],
        "flagged": predictions[:5],
    })

    print("\nFIVE SAVED PIPELINE PREDICTIONS")
    print(examples.to_string(index=False))

    report = [
        "# Final Cancellation Pipeline Verification",
        "",
        "## Model and preprocessing",
        "",
        "- Selected classifier: Default Logistic Regression.",
        "- Selection criterion: training CV average precision.",
        f"- Mean CV PR-AUC: {cv_metrics['selected_mean_pr_auc']:.6f}",
        "- First step: FunctionTransformer(src.features.build_features).",
        "- Restaurant frequency counts stored in kw_args.",
        "- Counts use training data only and no target values.",
        "- Nine approved inputs retained by ColumnTransformer.",
        "- Additional engineered features are not used by this classifier.",
        "- Median/mode imputation and scaling fitted on training only.",
        "- Drop-first one-hot encoding.",
        f"- Encoded features: {encoded.shape[1]}",
        f"- Design matrix rank: {rank}/{design.shape[1]}",
        "- Reference pipeline prediction equivalence: PASSED.",
        "",
        "## Test results",
        "",
        f"- Threshold: {threshold:.2f}",
        f"- TN: {tn}, FP: {fp}, FN: {fn}, TP: {tp}",
        f"- PR-AUC: {pr_auc:.6f}",
        f"- ROC-AUC: {roc_auc:.6f}",
        f"- Cost per 1000 orders: INR {cost:.2f}",
        "- Results are audit re-evaluations.",
        "",
        "## Five example predictions",
        "",
        examples.to_markdown(index=False, floatfmt=".6f"),
        "",
        "## Saved artifacts",
        "",
        "- models/cancel_pipeline.joblib",
        "- models/cancel_threshold.json",
        f"- Model size: {size_bytes} bytes",
        f"- Model SHA-256: {model_hash}",
        f"- Training SHA-256: {sha256(TRAIN_PATH)}",
        f"- Test SHA-256: {sha256(TEST_PATH)}",
        "- Threshold metadata contains the matching model hash.",
        "- Serialization and prediction equality checks: PASSED.",
        "- Never load a joblib artifact from an untrusted source.",
        "- Independent fresh-process loading verification follows.",
        "",
    ]

    REPORT_PATH.write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    print("\nModel saved:", MODEL_PATH)
    print("Threshold saved:", THRESHOLD_PATH)
    print("Model size bytes:", size_bytes)
    print("Model SHA-256:", model_hash)
    print("Model-threshold consistency: PASSED")
    print("Report saved:", REPORT_PATH)
    print("ALL FINAL PIPELINE CHECKS: PASSED")


if __name__ == "__main__":
    main()
