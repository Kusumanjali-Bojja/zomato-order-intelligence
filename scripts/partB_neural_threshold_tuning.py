
"""Task 21: select the neural threshold using validation data only."""

import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cancel_mlp import CancelRiskMLP
from scripts.partB_cancel_neural_network import (
    transform_features,
)

PIPELINE_PATH = ROOT / "models/cancel_pipeline.joblib"
CLASSICAL_THRESHOLD_PATH = ROOT / "models/cancel_threshold.json"
MODEL_PATH = ROOT / "models/cancel_mlp.pt"
METRICS_PATH = ROOT / "reports/partB_neural_metrics.json"
TRAIN_PATH = ROOT / "data/train.csv"

OUTPUT_PATH = ROOT / "reports/partB_neural_threshold_metrics.json"
SWEEP_PATH = ROOT / "reports/partB_neural_threshold_sweep.csv"

FN_COST = 120
FP_COST = 15


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def predict_probabilities(model, encoded):

    model.eval()

    X = torch.tensor(
        encoded,
        dtype=torch.float32,
    )

    batches = []

    with torch.no_grad():

        for batch in X.split(256):

            logits = model(batch)

            assert not logits.requires_grad

            probabilities = torch.sigmoid(logits)

            batches.append(
                probabilities.cpu().numpy().ravel()
            )

    probabilities = np.concatenate(batches)

    assert len(probabilities) == len(encoded)
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()

    return probabilities


def evaluate_threshold(y_true, probabilities, threshold):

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
        "threshold": float(threshold),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "precision": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "total_cost_inr": int(total_cost),
        "cost_per_1000": float(
            total_cost / len(y_true) * 1000
        ),
    }


def main():

    torch.set_num_threads(1)
    torch.manual_seed(42)

    print("=" * 65)
    print("NEURAL VALIDATION THRESHOLD OPTIMIZATION")
    print("=" * 65)

    protected_paths = [
        PIPELINE_PATH,
        CLASSICAL_THRESHOLD_PATH,
        MODEL_PATH,
        METRICS_PATH,
        TRAIN_PATH,
    ]

    before = {
        path: sha256(path)
        for path in protected_paths
    }

    metrics = json.loads(
        METRICS_PATH.read_text(encoding="utf-8")
    )

    classical_metadata = json.loads(
        CLASSICAL_THRESHOLD_PATH.read_text(
            encoding="utf-8"
        )
    )

    assert before[MODEL_PATH] == metrics["model_sha256"]

    assert (
        before[PIPELINE_PATH]
        == metrics["pipeline_sha256"]
        == classical_metadata["model_sha256"]
    )

    assert (
        before[TRAIN_PATH]
        == metrics["train_sha256"]
        == classical_metadata["train_sha256"]
    )

    assert classical_metadata["false_negative_cost_inr"] == FN_COST
    assert classical_metadata["false_positive_cost_inr"] == FP_COST

    pipeline = joblib.load(PIPELINE_PATH)

    train = pd.read_csv(TRAIN_PATH)

    X = train.drop(columns=["cancelled"])
    y = train["cancelled"].astype(int).to_numpy()

    fit_idx, val_idx = train_test_split(
        np.arange(len(y)),
        test_size=0.20,
        random_state=metrics["seed"],
        stratify=y,
    )

    assert len(fit_idx) == metrics["training_rows"]
    assert len(val_idx) == metrics["validation_rows"]

    assert not set(fit_idx).intersection(val_idx)

    X_val = transform_features(
        pipeline,
        X.iloc[val_idx],
    )

    y_val = y[val_idx]

    input_dim = X_val.shape[1]

    assert input_dim == metrics["input_dim"]

    model = CancelRiskMLP(input_dim)

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location="cpu",
            weights_only=True,
        ),
        strict=True,
    )

    probabilities = predict_probabilities(
        model,
        X_val,
    )

    val_pr_auc = average_precision_score(
        y_val,
        probabilities,
    )

    assert abs(
        val_pr_auc - metrics["best_val_pr_auc"]
    ) <= 1e-10

    print("\nVALIDATION DATA")
    print("Rows:", len(y_val))
    print("Positive cases:", int(y_val.sum()))
    print("Negative cases:", int(len(y_val) - y_val.sum()))
    print("Validation PR-AUC:", val_pr_auc)

    print("\nPROBABILITY DISTRIBUTION")

    for q in [0, 0.25, 0.50, 0.75, 0.90, 1]:

        print(
            f"Quantile {q:.2f}: "
            f"{np.quantile(probabilities, q):.6f}"
        )

    # Sweep exactly 91 candidate thresholds.

    thresholds = [
        i / 100
        for i in range(5, 96)
    ]

    assert len(thresholds) == 91

    results = [
        evaluate_threshold(
            y_val,
            probabilities,
            threshold,
        )
        for threshold in thresholds
    ]

    # Minimize cost; choose lower threshold on ties.

    best = min(
        results,
        key=lambda row: (
            row["total_cost_inr"],
            row["threshold"],
        ),
    )

    default = evaluate_threshold(
        y_val,
        probabilities,
        0.50,
    )

    dummy = evaluate_threshold(
        y_val,
        np.zeros(len(y_val)),
        0.50,
    )

    assert best["total_cost_inr"] <= default["total_cost_inr"]

    for row in results:

        assert (
            row["tn"] + row["fp"]
            + row["fn"] + row["tp"]
            == len(y_val)
        )

        assert row["total_cost_inr"] == (
            FN_COST * row["fn"]
            + FP_COST * row["fp"]
        )

    print("\nTHRESHOLD SWEEP")
    print("Candidates evaluated:", len(results))

    top = pd.DataFrame(results).sort_values(
        ["total_cost_inr", "threshold"]
    ).head(10)

    print("\nTOP 10 LOWEST-COST THRESHOLDS")

    print(
        top.to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )

    print("\nDEFAULT THRESHOLD RESULTS")

    for key, value in default.items():
        print(f"{key}: {value}")

    print("\nSELECTED THRESHOLD RESULTS")

    for key, value in best.items():
        print(f"{key}: {value}")

    savings_percent = (
        100
        * (
            default["total_cost_inr"]
            - best["total_cost_inr"]
        )
        / default["total_cost_inr"]
        if default["total_cost_inr"] > 0
        else 0.0
    )

    print(
        "\nSavings versus default threshold:",
        f"{savings_percent:.2f}%",
    )

    print(
        "Dummy validation cost per 1000:",
        dummy["cost_per_1000"],
    )

    after = {
        path: sha256(path)
        for path in protected_paths
    }

    assert before == after

    payload = {
        "model": "CancelRiskMLP",
        "selection_method": (
            "Validation business-cost minimization"
        ),
        "threshold": best["threshold"],
        "threshold_range": [0.05, 0.95],
        "threshold_step": 0.01,
        "candidate_count": len(results),
        "false_negative_cost_inr": FN_COST,
        "false_positive_cost_inr": FP_COST,
        "tie_break": "lower threshold",
        "decision_rule": "probability >= threshold",
        "seed": metrics["seed"],
        "validation_rows": len(y_val),
        "validation_pr_auc": float(val_pr_auc),
        "selected_validation": best,
        "default_validation": default,
        "dummy_validation": dummy,
        "savings_percent": savings_percent,
        "model_sha256": before[MODEL_PATH],
        "pipeline_sha256": before[PIPELINE_PATH],
        "train_sha256": before[TRAIN_PATH],
        "test_accessed": False,
        "limitation": (
            "The same validation subset was used for "
            "early stopping and threshold selection. "
            "Fitted Stage 2 preprocessing also includes "
            "these validation rows."
        ),
    }

    OUTPUT_PATH.write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )

    pd.DataFrame(results).to_csv(
        SWEEP_PATH,
        index=False,
    )

    print("\nFINAL VERIFICATION")
    print("Selected threshold:", best["threshold"])
    print("Threshold candidates:", len(results))
    print("Minimum-cost selection: PASSED")
    print("Protected artifact hashes unchanged: PASSED")
    print("Model retrained: NO")
    print("Test dataset accessed: NO")
    print("Production threshold modified: NO")

    print("\nSaved:", OUTPUT_PATH)
    print("Saved:", SWEEP_PATH)

    print("\nNEURAL THRESHOLD OPTIMIZATION COMPLETE")


if __name__ == "__main__":
    main()
