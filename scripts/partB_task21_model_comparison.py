
from pathlib import Path
import json
import copy
import __main__

import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn

from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    confusion_matrix,
)


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = ROOT / "data" / "train_imputed.csv"
TEST_PATH = ROOT / "data" / "test_imputed.csv"

XGB_PATH = ROOT / "models" / "cancel_pipeline.joblib"
MLP_PATH = ROOT / "models" / "cancel_mlp.pt"
LOGISTIC_THRESHOLD_PATH = ROOT / "models" / "cancel_threshold.json"

REPORT_PATH = ROOT / "reports" / "partB_cancel_model_comparison.md"

FN_COST = 120
FP_COST = 15

VALIDATION_SIZE = 0.20
RANDOM_STATE = 42


# ============================================================
# 2. LOAD DATA
# ============================================================

train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

y_train = train_df["cancelled"].astype(int)
y_test = test_df["cancelled"].astype(int)

X_train_raw = train_df.drop(columns=["cancelled"])
X_test_raw = test_df.drop(columns=["cancelled"])

assert len(X_test_raw) == 2392

train_indices, val_indices = train_test_split(
    np.arange(len(train_df)),
    test_size=VALIDATION_SIZE,
    random_state=RANDOM_STATE,
    stratify=y_train,
)

print("TRAIN ROWS:", len(train_df))
print("VALIDATION ROWS:", len(val_indices))
print("TEST ROWS:", len(test_df))


# ============================================================
# 3. BUSINESS METRICS
# ============================================================

def calculate_metrics(y_true, probabilities, threshold):

    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    precision = precision_score(
        y_true,
        predictions,
        zero_division=0,
    )

    recall = recall_score(
        y_true,
        predictions,
        zero_division=0,
    )

    pr_auc = average_precision_score(
        y_true,
        probabilities,
    )

    total_cost = FN_COST * fn + FP_COST * fp

    cost_per_1000 = (
        total_cost / len(y_true)
    ) * 1000

    return {
        "PR-AUC": float(pr_auc),
        "Precision": float(precision),
        "Recall": float(recall),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "Cost INR per 1000": float(cost_per_1000),
        "Threshold": float(threshold),
    }


def select_threshold(y_true, probabilities):

    best_threshold = 0.50
    best_cost = float("inf")

    for threshold in np.round(
        np.arange(0.01, 1.00, 0.01),
        2,
    ):

        predictions = (
            probabilities >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_true,
            predictions,
            labels=[0, 1],
        ).ravel()

        cost = FN_COST * fn + FP_COST * fp

        if cost < best_cost:
            best_cost = cost
            best_threshold = float(threshold)

    return best_threshold, best_cost / len(y_true) * 1000


# ============================================================
# 4. LOAD SAVED XGBOOST PIPELINE
# ============================================================

# Recreate the feature-builder name expected by the saved pipeline.
FEATURES = [
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "city",
    "items",
    "weather",
    "payment_mode",
    "promo_used",
]


def build_cancel_features(df):
    return df[FEATURES].copy()


__main__.build_cancel_features = build_cancel_features

xgb_pipeline = joblib.load(XGB_PATH)

print("\nSAVED XGBOOST MODEL:")
print(type(xgb_pipeline.named_steps["model"]).__name__)


# ============================================================
# 5. XGBOOST THRESHOLD SELECTION ON VALIDATION DATA
# ============================================================

# Clone the saved pipeline so validation rows are not used for fitting.
xgb_validation_model = clone(xgb_pipeline)

xgb_validation_model.fit(
    X_train_raw.iloc[train_indices],
    y_train.iloc[train_indices],
)

xgb_val_probabilities = xgb_validation_model.predict_proba(
    X_train_raw.iloc[val_indices]
)[:, 1]

xgb_threshold, xgb_validation_cost = select_threshold(
    y_train.iloc[val_indices],
    xgb_val_probabilities,
)

print("\nXGBOOST VALIDATION THRESHOLD:", xgb_threshold)
print("XGBOOST VALIDATION COST PER 1000:", round(
    xgb_validation_cost, 2
))

# Final saved XGBoost pipeline was fitted on all training rows.
xgb_test_probabilities = xgb_pipeline.predict_proba(
    X_test_raw
)[:, 1]

xgb_test_metrics = calculate_metrics(
    y_test,
    xgb_test_probabilities,
    xgb_threshold,
)


# ============================================================
# 6. LOGISTIC REGRESSION
# ============================================================

# Preserve the exact feature selection from the threshold-tuning script.
logistic_numeric_features = [
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
]

logistic_categorical_features = [
    "city",
    "items",
    "weather",
    "payment_mode",
]

logistic_features = (
    logistic_numeric_features
    + logistic_categorical_features
)

X_logistic_train = train_df[logistic_features].copy()
X_logistic_test = test_df[logistic_features].copy()

logistic_preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            StandardScaler(),
            logistic_numeric_features,
        ),
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            logistic_categorical_features,
        ),
    ]
)

logistic_model = Pipeline(
    steps=[
        ("preprocessor", logistic_preprocessor),
        ("classifier", LogisticRegression(max_iter=2000)),
    ]
)

logistic_model.fit(
    X_logistic_train,
    y_train,
)

logistic_test_probabilities = logistic_model.predict_proba(
    X_logistic_test
)[:, 1]

with open(LOGISTIC_THRESHOLD_PATH, "r", encoding="utf-8") as f:
    logistic_threshold_config = json.load(f)

logistic_threshold = float(
    logistic_threshold_config["threshold"]
)

logistic_test_metrics = calculate_metrics(
    y_test,
    logistic_test_probabilities,
    logistic_threshold,
)

print("\nLOGISTIC REGRESSION THRESHOLD:", logistic_threshold)


# ============================================================
# 7. LOAD NEURAL NETWORK ARCHITECTURE
# ============================================================

class CancelRiskMLP(nn.Module):

    def __init__(self, input_dim):

        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),

            nn.Linear(32, 1),
        )

        for layer in self.network:

            if isinstance(layer, nn.Linear):

                nn.init.kaiming_normal_(
                    layer.weight,
                    nonlinearity="relu",
                )

                nn.init.zeros_(layer.bias)

    def forward(self, x):
        return self.network(x)


# Use the saved XGBoost pipeline's preprocessing for NN features.
nn_features_train = xgb_pipeline.named_steps[
    "build_features"
].transform(X_train_raw)

nn_features_test = xgb_pipeline.named_steps[
    "build_features"
].transform(X_test_raw)

nn_X_train = xgb_pipeline.named_steps[
    "preprocessor"
].transform(nn_features_train)

nn_X_test = xgb_pipeline.named_steps[
    "preprocessor"
].transform(nn_features_test)

if hasattr(nn_X_train, "toarray"):
    nn_X_train = nn_X_train.toarray()

if hasattr(nn_X_test, "toarray"):
    nn_X_test = nn_X_test.toarray()

nn_X_train = torch.tensor(
    nn_X_train,
    dtype=torch.float32,
)

nn_X_test = torch.tensor(
    nn_X_test,
    dtype=torch.float32,
)

input_dim = nn_X_train.shape[1]

mlp_model = CancelRiskMLP(input_dim)

mlp_model.load_state_dict(
    torch.load(
        MLP_PATH,
        map_location="cpu",
        weights_only=True,
    )
)

mlp_model.eval()

# Validation probabilities from the exact Task 20 validation indices.
with torch.no_grad():

    nn_val_logits = mlp_model(
        nn_X_train[val_indices]
    ).cpu().numpy().ravel()

    nn_test_logits = mlp_model(
        nn_X_test
    ).cpu().numpy().ravel()

nn_val_probabilities = 1 / (
    1 + np.exp(-nn_val_logits)
)

nn_test_probabilities = 1 / (
    1 + np.exp(-nn_test_logits)
)

nn_threshold, nn_validation_cost = select_threshold(
    y_train.iloc[val_indices],
    nn_val_probabilities,
)

print("\nNEURAL NETWORK INPUT FEATURES:", input_dim)
print("NEURAL NETWORK VALIDATION THRESHOLD:", nn_threshold)
print("NEURAL NETWORK VALIDATION COST PER 1000:", round(
    nn_validation_cost, 2
))

nn_test_metrics = calculate_metrics(
    y_test,
    nn_test_probabilities,
    nn_threshold,
)


# ============================================================
# 8. COMPARISON TABLE
# ============================================================

results = {
    "Logistic Regression": logistic_test_metrics,
    "XGBoost": xgb_test_metrics,
    "Neural Network": nn_test_metrics,
}

comparison = pd.DataFrame(results).T

print("\n" + "=" * 75)
print("TASK 21 - FINAL TEST SET MODEL COMPARISON")
print("=" * 75)

print(comparison.round(4).to_string())


# ============================================================
# 9. SAVE REPORT
# ============================================================

report = f"""
# Part B - Task 21: Cancellation Model Comparison

## Dataset

- Training rows: {len(train_df)}
- Validation rows: {len(val_indices)}
- Test rows: {len(test_df)}
- Target: cancelled
- Test set: same 2,392 orders for all models

## Business Cost

- False Negative cost: INR {FN_COST}
- False Positive cost: INR {FP_COST}
- Cost per 1000 orders = (FN x 120 + FP x 15) / N x 1000

## Threshold Selection

| Model | Threshold | Selection Method |
|---|---:|---|
| Logistic Regression | {logistic_threshold:.2f} | Saved 5-fold OOF training cost-minimization threshold |
| XGBoost | {xgb_threshold:.2f} | Validation split cost minimization |
| Neural Network | {nn_threshold:.2f} | Task 20 validation split cost minimization |

Test data was not used to select thresholds.

## Test Results

{comparison.to_markdown(floatfmt=".4f")}

## Confusion Matrix Counts

| Model | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| Logistic Regression | {logistic_test_metrics['TN']} | {logistic_test_metrics['FP']} | {logistic_test_metrics['FN']} | {logistic_test_metrics['TP']} |
| XGBoost | {xgb_test_metrics['TN']} | {xgb_test_metrics['FP']} | {xgb_test_metrics['FN']} | {xgb_test_metrics['TP']} |
| Neural Network | {nn_test_metrics['TN']} | {nn_test_metrics['FP']} | {nn_test_metrics['FN']} | {nn_test_metrics['TP']} |

## Methodological Notes

- All models are evaluated on the same held-out test orders.
- PR-AUC is computed from predicted probabilities.
- Precision, recall, and business cost use each model's training-derived threshold.
- Logistic Regression uses the feature set and preprocessing from the threshold-tuning script.
- XGBoost uses the saved Task 16 pipeline.
- Neural Network uses the Task 20 saved checkpoint.
- XGBoost threshold selection uses a validation subset with a model fitted only on the remaining training subset.
- The neural checkpoint was selected using Task 20 validation PR-AUC; its threshold is selected on that same validation subset.
- Logistic Regression and XGBoost final models use all training rows. The neural checkpoint was trained on the Task 20 training subset.

## Recommendation

Choose the model with the best test business cost while considering PR-AUC, recall, precision, interpretability, and operating complexity.

Logistic Regression is easier to explain and maintain. XGBoost can capture nonlinear patterns but has greater model complexity. The neural network adds training and deployment complexity and should be preferred only if its measured results justify that added burden.

Final model selection should be based on the measured results above, not accuracy alone.
"""

REPORT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True,
)

REPORT_PATH.write_text(
    report,
    encoding="utf-8",
)

print("\nREPORT SAVED:")
print(REPORT_PATH)

print("\nTASK 21 MODEL COMPARISON COMPLETE")
