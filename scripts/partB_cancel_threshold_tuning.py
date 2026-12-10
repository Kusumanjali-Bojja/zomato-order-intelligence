
from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
)


# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = ROOT / "data" / "train_imputed.csv"
TEST_PATH = ROOT / "data" / "test_imputed.csv"

REPORT_PATH = ROOT / "reports" / "partB_cancel_threshold_tuning.md"
THRESHOLD_PATH = ROOT / "models" / "cancel_threshold.json"


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

TARGET = "cancelled"

numeric_features = [
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
]

categorical_features = [
    "city",
    "items",
    "weather",
    "payment_mode",
]

FEATURES = numeric_features + categorical_features

X_train = train_df[FEATURES].copy()
y_train = train_df[TARGET].copy()

X_test = test_df[FEATURES].copy()
y_test = test_df[TARGET].copy()

print("=" * 65)
print("CANCELLATION RISK - BUSINESS COST THRESHOLD TUNING")
print("=" * 65)

print("Training rows:", len(X_train))
print("Test rows:", len(X_test))


# --------------------------------------------------
# 3. DEFINE DEFAULT LOGISTIC REGRESSION PIPELINE
# --------------------------------------------------

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            StandardScaler(),
            numeric_features,
        ),
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features,
        ),
    ]
)

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=2000)),
    ]
)


# --------------------------------------------------
# 4. GENERATE OUT-OF-FOLD TRAINING PROBABILITIES
# --------------------------------------------------

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)

oof_probabilities = cross_val_predict(
    model,
    X_train,
    y_train,
    cv=cv,
    method="predict_proba",
    n_jobs=1,
)[:, 1]

assert len(oof_probabilities) == len(y_train)

print("\nOOF probability generation completed.")
print("OOF probability count:", len(oof_probabilities))
print("Minimum probability:", round(oof_probabilities.min(), 6))
print("Maximum probability:", round(oof_probabilities.max(), 6))


# --------------------------------------------------
# 5. BUSINESS COST FUNCTION
# --------------------------------------------------

FN_COST = 120
FP_COST = 15

def calculate_cost(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    total_cost = FN_COST * fn + FP_COST * fp

    cost_per_1000 = (
        total_cost / len(y_true)
    ) * 1000

    return {
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "Total Cost INR": int(total_cost),
        "Cost INR per 1000 Orders": float(cost_per_1000),
    }


# --------------------------------------------------
# 6. SWEEP THRESHOLDS ON OOF TRAINING PROBABILITIES
# --------------------------------------------------

thresholds = np.round(
    np.arange(0.05, 0.951, 0.01),
    2,
)

threshold_results = []

for threshold in thresholds:

    oof_predictions = (
        oof_probabilities >= threshold
    ).astype(int)

    result = calculate_cost(
        y_train,
        oof_predictions,
    )

    result["Threshold"] = float(threshold)

    threshold_results.append(result)

threshold_df = pd.DataFrame(
    threshold_results
)

threshold_df = threshold_df[
    [
        "Threshold",
        "TN",
        "FP",
        "FN",
        "TP",
        "Total Cost INR",
        "Cost INR per 1000 Orders",
    ]
]

print("\nTHRESHOLD COST SWEEP")
print(threshold_df.to_string(index=False))


# --------------------------------------------------
# 7. SELECT LOWEST-COST THRESHOLD
# --------------------------------------------------

best_row = threshold_df.loc[
    threshold_df["Cost INR per 1000 Orders"].idxmin()
]

best_threshold = float(best_row["Threshold"])

best_oof_cost = float(
    best_row["Cost INR per 1000 Orders"]
)

print("\nBEST THRESHOLD")
print("Threshold:", best_threshold)
print("OOF cost per 1000 orders:", round(best_oof_cost, 2))


# --------------------------------------------------
# 8. FIT MODEL ON FULL TRAINING DATA
# --------------------------------------------------

model.fit(
    X_train,
    y_train,
)

test_probabilities = model.predict_proba(
    X_test
)[:, 1]

print("\nFinal model fitted on all training data.")
print("Test probabilities generated.")


# --------------------------------------------------
# 9. TEST EVALUATION AT SELECTED THRESHOLD
# --------------------------------------------------

test_predictions_best = (
    test_probabilities >= best_threshold
).astype(int)

best_test_cost = calculate_cost(
    y_test,
    test_predictions_best,
)

best_test_precision = precision_score(
    y_test,
    test_predictions_best,
    zero_division=0,
)

best_test_recall = recall_score(
    y_test,
    test_predictions_best,
    zero_division=0,
)

print("\nTEST RESULTS - SELECTED THRESHOLD")
print("Threshold:", best_threshold)
print("Confusion Matrix:")
print(
    confusion_matrix(
        y_test,
        test_predictions_best,
        labels=[0, 1],
    )
)
print("Precision:", round(best_test_precision, 4))
print("Recall:", round(best_test_recall, 4))
print(
    "Cost INR per 1000 orders:",
    round(best_test_cost["Cost INR per 1000 Orders"], 2),
)


# --------------------------------------------------
# 10. TEST EVALUATION AT DEFAULT 0.5 THRESHOLD
# --------------------------------------------------

default_threshold = 0.5

test_predictions_default = (
    test_probabilities >= default_threshold
).astype(int)

default_test_cost = calculate_cost(
    y_test,
    test_predictions_default,
)

default_test_precision = precision_score(
    y_test,
    test_predictions_default,
    zero_division=0,
)

default_test_recall = recall_score(
    y_test,
    test_predictions_default,
    zero_division=0,
)

print("\nTEST RESULTS - DEFAULT THRESHOLD 0.5")
print("Confusion Matrix:")
print(
    confusion_matrix(
        y_test,
        test_predictions_default,
        labels=[0, 1],
    )
)
print("Precision:", round(default_test_precision, 4))
print("Recall:", round(default_test_recall, 4))
print(
    "Cost INR per 1000 orders:",
    round(default_test_cost["Cost INR per 1000 Orders"], 2),
)


# --------------------------------------------------
# 11. SAVE SELECTED THRESHOLD
# --------------------------------------------------

THRESHOLD_PATH.parent.mkdir(
    parents=True,
    exist_ok=True,
)

threshold_config = {
    "model": "LogisticRegression",
    "selection_method": "5-fold out-of-fold business cost minimization",
    "threshold": best_threshold,
    "false_negative_cost_inr": FN_COST,
    "false_positive_cost_inr": FP_COST,
    "oof_cost_inr_per_1000_orders": best_oof_cost,
    "threshold_range": [0.05, 0.95],
    "threshold_step": 0.01,
    "cv_splits": 5,
    "cv_shuffle": True,
    "cv_random_state": 42,
}

THRESHOLD_PATH.write_text(
    json.dumps(
        threshold_config,
        indent=4,
    ),
    encoding="utf-8",
)

print("\nThreshold saved to:")
print(THRESHOLD_PATH)


# --------------------------------------------------
# 12. SAVE REPORT
# --------------------------------------------------

report = f"""
# Part B - Cancellation Risk Threshold Tuning by Business Cost

## Dataset

- Training rows: {len(X_train)}
- Test rows: {len(X_test)}
- Target: cancelled
- Model: Default Logistic Regression
- Training threshold selection: Out-of-fold probabilities
- CV: Stratified 5-fold
- Shuffle: True
- Random state: 42

## Business Cost Assumptions

- False Negative cost: INR {FN_COST}
- False Positive cost: INR {FP_COST}

Cost per 1000 orders:

Total cost = (120 x False Negatives + 15 x False Positives)
             / Number of orders x 1000

## Threshold Sweep

Thresholds from 0.05 to 0.95 in increments of 0.01.

{threshold_df.to_markdown(index=False, floatfmt=".2f")}

## Selected Threshold

- Selected threshold: {best_threshold:.2f}
- Selection method: Lowest OOF business cost
- OOF cost per 1000 orders: INR {best_oof_cost:.2f}

## Test Results at Selected Threshold

- Threshold: {best_threshold:.2f}
- Confusion matrix: [[{best_test_cost['TN']}, {best_test_cost['FP']}], [{best_test_cost['FN']}, {best_test_cost['TP']}]]
- Precision: {best_test_precision:.4f}
- Recall: {best_test_recall:.4f}
- Cost per 1000 orders: INR {best_test_cost['Cost INR per 1000 Orders']:.2f}

## Test Results at Default Threshold 0.50

- Threshold: 0.50
- Confusion matrix: [[{default_test_cost['TN']}, {default_test_cost['FP']}], [{default_test_cost['FN']}, {default_test_cost['TP']}]]
- Precision: {default_test_precision:.4f}
- Recall: {default_test_recall:.4f}
- Cost per 1000 orders: INR {default_test_cost['Cost INR per 1000 Orders']:.2f}

## Business Cost Comparison

- Selected threshold test cost: INR {best_test_cost['Cost INR per 1000 Orders']:.2f} per 1000 orders
- Default threshold test cost: INR {default_test_cost['Cost INR per 1000 Orders']:.2f} per 1000 orders
- Test cost difference: INR {default_test_cost['Cost INR per 1000 Orders'] - best_test_cost['Cost INR per 1000 Orders']:.2f} per 1000 orders

## Leakage Controls

- Threshold selected using out-of-fold training probabilities only.
- Test set was not used to select the threshold.
- Model fitted on the complete training set before test evaluation.
- Fixed selected threshold applied to test predictions.

## Saved Threshold

- File: `models/cancel_threshold.json`
"""

REPORT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True,
)

REPORT_PATH.write_text(
    report,
    encoding="utf-8",
)

print("\nReport saved to:")
print(REPORT_PATH)
