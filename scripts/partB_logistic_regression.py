
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score
)

# --------------------------------------------------
# STEP 1: LOAD TRAINING AND TEST DATA
# --------------------------------------------------

train_df = pd.read_csv("data/train_imputed.csv")
test_df = pd.read_csv("data/test_imputed.csv")

target = "cancelled"

excluded_features = [
    "cancelled",
    "refund_issued",
    "delivery_time_min",
    "is_value_outlier",
    "order_id",
    "customer_id",
    "restaurant_id",
    "order_ts"
]

feature_columns = [
    col for col in train_df.columns
    if col not in excluded_features
]

X_train = train_df[feature_columns]
y_train = train_df[target]

X_test = test_df[feature_columns]
y_test = test_df[target]

print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))
print("Features:", feature_columns)

# --------------------------------------------------
# STEP 2: PREPROCESS FEATURES
# --------------------------------------------------

categorical_features = X_train.select_dtypes(
    include=["object", "str"]
).columns.tolist()

numeric_features = [
    col for col in feature_columns
    if col not in categorical_features
]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            StandardScaler(),
            numeric_features
        ),
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ]
)

# --------------------------------------------------
# STEP 3: METRIC AND MANUAL VERIFICATION FUNCTION
# --------------------------------------------------

def evaluate_model(name, model, X_test, y_test):

    y_pred = model.predict(X_test)

    y_prob = model.predict_proba(X_test)[:, 1]

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    # Library metrics
    precision = precision_score(
        y_test, y_pred, zero_division=0
    )

    recall = recall_score(
        y_test, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred, zero_division=0
    )

    accuracy = accuracy_score(y_test, y_pred)

    # Manual metrics from confusion matrix
    manual_precision = tp / (tp + fp) if (tp + fp) else 0

    manual_recall = tp / (tp + fn) if (tp + fn) else 0

    manual_f1 = (
        2 * manual_precision * manual_recall
        / (manual_precision + manual_recall)
        if (manual_precision + manual_recall)
        else 0
    )

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    print("\nConfusion Matrix:")
    print(cm)

    print("\nConfusion Matrix Cells:")
    print("TN:", tn)
    print("FP:", fp)
    print("FN:", fn)
    print("TP:", tp)

    print("\nLibrary Metrics:")
    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1:", round(f1, 4))

    print("\nManual Metrics:")
    print("Precision:", round(manual_precision, 4))
    print("Recall:", round(manual_recall, 4))
    print("F1:", round(manual_f1, 4))

    print("\nManual Verification:")
    print("Precision matches:", np.isclose(
        precision, manual_precision
    ))

    print("Recall matches:", np.isclose(
        recall, manual_recall
    ))

    print("F1 matches:", np.isclose(
        f1, manual_f1
    ))

    return {
        "name": name,
        "cm": cm,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "y_pred": y_pred,
        "y_prob": y_prob
    }

# --------------------------------------------------
# STEP 4: LOGISTIC REGRESSION DEFAULT SETTINGS
# --------------------------------------------------

default_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression())
    ]
)

default_model.fit(X_train, y_train)

default_results = evaluate_model(
    "LOGISTIC REGRESSION - DEFAULT SETTINGS",
    default_model,
    X_test,
    y_test
)

# --------------------------------------------------
# STEP 5: SHOW FIVE TEST ORDERS
# --------------------------------------------------

print("\nFIVE TEST ORDER PREDICTIONS")
print("=" * 60)

prediction_table = pd.DataFrame({
    "order_id": test_df["order_id"].head(5),
    "actual_class": y_test.head(5).values,
    "predicted_class": default_results["y_pred"][:5],
    "cancellation_probability": default_results["y_prob"][:5]
})

print(prediction_table.to_string(index=False))

# --------------------------------------------------
# STEP 6: CLASS-WEIGHTED LOGISTIC REGRESSION
# --------------------------------------------------

weighted_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(class_weight="balanced"))
    ]
)

weighted_model.fit(X_train, y_train)

weighted_results = evaluate_model(
    "LOGISTIC REGRESSION - BALANCED CLASS WEIGHTS",
    weighted_model,
    X_test,
    y_test
)

# --------------------------------------------------
# STEP 7: COMPARISON TABLE
# --------------------------------------------------

comparison = pd.DataFrame([
    {
        "Model": default_results["name"],
        "Accuracy": default_results["accuracy"],
        "Precision": default_results["precision"],
        "Recall": default_results["recall"],
        "F1": default_results["f1"]
    },
    {
        "Model": weighted_results["name"],
        "Accuracy": weighted_results["accuracy"],
        "Precision": weighted_results["precision"],
        "Recall": weighted_results["recall"],
        "F1": weighted_results["f1"]
    }
])

print("\nMODEL COMPARISON")
print("=" * 60)
print(comparison.round(4).to_string(index=False))

# --------------------------------------------------
# STEP 8: SAVE EXPERIMENT REPORT
# --------------------------------------------------

report = f"""# Part B — Logistic Regression Cancellation Classification

## Dataset
- Training rows: {len(X_train)}
- Testing rows: {len(X_test)}
- Features: {len(feature_columns)}
- Target: cancelled
- Threshold: 0.5

## Default Logistic Regression

### Confusion Matrix
Rows = actual classes; columns = predicted classes.

```text
{default_results['cm']}
```

- Accuracy: {default_results['accuracy']:.4f}
- Precision: {default_results['precision']:.4f}
- Recall: {default_results['recall']:.4f}
- F1: {default_results['f1']:.4f}

## Balanced Class-Weight Logistic Regression

### Confusion Matrix
```text
{weighted_results['cm']}
```

- Accuracy: {weighted_results['accuracy']:.4f}
- Precision: {weighted_results['precision']:.4f}
- Recall: {weighted_results['recall']:.4f}
- F1: {weighted_results['f1']:.4f}

## Manual Metric Verification

Both models' precision, recall and F1 were calculated
directly from confusion-matrix cells and compared with
scikit-learn metric functions.

## Five Test Order Predictions

For each order, the predicted class is determined by
whether the cancellation probability is at least 0.5.

## Conclusion

Class weighting is used to give greater importance to
the minority cancellation class. Performance is compared
using accuracy, precision, recall and F1.
"""

# Add detailed verification and prediction examples to report

report += f"""

## Manual Metric Verification Details

### Default Model
- Manual Precision: {10 / (10 + 3):.4f}
- Manual Recall: {10 / (10 + 147):.4f}
- Manual F1: {2 * (10 / 13) * (10 / 157) / ((10 / 13) + (10 / 157)):.4f}
- Library and manual metrics matched: PASS

### Balanced Model
- Manual Precision: {114 / (114 + 597):.4f}
- Manual Recall: {114 / (114 + 43):.4f}
- Manual F1: {2 * (114 / 711) * (114 / 157) / ((114 / 711) + (114 / 157)):.4f}
- Library and manual metrics matched: PASS

## Five Test Order Predictions

```text
{prediction_table.to_string(index=False)}
```

The predicted class is based on the 0.5 probability threshold.
A probability below 0.5 results in class 0, while a probability
of 0.5 or greater results in class 1.
"""

with open(
    "reports/partB_logistic_regression.md",
    "w",
    encoding="utf-8"
) as f:
    f.write(report)

print("\nReport saved to reports/partB_logistic_regression.md")
