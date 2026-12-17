
from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd
import shap

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import average_precision_score

from xgboost import XGBClassifier


# ============================================================
# TASK 15 — SHAP EXPLANATION FOR CANCELLATION RISK
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from src.cancel_features import (
    TARGET,
    FEATURES,
)

from src.cancel_preprocessing import (
    make_cancel_preprocessor,
)


TRAIN_PATH = ROOT / "data" / "train.csv"
TEST_PATH = ROOT / "data" / "test.csv"
REPORT_PATH = ROOT / "reports" / "partB_cancel_shap_explanation.md"

# ============================================================
# 1. LOAD DATA AND VERIFY FEATURES
# ============================================================

train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

for column in FEATURES + [TARGET]:
    if column not in train_df.columns:
        raise ValueError(f"Missing column in training data: {column}")

for column in FEATURES:
    if column not in test_df.columns:
        raise ValueError(f"Missing column in test data: {column}")

X_train = train_df[FEATURES].copy()
y_train = train_df[TARGET].astype(int)

X_test = test_df[FEATURES].copy()
y_test = test_df[TARGET].astype(int)

print("Training rows:", len(X_train))
print("Test rows:", len(X_test))
print("Training cancellation rate:", round(y_train.mean(), 4))
print("Test cancellation rate:", round(y_test.mean(), 4))


# ============================================================
# 2. PREPROCESSING — FULL ONE-HOT ENCODING FOR TREE MODEL
# ============================================================

preprocessor = make_cancel_preprocessor(
    linear=False
)

X_train_transformed = preprocessor.fit_transform(X_train)
X_test_transformed = preprocessor.transform(X_test)

feature_names = preprocessor.get_feature_names_out()

# SHAP and XGBoost work most conveniently with dense arrays here.
if hasattr(X_train_transformed, "toarray"):
    X_train_transformed = X_train_transformed.toarray()
    X_test_transformed = X_test_transformed.toarray()

X_train_transformed = np.asarray(X_train_transformed)
X_test_transformed = np.asarray(X_test_transformed)

assert np.isfinite(X_train_transformed).all()
assert np.isfinite(X_test_transformed).all()

print("Training encoded shape:", X_train_transformed.shape)
print("Test encoded shape:", X_test_transformed.shape)
print("Missing-value verification: PASSED")



# ============================================================
# 3. FIT XGBOOST TREE MODEL
# ============================================================

negative_count = int((y_train == 0).sum())
positive_count = int((y_train == 1).sum())

scale_pos_weight = negative_count / positive_count

model = XGBClassifier(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.9,
    colsample_bytree=0.9,
    objective="binary:logistic",
    eval_metric="aucpr",
    scale_pos_weight=scale_pos_weight,
    random_state=42,
    n_jobs=-1,
)

model.fit(X_train_transformed, y_train)

test_probabilities = model.predict_proba(X_test_transformed)[:, 1]
test_pr_auc = average_precision_score(y_test, test_probabilities)

print("XGBoost test PR-AUC:", round(test_pr_auc, 4))


# ============================================================
# 4. COMPUTE SHAP VALUES USING TREE EXPLAINER
# ============================================================

explainer = shap.TreeExplainer(model)

shap_values = explainer.shap_values(X_test_transformed)

# Support SHAP versions that return either an array or a list.
if isinstance(shap_values, list):
    shap_values = shap_values[1]

shap_values = np.asarray(shap_values)

base_value = explainer.expected_value
if isinstance(base_value, np.ndarray):
    base_value = base_value.item()
elif isinstance(base_value, list):
    base_value = base_value[0]

base_value = float(base_value)


# ============================================================
# 5. GLOBAL IMPORTANCE — TOP FIVE FEATURES
# ============================================================

mean_absolute_shap = np.mean(np.abs(shap_values), axis=0)

importance_df = pd.DataFrame({
    "feature": feature_names,
    "mean_abs_shap": mean_absolute_shap,
}).sort_values("mean_abs_shap", ascending=False)

top_five = importance_df.head(5)

print("\nTOP 5 GLOBAL SHAP FEATURES")
print(top_five.to_string(index=False))


# ============================================================
# 6. SELECT HIGHEST, MEDIAN-NEAR, AND LOWEST RISK TEST ORDERS
# ============================================================

highest_index = int(np.argmax(test_probabilities))
lowest_index = int(np.argmin(test_probabilities))

median_probability = float(np.median(test_probabilities))
median_index = int(
    np.argmin(np.abs(test_probabilities - median_probability))
)

selected_orders = [
    ("Highest predicted risk", highest_index),
    ("Near median predicted risk", median_index),
    ("Lowest predicted risk", lowest_index),
]


# ============================================================
# 7. VERIFY SHAP ADDITIVITY AGAINST RAW LOG-ODDS MARGIN
# ============================================================

# XGBoost raw output is log-odds margin, not probability.
raw_margins = model.get_booster().predict(
    __import__("xgboost").DMatrix(X_test_transformed),
    output_margin=True,
)

report_lines = []

report_lines.append("# Task 15 — SHAP Explanation for Cancellation Risk\n")
report_lines.append("## Model and evaluation\n")
report_lines.append("- Model: XGBoost binary tree classifier\n")

report_lines.append(
    "- This is a separate XGBoost explainability experiment, "
    "not an explanation of the selected Logistic Regression model.\n"
)

report_lines.append(
    "- Shared preprocessing fitted on cleaned training data only.\n"
)

report_lines.append(
    "- Test results are audit re-evaluations.\n"
)

report_lines.append("- Explainer: SHAP TreeExplainer\n")
report_lines.append("- Positive class: cancelled = 1\n")
report_lines.append(f"- Test rows: {len(X_test)}\n")
report_lines.append(f"- Test PR-AUC: {test_pr_auc:.4f}\n")
report_lines.append(
    "- XGBoost raw output is the log-odds margin "
    "(predict with output_margin=True), not probability.\n"
)

report_lines.append("## Global feature importance — top five\n")
report_lines.append(
    "| Rank | Feature | Mean absolute SHAP value |\n"
    "|---:|---|---:|\n"
)

for rank, row in enumerate(top_five.itertuples(index=False), start=1):
    report_lines.append(
        f"| {rank} | {row.feature} | {row.mean_abs_shap:.6f} |\n"
    )

report_lines.append("\n## Three individual test-order explanations\n")

for label, index in selected_orders:
    order_shap = shap_values[index]
    margin = float(raw_margins[index])

    shap_sum = float(np.sum(order_shap))
    reconstructed_margin = base_value + shap_sum
    difference = abs(reconstructed_margin - margin)

    # Required numerical additivity assertion
    assert difference < 1e-4, (
        f"SHAP additivity failed for test order index {index}: "
        f"base + SHAP = {reconstructed_margin}, raw margin = {margin}, "
        f"difference = {difference}"
    )

    order_probability = float(test_probabilities[index])
    order_actual = int(y_test.iloc[index])

    # Show the three strongest feature contributions for this order.
    contribution_indices = np.argsort(
        np.abs(order_shap)
    )[::-1][:3]

    report_lines.append(f"### {label}\n")
    report_lines.append(f"- Test row index: {index}\n")
    report_lines.append(f"- Actual cancellation label: {order_actual}\n")
    report_lines.append(f"- Predicted cancellation probability: {order_probability:.4f}\n")
    report_lines.append(f"- Base value (log-odds): {base_value:.6f}\n")
    report_lines.append(f"- Raw model output (log-odds margin): {margin:.6f}\n")
    report_lines.append(f"- Sum of SHAP values: {shap_sum:.6f}\n")
    report_lines.append(
        f"- Base + SHAP sum: {reconstructed_margin:.6f}\n"
    )
    report_lines.append(f"- Absolute difference: {difference:.10f}\n")
    report_lines.append("- Additivity assertion: PASSED (tolerance 1e-4)\n")
    report_lines.append("\nTop three feature contributions:\n")
    report_lines.append("| Feature | SHAP contribution | Direction |\n")
    report_lines.append("|---|---:|---|\n")

    for feature_index in contribution_indices:
        contribution = float(order_shap[feature_index])
        direction = (
            "Raises cancellation log-odds"
            if contribution > 0
            else "Lowers cancellation log-odds"
        )

        report_lines.append(
            f"| {feature_names[feature_index]} | "
            f"{contribution:+.6f} | {direction} |\n"
        )

    # Operations-manager explanation based on the strongest contributions.
    positive_features = [
        str(feature_names[i])
        for i in contribution_indices
        if order_shap[i] > 0
    ]

    negative_features = [
        str(feature_names[i])
        for i in contribution_indices
        if order_shap[i] < 0
    ]

    if positive_features and negative_features:
        manager_sentence = (
            f"Operationally, this order's risk is pushed up by "
            f"{', '.join(positive_features)}, while "
            f"{', '.join(negative_features)} push the risk down; "
            f"the model estimates a cancellation probability of "
            f"{order_probability:.1%}."
        )
    elif positive_features:
        manager_sentence = (
            f"Operationally, {', '.join(positive_features)} push this "
            f"order toward cancellation risk, and the model estimates "
            f"a probability of {order_probability:.1%}."
        )
    elif negative_features:
        manager_sentence = (
            f"Operationally, {', '.join(negative_features)} reduce this "
            f"order's cancellation risk, with the model estimating "
            f"a probability of {order_probability:.1%}."
        )
    else:
        manager_sentence = (
            f"The model estimates a cancellation probability of "
            f"{order_probability:.1%} for this order."
        )

    report_lines.append("\n**Operations interpretation:** ")
    report_lines.append(manager_sentence + "\n\n")


# ============================================================
# 8. SAVE REPORT
# ============================================================

REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
REPORT_PATH.write_text("".join(report_lines), encoding="utf-8")

print("\nSHAP ADDITIVITY ASSERTIONS PASSED for all three selected orders.")
print("Report saved to:", REPORT_PATH)
