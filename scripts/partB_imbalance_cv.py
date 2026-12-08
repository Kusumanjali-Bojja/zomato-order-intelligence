
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline as SklearnPipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import make_scorer, precision_score, recall_score, f1_score

from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

from xgboost import XGBClassifier


# --------------------------------------------------
# 1. PATHS AND DATA
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "train_imputed.csv"
REPORT_PATH = ROOT / "reports" / "partB_imbalance_cv.md"

df = pd.read_csv(DATA_PATH)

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

X = df[FEATURES].copy()
y = df[TARGET].copy()

print("=" * 60)
print("CANCELLATION RISK - STRATIFIED 5-FOLD CV")
print("=" * 60)

print("Training rows:", len(df))
print("Features:", FEATURES)
print("\nClass distribution:")
print(y.value_counts())
print("\nCancellation rate:", round(y.mean(), 4))


# --------------------------------------------------
# 2. PREPROCESSING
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


# --------------------------------------------------
# 3. SAME STRATIFIED FOLDS FOR EVERY MODEL
# --------------------------------------------------

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)

folds = list(cv.split(X, y))

print("\nFold validation positive counts:")
for fold_number, (_, validation_indices) in enumerate(folds, start=1):
    positives = int(y.iloc[validation_indices].sum())
    print(f"Fold {fold_number}: {positives}")


# --------------------------------------------------
# 4. CLASS IMBALANCE RATIO
# --------------------------------------------------

negative_count = int((y == 0).sum())
positive_count = int((y == 1).sum())

scale_pos_weight = negative_count / positive_count

print("\nNegative / Positive ratio:", round(scale_pos_weight, 4))


# --------------------------------------------------
# 5. DEFINE FIVE MODELS
# --------------------------------------------------

models = {}

# A. Default Logistic Regression
models["Logistic Regression - Default"] = SklearnPipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=2000)),
    ]
)

# B. Logistic Regression with balanced class weights
models["Logistic Regression - Balanced"] = SklearnPipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            LogisticRegression(
                class_weight="balanced",
                max_iter=2000,
            ),
        ),
    ]
)

# C. Logistic Regression with SMOTE
# SMOTE executes only during training-fold fit.
models["Logistic Regression - SMOTE"] = ImbPipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("smote", SMOTE(random_state=42)),
        ("classifier", LogisticRegression(max_iter=2000)),
    ]
)

# D. Random Forest with balanced class weights
models["Random Forest - Balanced"] = SklearnPipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=200,
                class_weight="balanced",
                random_state=42,
                n_jobs=1,
            ),
        ),
    ]
)

# E. XGBoost with positive-class weighting
models["XGBoost - Weighted"] = SklearnPipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            XGBClassifier(
                scale_pos_weight=scale_pos_weight,
                eval_metric="logloss",
                random_state=42,
                n_jobs=1,
            ),
        ),
    ]
)


# --------------------------------------------------
# 6. CROSS-VALIDATION SCORING
# --------------------------------------------------

scoring = {
    "precision": make_scorer(
        precision_score,
        zero_division=0,
    ),
    "recall": make_scorer(
        recall_score,
        zero_division=0,
    ),
    "f1": make_scorer(
        f1_score,
        zero_division=0,
    ),
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc",
}

results = []

for model_name, model in models.items():

    print("\n" + "-" * 60)
    print("Evaluating:", model_name)
    print("-" * 60)

    scores = cross_validate(
        model,
        X,
        y,
        cv=folds,
        scoring=scoring,
        n_jobs=1,
        return_train_score=False,
        error_score="raise",
    )

    result = {
        "Model": model_name,
        "Mean Precision": scores["test_precision"].mean(),
        "Mean Recall": scores["test_recall"].mean(),
        "Mean F1": scores["test_f1"].mean(),
        "Mean PR-AUC": scores["test_pr_auc"].mean(),
        "Mean ROC-AUC": scores["test_roc_auc"].mean(),
        "PR-AUC SD": scores["test_pr_auc"].std(ddof=1),
    }

    results.append(result)

    print("Fold Precision:", np.round(scores["test_precision"], 4))
    print("Fold Recall:", np.round(scores["test_recall"], 4))
    print("Fold F1:", np.round(scores["test_f1"], 4))
    print("Fold PR-AUC:", np.round(scores["test_pr_auc"], 4))
    print("Fold ROC-AUC:", np.round(scores["test_roc_auc"], 4))


# --------------------------------------------------
# 7. RESULTS TABLE
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Mean PR-AUC",
    ascending=False,
).reset_index(drop=True)

print("\n" + "=" * 80)
print("FINAL MODEL COMPARISON")
print("=" * 80)

print(results_df.round(4).to_string(index=False))


# --------------------------------------------------
# 8. SELECT BEST MODEL BY MEAN PR-AUC
# --------------------------------------------------

best_model = results_df.iloc[0]

print("\nBest model by mean CV PR-AUC:")
print(best_model["Model"])

print("Mean PR-AUC:", round(best_model["Mean PR-AUC"], 4))
print("PR-AUC SD:", round(best_model["PR-AUC SD"], 4))

near_tie = False

if len(results_df) > 1:
    second_model = results_df.iloc[1]

    difference = (
        best_model["Mean PR-AUC"]
        - second_model["Mean PR-AUC"]
    )

    reference_sd = max(
        best_model["PR-AUC SD"],
        second_model["PR-AUC SD"],
    )

    near_tie = difference < reference_sd

    print("\nRunner-up:", second_model["Model"])
    print("PR-AUC difference:", round(difference, 4))
    print("Reference fold SD:", round(reference_sd, 4))
    print("Near tie:", near_tie)


# --------------------------------------------------
# 9. SAVE MARKDOWN REPORT
# --------------------------------------------------

report = []

report.append("# Part B - Cancellation Risk Imbalance CV\n")
report.append("## Dataset\n")
report.append(f"- Dataset: `data/train_imputed.csv`")
report.append(f"- Training rows: {len(df)}")
report.append(f"- Features: {len(FEATURES)}")
report.append("- Validation: Stratified 5-fold CV")
report.append("- Shuffle: True")
report.append("- Random state: 42")
report.append("- Same folds used for all five approaches")
report.append("- Test set was not used during model comparison")
report.append("- SMOTE was applied only inside training folds")
report.append("\n## Class Distribution\n")
report.append(f"- Negative class (0): {negative_count}")
report.append(f"- Positive class (1): {positive_count}")
report.append(f"- Negative/positive ratio: {scale_pos_weight:.4f}")
report.append("\n## Model Comparison\n")

report.append(
    results_df.to_markdown(
        index=False,
        floatfmt=".4f",
    )
)

report.append("\n## Best Model\n")
report.append(f"- Selected model: **{best_model['Model']}**")
report.append(
    f"- Mean CV PR-AUC: {best_model['Mean PR-AUC']:.4f}"
)
report.append(
    f"- PR-AUC standard deviation: {best_model['PR-AUC SD']:.4f}"
)
report.append("- Selection criterion: highest mean CV PR-AUC")

if near_tie:
    report.append(
        "\n## Near-Tie Assessment\n"
        "The top two mean CV PR-AUC values differ by less than "
        "the larger of their fold PR-AUC standard deviations. "
        "The result is considered a near tie. The model with the "
        "highest mean CV PR-AUC is still selected."
    )
else:
    report.append(
        "\n## Near-Tie Assessment\n"
        "The top two mean CV PR-AUC values do not differ by less "
        "than the reference fold standard deviation."
    )

report.append(
    "\n## Leakage and Resampling Controls\n"
    "- The held-out test set was not used in this comparison.\n"
    "- The same stratified folds were used for every approach.\n"
    "- Preprocessing was fitted separately within each training fold.\n"
    "- SMOTE was performed only inside the imbalanced-learn pipeline "
    "during training-fold fitting.\n"
    "- Validation folds were never oversampled.\n"
    "- PR-AUC refers to average precision."
)

REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

REPORT_PATH.write_text(
    "\n".join(report),
    encoding="utf-8",
)

print("\nReport saved to:")
print(REPORT_PATH)
