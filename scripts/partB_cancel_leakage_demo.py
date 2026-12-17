"""Controlled leakage demonstration required by Part B Task 10."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cancel_features import (
    TARGET,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURES,
)

from src.cancel_preprocessing import make_cancel_pipeline

REPORT_PATH = ROOT / "reports" / "partB_cancel_leakage_audit.md"

LEAKAGE_FEATURES = [
    "refund_issued",
    "delivery_time_min",
]


def main():

    print("=" * 65)
    print("TASK 10 - CONTROLLED TARGET LEAKAGE DEMONSTRATION")
    print("=" * 65)

    train = pd.read_csv(ROOT / "data" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv")

    X_train = train.drop(columns=[TARGET])
    y_train = train[TARGET].astype(int)

    X_test = test.drop(columns=[TARGET])
    y_test = test[TARGET].astype(int)

    assert len(train) == 9568
    assert len(test) == 2392

    assert set(train["order_id"]).isdisjoint(
        test["order_id"]
    )

    assert not set(FEATURES).intersection(
        LEAKAGE_FEATURES
    )

    print("Training rows:", len(train))
    print("Test rows:", len(test))
    print("Clean features:", FEATURES)
    print("Deliberate leakage features:", LEAKAGE_FEATURES)

    clean_model = make_cancel_pipeline(
        LogisticRegression(max_iter=2000),
        linear=True,
    )

    clean_model.fit(X_train, y_train)

    clean_probabilities = clean_model.predict_proba(
        X_test
    )[:, 1]

    clean_auc = roc_auc_score(
        y_test, clean_probabilities
    )

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent"),
        ),
        (
            "onehot",
            OneHotEncoder(
                handle_unknown="ignore",
                drop="first",
                sparse_output=False,
            ),
        ),
    ])

    leaky_preprocessor = ColumnTransformer([
        (
            "numeric",
            numeric_pipeline,
            NUMERIC_FEATURES + LEAKAGE_FEATURES,
        ),
        (
            "categorical",
            categorical_pipeline,
            CATEGORICAL_FEATURES,
        ),
    ])

    leaky_model = Pipeline([
        ("preprocessor", leaky_preprocessor),
        ("model", LogisticRegression(max_iter=2000)),
    ])

    leaky_model.fit(X_train, y_train)

    leaky_probabilities = leaky_model.predict_proba(
        X_test
    )[:, 1]

    leaky_auc = roc_auc_score(
        y_test, leaky_probabilities
    )

    assert np.isfinite(clean_probabilities).all()
    assert np.isfinite(leaky_probabilities).all()

    difference = leaky_auc - clean_auc

    print("\nLEAKAGE EXPERIMENT RESULTS")
    print("Clean Logistic Regression ROC-AUC:",
          round(clean_auc, 6))

    print("Leaky Logistic Regression ROC-AUC:",
          round(leaky_auc, 6))

    print("ROC-AUC inflation:",
          round(difference, 6))

    register = [
        (
            "cancelled",
            "Prediction target; unavailable at inference.",
        ),
        (
            "refund_issued",
            "Post-order outcome; unavailable at order time.",
        ),
        (
            "delivery_time_min",
            "Realized delivery outcome; unavailable at order time.",
        ),
        (
            "order_id",
            "Identifier, not a meaningful predictive input.",
        ),
        (
            "customer_id",
            "Raw identifier excluded from this feature design.",
        ),
        (
            "restaurant_id",
            "Raw identifier excluded from classifier inputs.",
        ),
        (
            "order_ts",
            "Raw timestamp excluded from classifier inputs.",
        ),
        (
            "is_value_outlier",
            "Derived audit flag excluded from this classifier.",
        ),
    ]

    register_df = pd.DataFrame(
        register,
        columns=["Excluded feature", "Reason"],
    )

    print("\nLEAKAGE REGISTER")
    print(register_df.to_string(index=False))

    report = [
        "# Part B - Cancellation Leakage Audit",
        "",
        "## Task 10: Controlled leakage demonstration",
        "",
        "- Training rows: 9568",
        "- Test rows: 2392",
        "- Both experiments use Logistic Regression.",
        "- Both use the same Part A train/test split.",
        "- Imputation, scaling and encoding fitted on training only.",
        "- Clean model uses nine approved features.",
        "- Leaky model adds refund_issued and delivery_time_min.",
        "- Test ROC-AUC is a reporting figure only.",
        "",
        "## Experimental results",
        "",
        "| Model | Test ROC-AUC |",
        "|---|---:|",
        f"| Clean Logistic Regression | {clean_auc:.6f} |",
        f"| Deliberately leaky Logistic Regression | {leaky_auc:.6f} |",
        "",
        f"ROC-AUC difference: {difference:.6f}.",
        "",
        "## Interpretation",
        "",
        "Refund status and realized delivery time are downstream",
        "outcomes unavailable when the order is initially placed.",
        "Using them creates target leakage and invalidates the",
        "model as an order-time cancellation predictor.",
        "",
        "The deliberately leaky model is for demonstration only.",
        "It is not eligible for model selection or deployment.",
        "",
        "## Leakage register",
        "",
        register_df.to_markdown(index=False),
        "",
        "## Approved classifier features",
        "",
        *[f"- {feature}" for feature in FEATURES],
        "",
        "## Prediction-time availability assumptions",
        "",
        "- prep_time_min must represent an estimate available at prediction time, not realized preparation duration.",
        "- rider_load must represent a current or estimated workload available at prediction time.",
        "- If either field is only available after the prediction event, the feature must be removed and the model revalidated.",
        "- The current synthetic dataset does not independently establish these production availability assumptions.",
        "",
        "## Verification",
        "",
        "- Training and test order IDs do not overlap.",
        "- Both leakage features excluded from the clean classifier.",
        "- No production model or threshold artifact modified.",
        "- Test figures are audit re-evaluations.",
        "",
    ]

    REPORT_PATH.write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    print("\nReport saved:", REPORT_PATH)
    print("ALL LEAKAGE DEMONSTRATION CHECKS: PASSED")
    print("Production model overwritten: NO")
    print("Production threshold overwritten: NO")


if __name__ == "__main__":
    main()
