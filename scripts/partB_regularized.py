
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.model_selection import KFold, cross_val_score

from src.features import build_features

# Load Part A data
train = pd.read_csv("data/train.csv")

# Frequency encoding from training data only
freq_counts = train["restaurant_id"].value_counts().to_dict()

train_features = build_features(train, freq_counts)

y_train = train_features["delivery_time_min"]

excluded_columns = [
    "order_id",
    "customer_id",
    "restaurant_id",
    "order_ts",
    "delivery_time_min",
    "cancelled",
    "refund_issued",
]

X_train = train_features.drop(columns=excluded_columns)

numeric_columns = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_columns = X_train.select_dtypes(
    include=["object", "category", "str"]
).columns.tolist()

# Preprocessing
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        drop="first",
        handle_unknown="ignore"
    )),
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_columns),
    ("categorical", categorical_pipeline, categorical_columns),
])

# 5-fold CV
cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# At least 8 alpha values on a logarithmic scale
alpha_grid = np.logspace(-3, 3, 10)

models = {
    "Ridge": Ridge(),
    "Lasso": Lasso(max_iter=10000),
    "ElasticNet": ElasticNet(
        max_iter=10000,
        l1_ratio=0.5
    ),
}

results = {}

for model_name, model in models.items():

    print(f"\n{model_name} REGULARIZATION CV")

    best_alpha = None
    best_rmse = float("inf")

    for alpha in alpha_grid:

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", model.set_params(alpha=alpha)),
        ])

        scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring="neg_root_mean_squared_error",
            n_jobs=-1
        )

        mean_rmse = -scores.mean()

        print(
            f"alpha={alpha:.5f} | "
            f"CV RMSE={mean_rmse:.4f}"
        )

        if mean_rmse < best_rmse:
            best_rmse = mean_rmse
            best_alpha = alpha

    results[model_name] = {
        "alpha": best_alpha,
        "cv_rmse": best_rmse,
    }

    print("Best alpha:", best_alpha)
    print("Best CV RMSE:", round(best_rmse, 4))

print("\nREGULARIZED MODEL SUMMARY")

for name, result in results.items():
    print(
        name,
        "| Best alpha:", result["alpha"],
        "| CV RMSE:", round(result["cv_rmse"], 4)
    )

# Fit best Lasso configuration on all training data
best_lasso_alpha = results["Lasso"]["alpha"]

lasso_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", Lasso(
        alpha=best_lasso_alpha,
        max_iter=10000
    )),
])

lasso_pipeline.fit(X_train, y_train)

feature_names = (
    lasso_pipeline.named_steps["preprocessor"]
    .get_feature_names_out()
)

coefficients = (
    lasso_pipeline.named_steps["model"].coef_
)

nonzero_features = [
    (name, coef)
    for name, coef in zip(feature_names, coefficients)
    if abs(coef) > 1e-8
]

zero_count = sum(
    abs(coef) <= 1e-8
    for coef in coefficients
)

print("\nLASSO FEATURE SELECTION")
print("Total transformed features:", len(coefficients))
print("Zero coefficients:", zero_count)
print("Non-zero coefficients:", len(nonzero_features))

print("\nNON-ZERO LASSO FEATURES")

for name, coef in nonzero_features:
    print(name, round(coef, 4))

print("\nREGULARIZATION EXPERIMENT COMPLETED!")
