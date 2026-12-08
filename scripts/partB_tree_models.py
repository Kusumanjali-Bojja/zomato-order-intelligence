
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np

from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from src.features import build_features

# Load Part A data
train = pd.read_csv("data/train.csv")

# Restaurant frequency from training data only
freq_counts = train["restaurant_id"].value_counts().to_dict()

train_features = build_features(train, freq_counts)

y = train_features["delivery_time_min"]

excluded_columns = [
    "order_id",
    "customer_id",
    "restaurant_id",
    "order_ts",
    "delivery_time_min",
    "cancelled",
    "refund_issued",
]

X = train_features.drop(columns=excluded_columns)

numeric_columns = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_columns = X.select_dtypes(
    include=["object", "category", "str"]
).columns.tolist()

# Preprocessing
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore")),
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_columns),
    ("categorical", categorical_pipeline, categorical_columns),
])

# Fixed 80/20 validation split
X_fit, X_val, y_fit, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# Random Forest
rf_model = RandomForestRegressor(
    n_estimators=300,
    random_state=42,
    n_jobs=-1,
    bootstrap=True,
    oob_score=True
)

rf_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", rf_model),
])

print("\nRANDOM FOREST TRAINING")
print("Training rows:", len(X_fit))
print("Validation rows:", len(X_val))

rf_pipeline.fit(X_fit, y_fit)

# Out-of-Bag R²
oob_r2 = rf_pipeline.named_steps["model"].oob_score_

# Validation predictions
val_predictions = rf_pipeline.predict(X_val)

val_rmse = np.sqrt(
    mean_squared_error(y_val, val_predictions)
)

val_mae = mean_absolute_error(
    y_val, val_predictions
)

val_r2 = r2_score(
    y_val, val_predictions
)

print("\nRANDOM FOREST RESULTS")
print("OOB R2:", round(oob_r2, 4))
print("Validation RMSE:", round(val_rmse, 4))
print("Validation MAE:", round(val_mae, 4))
print("Validation R2:", round(val_r2, 4))

print("\nRANDOM FOREST TRAINING COMPLETED!")

# TASK 8: RANDOM FOREST FEATURE IMPORTANCE

print("\nRANDOM FOREST IMPURITY IMPORTANCE")

# Get transformed feature names
feature_names = (
    rf_pipeline.named_steps["preprocessor"]
    .get_feature_names_out()
)

# Get impurity importance from trained forest
impurity_importance = (
    rf_pipeline.named_steps["model"]
    .feature_importances_
)

impurity_df = pd.DataFrame({
    "feature": feature_names,
    "importance": impurity_importance
})

impurity_df = impurity_df.sort_values(
    "importance",
    ascending=False
)

print("\nTOP 5 IMPURITY FEATURES")
print(impurity_df.head(5).to_string(index=False))


print("\nRANDOM FOREST PERMUTATION IMPORTANCE")

permutation_result = permutation_importance(
    rf_pipeline,
    X_val,
    y_val,
    scoring="neg_root_mean_squared_error",
    n_repeats=5,
    random_state=42,
    n_jobs=-1
)

permutation_df = pd.DataFrame({
    "feature": X_val.columns,
    "importance_mean": permutation_result.importances_mean,
    "importance_std": permutation_result.importances_std
})

permutation_df = permutation_df.sort_values(
    "importance_mean",
    ascending=False
)

print("\nTOP 5 PERMUTATION FEATURES")
print(permutation_df.head(5).to_string(index=False))

print("\nFEATURE IMPORTANCE ANALYSIS COMPLETED!")