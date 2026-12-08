
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from src.features import build_features
from xgboost import XGBRegressor


# TASK 1: LOAD PART A TRAINING DATA
train = pd.read_csv("data/train.csv")

print("Training rows:", len(train))


# TASK 2: TRAIN-ONLY RESTAURANT FREQUENCY
freq_counts = train["restaurant_id"].value_counts().to_dict()


# TASK 3: FEATURE ENGINEERING
train_features = build_features(train, freq_counts)

target = "delivery_time_min"

excluded_columns = [
    "order_id",
    "customer_id",
    "restaurant_id",
    "order_ts",
    "delivery_time_min",
    "cancelled",
    "refund_issued"
]

X = train_features.drop(
    columns=excluded_columns,
    errors="ignore"
)

y = train_features[target]


# TASK 4: IDENTIFY NUMERIC AND CATEGORICAL FEATURES
numeric_columns = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_columns = X.select_dtypes(
    include=["object", "category", "str"]
).columns.tolist()

print("\nNumeric columns:", len(numeric_columns))
print("Categorical columns:", len(categorical_columns))


# TASK 5: SAME FIXED 80/20 VALIDATION SPLIT
X_fit, X_val, y_fit, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nModel training rows:", len(X_fit))
print("Validation rows:", len(X_val))


# TASK 6: PREPROCESSING
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_columns),
    ("categorical", categorical_pipeline, categorical_columns)
])

# Fit preprocessing on model-training data ONLY
X_fit_processed = preprocessor.fit_transform(X_fit)

# Transform validation data using the fitted preprocessor
X_val_processed = preprocessor.transform(X_val)


# TASK 7: XGBOOST WITH EARLY STOPPING
xgb_model = XGBRegressor(
    objective="reg:squarederror",
    eval_metric="rmse",
    n_estimators=1000,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    early_stopping_rounds=30,
    random_state=42,
    n_jobs=-1
)

print("\nTraining XGBoost...")

xgb_model.fit(
    X_fit_processed,
    y_fit,
    eval_set=[(X_val_processed, y_val)],
    verbose=False
)


# TASK 8: VALIDATION PREDICTIONS
y_val_pred = xgb_model.predict(X_val_processed)

rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))
mae = mean_absolute_error(y_val, y_val_pred)
r2 = r2_score(y_val, y_val_pred)


# TASK 9: RESULTS
print("\nXGBOOST VALIDATION RESULTS")
print("-------------------------")
print("Best iteration:", xgb_model.best_iteration)
print("Best validation RMSE during training:", xgb_model.best_score)
print("Validation RMSE:", round(rmse, 4))
print("Validation MAE:", round(mae, 4))
print("Validation R2:", round(r2, 4))

print("\nXGBOOST TRAINING COMPLETED!")
