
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
from sklearn.linear_model import LinearRegression

from src.features import build_features

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import KFold, cross_val_score
# Load Part A train and test data
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

# Restaurant frequency counts from training data only
freq_counts = train["restaurant_id"].value_counts().to_dict()

# Build engineered features
train_features = build_features(train, freq_counts)
test_features = build_features(test, freq_counts)

# Target
y_train = train_features["delivery_time_min"]
y_test = test_features["delivery_time_min"]

# Columns that must NOT be model inputs
excluded_columns = [
    "order_id",
    "customer_id",
    "restaurant_id",
    "order_ts",
    "delivery_time_min",
    "cancelled",
    "refund_issued",
]

# Model input columns
X_train = train_features.drop(columns=excluded_columns)
X_test = test_features.drop(columns=excluded_columns)

# Numerical and categorical columns
numeric_columns = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_columns = X_train.select_dtypes(
    include=["object", "category", "str"]
).columns.tolist()

# Numerical preprocessing
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

# Categorical preprocessing
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        drop="first",
        handle_unknown="ignore"
    )),
])

# Combine preprocessing
preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_columns),
    ("categorical", categorical_pipeline, categorical_columns),
])

# Full model pipeline
eta_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LinearRegression()),
])

print("TRAINING INPUT SHAPE:", X_train.shape)
print("TEST INPUT SHAPE:", X_test.shape)
print("NUMERICAL FEATURES:", numeric_columns)
print("CATEGORICAL FEATURES:", categorical_columns)

print("\nPREPROCESSING PIPELINE CREATED!")

# TASK 4: FIRST ETA MODEL - LINEAR REGRESSION

# Split training data into training and validation sets
X_fit, X_val, y_fit, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.20,
    random_state=42
)

print("\nLINEAR REGRESSION TRAINING")

print("Model training rows:", len(X_fit))
print("Validation rows:", len(X_val))

# Train the pipeline
eta_pipeline.fit(X_fit, y_fit)

# Predict validation delivery times
val_predictions = eta_pipeline.predict(X_val)

# Calculate validation metrics
val_rmse = np.sqrt(mean_squared_error(y_val, val_predictions))
val_mae = mean_absolute_error(y_val, val_predictions)
val_r2 = r2_score(y_val, val_predictions)

print("\nLINEAR REGRESSION VALIDATION RESULTS")
print("Validation RMSE:", round(val_rmse, 4))
print("Validation MAE:", round(val_mae, 4))
print("Validation R2:", round(val_r2, 4))

print("\nFIRST ETA MODEL TRAINED SUCCESSFULLY!")

# TASK 5: KNN REGRESSION WITH 5-FOLD CROSS-VALIDATION

print("\nKNN REGRESSION CROSS-VALIDATION")

# Five-fold cross-validation with reproducible shuffling
cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

knn_results = []

# Test odd k values from 3 through 31
for k in range(3, 32, 2):

    knn_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", KNeighborsRegressor(n_neighbors=k))
    ])

    scores = cross_val_score(
        knn_pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1
    )

    mean_rmse = -scores.mean()
    std_rmse = scores.std()

    knn_results.append({
        "k": k,
        "mean_cv_rmse": mean_rmse,
        "std_cv_rmse": std_rmse
    })

    print(
        f"k={k:2d} | "
        f"Mean CV RMSE={mean_rmse:.4f} | "
        f"Std={std_rmse:.4f}"
    )

# Find best k using CV only
best_knn = min(
    knn_results,
    key=lambda result: result["mean_cv_rmse"]
)

print("\nBEST KNN CONFIGURATION")
print("Best k:", best_knn["k"])
print("Best CV RMSE:", round(best_knn["mean_cv_rmse"], 4))

print("\nKNN CROSS-VALIDATION COMPLETED!")
