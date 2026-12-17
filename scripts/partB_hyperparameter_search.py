
import sys
import os
import json
import hashlib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor

from src.features import build_features


# ============================================================
# STEP 1: PROJECT SETUP
# ============================================================

#PROJECT_ROOT = Path(__file__).resolve().parents[1]
#sys.path.insert(0, str(PROJECT_ROOT))
#os.chdir(PROJECT_ROOT)

#print("PROJECT ROOT:", PROJECT_ROOT)


# ============================================================
# STEP 2: LOAD TRAINING DATA ONLY
# ============================================================

train = pd.read_csv("data/train.csv")

print("\nTRAINING ROWS:", len(train))

X_train = train.drop(columns=["delivery_time_min"])
y_train = train["delivery_time_min"]

freq_counts = train["restaurant_id"].value_counts().to_dict()

data_hash = hashlib.sha256(
    pd.read_csv("data/train.csv").to_csv(index=False).encode()
).hexdigest()

print("Training data SHA256:", data_hash)


# ============================================================
# STEP 3: DEFINE FEATURE COLUMNS
# ============================================================

numeric_columns = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
    "rating",
    "avg_prep_min",
    "price_tier",
    "hour",
    "is_peak_hour",
    "hour_sin",
    "hour_cos",
    "restaurant_frequency",
    "is_rain",
    "distance_rain_interaction"
]

categorical_columns = [
    "city",
    "weather",
    "payment_mode",
    "cuisine",
    "distance_band"
]


# ============================================================
# STEP 4: CREATE PREPROCESSING PIPELINES
# ============================================================

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        drop="first",
        handle_unknown="ignore"
    ))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_columns),
    ("categorical", categorical_pipeline, categorical_columns)
])


# ============================================================
# STEP 5: CREATE MODEL PIPELINE
# FEATURE ENGINEERING IS THE FIRST STEP
# ============================================================

feature_transformer = FunctionTransformer(
    build_features,
    kw_args={"freq_counts": freq_counts},
    validate=False
)

ridge_pipeline = Pipeline([
    ("features", feature_transformer),
    ("preprocessor", preprocessor),
    ("model", Ridge())
])


# ============================================================
# STEP 6: GRID SEARCH - RIDGE REGRESSION
# ============================================================

print("\n" + "=" * 60)
print("GRID SEARCH: RIDGE REGRESSION")
print("=" * 60)

ridge_param_grid = {
    "model__alpha": [
        0.001,
        0.01,
        0.1,
        1,
        10,
        100,
        500,
        1000
    ]
}

grid_search = GridSearchCV(
    estimator=ridge_pipeline,
    param_grid=ridge_param_grid,
    scoring="neg_root_mean_squared_error",
    cv=5,
    n_jobs=-1,
    verbose=1,
    return_train_score=False
)

grid_search.fit(X_train, y_train)

print("\nRIDGE BEST PARAMETERS:")
print(grid_search.best_params_)

print("\nRIDGE BEST CV RMSE:")
print(-grid_search.best_score_)


# ============================================================
# STEP 7: RANDOMIZED SEARCH - RANDOM FOREST
# ============================================================

print("\n" + "=" * 60)
print("RANDOMIZED SEARCH: RANDOM FOREST")
print("=" * 60)

rf_numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

rf_categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore"
    ))
])

rf_preprocessor = ColumnTransformer([
    ("numeric", rf_numeric_pipeline, numeric_columns),
    ("categorical", rf_categorical_pipeline, categorical_columns)
])

rf_pipeline = Pipeline([
    ("features", feature_transformer),
    ("preprocessor", rf_preprocessor),
    ("model", RandomForestRegressor(
        random_state=42,
        n_jobs=1
    ))
])

rf_param_distributions = {
    "model__n_estimators": [100, 150, 200, 250],
    "model__max_depth": [None, 10, 20, 30],
    "model__min_samples_split": [2, 5, 10],
    "model__min_samples_leaf": [1, 2, 4],
    "model__max_features": ["sqrt", 0.7, 1.0]
}

random_search = RandomizedSearchCV(
    estimator=rf_pipeline,
    param_distributions=rf_param_distributions,
    n_iter=20,
    scoring="neg_root_mean_squared_error",
    cv=5,
    random_state=42,
    n_jobs=-1,
    verbose=1,
    return_train_score=False
)

random_search.fit(X_train, y_train)

print("\nRANDOM FOREST BEST PARAMETERS:")
print(random_search.best_params_)

print("\nRANDOM FOREST BEST CV RMSE:")
print(-random_search.best_score_)


# ============================================================
# STEP 8: SAVE EXPERIMENT LOG
# TEST METRICS MUST REMAIN BLANK
# ============================================================

experiment_rows = []

# Grid Search results
for i, params in enumerate(grid_search.cv_results_["params"]):

    experiment_rows.append({
        "run_id": f"RIDGE_GRID_{i + 1:02d}",
        "model": "Ridge",
        "data_version": data_hash,
        "params_json": json.dumps(params),
        "cv_rmse_mean": -grid_search.cv_results_["mean_test_score"][i],
        "cv_rmse_std": grid_search.cv_results_["std_test_score"][i],
        "val_rmse": np.nan,
        "test_rmse": np.nan,
        "test_mae": np.nan,
        "test_r2": np.nan,
        "notes": "5-fold CV grid search on training data only"
    })


# Randomized Search results
for i, params in enumerate(random_search.cv_results_["params"]):

    experiment_rows.append({
        "run_id": f"RF_RANDOM_{i + 1:02d}",
        "model": "RandomForest",
        "data_version": data_hash,
        "params_json": json.dumps(params),
        "cv_rmse_mean": -random_search.cv_results_["mean_test_score"][i],
        "cv_rmse_std": random_search.cv_results_["std_test_score"][i],
        "val_rmse": np.nan,
        "test_rmse": np.nan,
        "test_mae": np.nan,
        "test_r2": np.nan,
        "notes": "5-fold CV randomized search on training data only"
    })


# Create experiments folder if missing
Path("experiments").mkdir(exist_ok=True)

experiment_df = pd.DataFrame(experiment_rows)

experiment_df.to_csv(
    "experiments/experiment_log.csv",
    index=False
)

print("\nEXPERIMENT LOG SAVED:")
print("experiments/experiment_log.csv")

print("\nTOTAL EXPERIMENTS LOGGED:", len(experiment_df))

print("\nHYPERPARAMETER SEARCH COMPLETED!")
