
import sys
import os
import hashlib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

from src.features import build_features


# ============================================================
# STEP 1: PROJECT SETUP
# ============================================================

#PROJECT_ROOT = Path(__file__).resolve().parents[1]
#sys.path.insert(0, str(PROJECT_ROOT))
#os.chdir(PROJECT_ROOT)

#print("=" * 65)
#print("FINAL ETA MODEL EVALUATION")
#print("=" * 65)


# ============================================================
# STEP 2: LOAD TRAIN AND TEST DATA
# ============================================================

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

print("\nTRAINING ROWS:", len(train))
print("TEST ROWS:", len(test))

X_train = train.drop(columns=["delivery_time_min"])
y_train = train["delivery_time_min"]

X_test = test.drop(columns=["delivery_time_min"])
y_test = test["delivery_time_min"]


# ============================================================
# STEP 3: TRAIN-ONLY RESTAURANT FREQUENCY
# ============================================================

freq_counts = train["restaurant_id"].value_counts().to_dict()


# ============================================================
# STEP 4: FEATURE COLUMN DEFINITIONS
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
# STEP 5: PREPROCESSING PIPELINES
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
# STEP 6: BUILD COMPLETE ETA PIPELINE
# FEATURE ENGINEERING MUST BE THE FIRST STEP
# ============================================================

feature_transformer = FunctionTransformer(
    build_features,
    kw_args={"freq_counts": freq_counts},
    validate=False
)

eta_pipeline = Pipeline([
    ("features", feature_transformer),
    ("preprocessor", preprocessor),
    ("model", LinearRegression())
])


# ============================================================
# STEP 7: FIT ON ALL TRAINING DATA
# ============================================================

print("\nFITTING FINAL LINEAR REGRESSION PIPELINE...")

eta_pipeline.fit(X_train, y_train)

print("FINAL MODEL TRAINING COMPLETED!")


# ============================================================
# STEP 8: FINAL HELD-OUT TEST EVALUATION
# ============================================================

print("\n" + "=" * 65)
print("FINAL TEST RESULTS")
print("=" * 65)

y_pred = eta_pipeline.predict(X_test)

test_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
test_mae = mean_absolute_error(y_test, y_pred)
test_r2 = r2_score(y_test, y_pred)

print("\nTEST RMSE:", round(test_rmse, 4))
print("TEST MAE:", round(test_mae, 4))
print("TEST R2:", round(test_r2, 4))

# ============================================================
# STEP 8A: AUTOMATICALLY LOG FINAL MODEL RESULTS
# ============================================================

experiment_log_path = Path("experiments/experiment_log.csv")

final_record = {
    "run_id": "FINAL_ETA_01",
    "model": "LinearRegression",
    "data_version": "36d96ffe54cd047906ccdbb84b6eac932f3fd67033a5465f75761f3c2a9b60ef",
    "params_json": "{}",
    "cv_rmse_mean": np.nan,
    "cv_rmse_std": np.nan,
    "val_rmse": 4.7807,
    "test_rmse": test_rmse,
    "test_mae": test_mae,
    "test_r2": test_r2,
    "notes": "FINAL model; selected on validation RMSE and evaluated on held-out test set"
}

experiment_log = pd.read_csv(experiment_log_path)

# Remove an older final record if the script is rerun
experiment_log = experiment_log[
    experiment_log["run_id"] != "FINAL_ETA_01"
]

# Append the current final result
experiment_log = pd.concat(
    [experiment_log, pd.DataFrame([final_record])],
    ignore_index=True
)

experiment_log.to_csv(experiment_log_path, index=False)

print("\nFINAL MODEL RESULTS LOGGED SUCCESSFULLY!")
print("Experiment log:", experiment_log_path)
# ============================================================
# STEP 9: RESIDUAL ANALYSIS
# RESIDUAL = ACTUAL ETA - PREDICTED ETA
# ============================================================

residuals = y_test.to_numpy() - y_pred

print("\n" + "=" * 65)
print("RESIDUAL ANALYSIS")
print("=" * 65)

print("Residual mean:", round(np.mean(residuals), 4))
print("Residual standard deviation:", round(np.std(residuals), 4))
print("Minimum residual:", round(np.min(residuals), 4))
print("Maximum residual:", round(np.max(residuals), 4))


# ============================================================
# STEP 10: TEST RMSE BY CITY
# ============================================================

print("\n" + "=" * 65)
print("TEST RMSE BY CITY")
print("=" * 65)

city_results = pd.DataFrame({
    "city": test["city"].to_numpy(),
    "actual": y_test.to_numpy(),
    "predicted": y_pred
})

city_summary = city_results.groupby("city").apply(
    lambda group: pd.Series({
        "rows": len(group),
        "rmse": np.sqrt(
            mean_squared_error(group["actual"], group["predicted"])
        ),
        "mae": mean_absolute_error(
            group["actual"], group["predicted"]
        )
    }),
    include_groups=False
)

print(city_summary.round(4).to_string())


# ============================================================
# STEP 11: TEST RMSE BY DISTANCE BAND
# MISSING DISTANCE GETS ITS OWN GROUP
# ============================================================

print("\n" + "=" * 65)
print("TEST RMSE BY DISTANCE BAND")
print("=" * 65)


distance_results = pd.DataFrame({
    "distance_km": test["distance_km"].to_numpy(),
    "actual": y_test.to_numpy(),
    "predicted": y_pred
})

distance_results["distance_band"] = pd.cut(
    distance_results["distance_km"],
    bins=[0, 3, 8, np.inf],
    labels=["short (0-3 km)", "medium (3-8 km)", "long (>8 km)"],
    include_lowest=True
).astype("object")

distance_results.loc[
    distance_results["distance_km"].isna(),
    "distance_band"
] = "missing distance"

distance_summary = distance_results.groupby(
    "distance_band",
    observed=True
).apply(
    lambda group: pd.Series({
        "rows": len(group),
        "rmse": np.sqrt(
            mean_squared_error(group["actual"], group["predicted"])
        ),
        "mae": mean_absolute_error(
            group["actual"], group["predicted"]
        )
    }),
    include_groups=False
)

print(distance_summary.round(4).to_string())


# ============================================================
# STEP 12: SAVE MODEL PIPELINE
# ============================================================

Path("models").mkdir(exist_ok=True)

model_path = "models/eta_pipeline.joblib"

joblib.dump(eta_pipeline, model_path)

print("\nMODEL SAVED:", model_path)


# ============================================================
# STEP 13: CALCULATE MODEL SHA-256
# ============================================================

sha256_hash = hashlib.sha256(
    Path(model_path).read_bytes()
).hexdigest()

print("\nMODEL SHA256:")
print(sha256_hash)


# ============================================================
# STEP 14: VERIFY FIVE TEST PREDICTIONS
# ============================================================

print("\n" + "=" * 65)
print("FIVE SAMPLE TEST PREDICTIONS")
print("=" * 65)

prediction_table = pd.DataFrame({
    "actual_delivery_time_min": y_test.iloc[:5].to_numpy(),
    "predicted_delivery_time_min": y_pred[:5],
    "absolute_error_min": np.abs(
        y_test.iloc[:5].to_numpy() - y_pred[:5]
    )
})

print(prediction_table.round(2).to_string(index=False))


# ============================================================
# STEP 15: COMPLETION
# ============================================================

print("\n" + "=" * 65)
print("FINAL ETA EVALUATION COMPLETED!")
print("=" * 65)
