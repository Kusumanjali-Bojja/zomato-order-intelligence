
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error

# ==========================================
# PART B - STAGE 1
# TASK 1: DELIVERY TIME BASELINE MODEL
# ==========================================

# Step 1: Load Part A training and test data
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

print("TRAINING DATA ROWS:", len(train))
print("TEST DATA ROWS:", len(test))

# Step 2: Define our target column
target = "delivery_time_min"

# Step 3: Calculate average delivery time
# IMPORTANT: Learn the average from training data ONLY
training_mean = train[target].mean()

print("\nAverage delivery time in training data:",
      round(training_mean, 2), "minutes")

# Step 4: Predict the same average for every test order
baseline_predictions = np.full(
    len(test),
    training_mean
)

# Step 5: Get actual delivery times from test data
actual_values = test[target]

# Step 6: Calculate baseline RMSE
baseline_rmse = np.sqrt(
    mean_squared_error(
        actual_values,
        baseline_predictions
    )
)

print("\nBASELINE MODEL RESULTS")
print("---------------------")
print("Baseline RMSE:", round(baseline_rmse, 4), "minutes")

# Step 7: Set our 30% improvement target
required_rmse = baseline_rmse * 0.70

print("\nFINAL MODEL SUCCESS CRITERION")
print("-----------------------------")
print("Baseline RMSE:", round(baseline_rmse, 4))
print("Required final RMSE:", round(required_rmse, 4))
print("Required improvement: 30% or more")

print("\nTASK 1 COMPLETED")

# TASK 2: FEATURE ENGINEERING VERIFICATION

from src.features import build_features

# Restaurant frequency counts calculated ONLY from training data
freq_counts = train["restaurant_id"].value_counts().to_dict()

# Apply feature engineering to training and testing data
train_features = build_features(train, freq_counts)
test_features = build_features(test, freq_counts)

print("\nFEATURE ENGINEERING VERIFICATION")

print("Original training rows:", len(train))
print("Feature training rows:", len(train_features))

print("Original testing rows:", len(test))
print("Feature testing rows:", len(test_features))

print("\nFEATURE COLUMNS")
print(train_features.columns.tolist())

# Check that feature engineering did not change row counts
assert len(train) == len(train_features)
assert len(test) == len(test_features)

# Check that engineered columns exist
required_features = [
    "hour",
    "is_peak_hour",
    "hour_sin",
    "hour_cos",
    "restaurant_frequency",
    "distance_rain_interaction",
    "distance_band"
]

for feature in required_features:
    assert feature in train_features.columns

print("\nFEATURE ENGINEERING CHECK PASSED!")