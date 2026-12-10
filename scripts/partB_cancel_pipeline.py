
from pathlib import Path
import sys

import pandas as pd
import numpy as np
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from xgboost import XGBClassifier


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

TRAIN_PATH = ROOT / "data" / "train_imputed.csv"
TEST_PATH = ROOT / "data" / "test_imputed.csv"
MODEL_PATH = ROOT / "models" / "cancel_pipeline.joblib"


# ============================================================
# CANCELLATION FEATURES
# ============================================================

NUMERIC_FEATURES = [
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
]

CATEGORICAL_FEATURES = [
    "city",
    "items",
    "weather",
    "payment_mode",
    "promo_used",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

TARGET = "cancelled"


# ============================================================
# FIRST PIPELINE STEP: BUILD FEATURES
# ============================================================

def build_cancel_features(df):
    """
    Cancellation-specific feature builder.

    Selects the same nine approved features used in Task 15.
    Does not introduce new features or use the target.
    """

    return df[FEATURES].copy()


# ============================================================
# LOAD DATA
# ============================================================

train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

X_train = train_df.drop(columns=[TARGET])
y_train = train_df[TARGET].astype(int)

X_test = test_df.drop(columns=[TARGET])
y_test = test_df[TARGET].astype(int)

print("TRAINING ROWS:", len(X_train))
print("TEST ROWS:", len(X_test))


# ============================================================
# PREPROCESSING
# ============================================================

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, NUMERIC_FEATURES),
    ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
])


# ============================================================
# FINAL XGBOOST MODEL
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


# ============================================================
# COMPLETE PIPELINE
# ============================================================

cancel_pipeline = Pipeline([
    ("build_features", FunctionTransformer(
        build_cancel_features,
        validate=False,
    )),
    ("preprocessor", preprocessor),
    ("model", model),
])


# ============================================================
# FIT FINAL PIPELINE ON ALL TRAINING ROWS
# ============================================================

print("\nFITTING FINAL CANCELLATION PIPELINE")

cancel_pipeline.fit(X_train, y_train)

print("FINAL PIPELINE FITTED SUCCESSFULLY")


# ============================================================
# SAVE PIPELINE
# ============================================================

MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

joblib.dump(cancel_pipeline, MODEL_PATH)

file_size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)

print("\nPIPELINE SAVED")
print("Path:", MODEL_PATH)
print("Size MB:", round(file_size_mb, 4))

assert file_size_mb < 25, "Pipeline exceeds 25 MB"


# ============================================================
# RELOAD AND VERIFY
# ============================================================

loaded_pipeline = joblib.load(MODEL_PATH)

test_probabilities = loaded_pipeline.predict_proba(X_test)[:, 1]
test_predictions = loaded_pipeline.predict(X_test)

assert len(test_probabilities) == len(X_test)
assert np.isfinite(test_probabilities).all()
assert ((test_probabilities >= 0) & (test_probabilities <= 1)).all()

print("\nRELOAD VERIFICATION PASSED")
print("Test prediction rows:", len(test_predictions))
print("Sample probabilities:", test_probabilities[:5])
print("File size below 25 MB: PASSED")
print("Pipeline first step:", loaded_pipeline.steps[0][0])
print("\nTASK 16 PIPELINE SAVED AND VERIFIED")
