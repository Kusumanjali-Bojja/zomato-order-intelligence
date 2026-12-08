
import sys
from pathlib import Path
# --------------------------------------------------
# STEP 1: PROJECT ROOT
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder



# STEP 2: LOAD TRAINING DATA

train = pd.read_csv("data/train.csv")

# Keep restaurant_id and order_ts until feature engineering is done
X_train = train.drop(
    columns=[
        "order_id",
        "customer_id",
        "delivery_time_min",
        "cancelled",
        "refund_issued",
    ],
    errors="ignore",
)

# STEP 3: FEATURE ENGINEERING

from src.features import build_features

freq_counts = train["restaurant_id"].value_counts().to_dict()

X_train = build_features(X_train, freq_counts)

# Remove raw ID and timestamp after feature engineering
X_train = X_train.drop(
    columns=["restaurant_id", "order_ts"],
    errors="ignore",
)


# --------------------------------------------------
# STEP 4: SELECT FEATURES
# --------------------------------------------------

numeric_cols = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_cols = X_train.select_dtypes(
    exclude=["number"]
).columns.tolist()

# Remove redundant feature for linear design matrix
numeric_cols = [
    col for col in numeric_cols
    if col != "is_rain"
]

# Remove target / leakage columns if present
excluded_cols = [
    "delivery_time_min",
    "cancelled",
    "refund_issued",
    "order_id",
    "customer_id",
    "restaurant_id",
    "order_ts",
]

numeric_cols = [
    col for col in numeric_cols
    if col not in excluded_cols
]

categorical_cols = [
    col for col in categorical_cols
    if col not in excluded_cols
]

print("Numeric columns:", numeric_cols)
print("Categorical columns:", categorical_cols)

# --------------------------------------------------
# STEP 5: PREPROCESSING
# --------------------------------------------------

preprocessor = ColumnTransformer([
    (
        "numeric",
        Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]),
        numeric_cols,
    ),
    (
        "categorical",
        Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(
                drop="first",
                handle_unknown="ignore",
            )),
        ]),
        categorical_cols,
    ),
])

# --------------------------------------------------
# STEP 6: FIT AND TRANSFORM
# --------------------------------------------------

X_encoded = preprocessor.fit_transform(X_train)

if hasattr(X_encoded, "toarray"):
    X_encoded = X_encoded.toarray()

# --------------------------------------------------
# STEP 7: ADD INTERCEPT
# --------------------------------------------------

X_with_intercept = np.column_stack([
    np.ones(len(X_encoded)),
    X_encoded,
])

# --------------------------------------------------
# STEP 8: CHECK MATRIX RANK
# --------------------------------------------------

rank = np.linalg.matrix_rank(X_with_intercept)

expected_rank = X_with_intercept.shape[1]

print("\nLINEAR DESIGN MATRIX RANK CHECK")
print("Rows:", X_with_intercept.shape[0])
print("Columns including intercept:", expected_rank)
print("Matrix rank:", rank)
print("Full rank:", rank == expected_rank)

# --------------------------------------------------
# STEP 9: IDENTIFY REDUNDANT FEATURES IF NEEDED
# --------------------------------------------------

if rank != expected_rank:

    feature_names = preprocessor.get_feature_names_out()

    current_matrix = X_with_intercept[:, :1]
    current_rank = np.linalg.matrix_rank(current_matrix)

    print("\nCHECKING EACH FEATURE FOR RANK DEFICIENCY")

    for i in range(X_encoded.shape[1]):

        candidate = np.column_stack([
            current_matrix,
            X_encoded[:, i],
        ])

        new_rank = np.linalg.matrix_rank(candidate)

        if new_rank == current_rank:
            print("DEPENDENT FEATURE FOUND:", feature_names[i])

        else:
            current_matrix = candidate
            current_rank = new_rank

    print("\nFinal rank:", current_rank)
    print("Final columns:", current_matrix.shape[1])

else:
    print("\nFULL-RANK MATRIX VERIFIED")

# --------------------------------------------------
# STEP 10: FINAL ASSERTION
# --------------------------------------------------

assert rank == expected_rank, (
    "Design matrix is not full rank!"
)

print("\nRANK CHECK PASSED!")
