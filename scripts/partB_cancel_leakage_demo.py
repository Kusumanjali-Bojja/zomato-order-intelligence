
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier

# Load dataset
df = pd.read_csv("data/train_imputed.csv")

target = "cancelled"

# Normal candidate features
clean_features = [
    "city",
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather",
    "payment_mode",
    "promo_used",
]

# Deliberately add a post-outcome feature for demonstration
leaky_features = clean_features + ["refund_issued"]

X_clean = df[clean_features]
X_leaky = df[leaky_features]
y = df[target]

# Same split for a fair comparison
X_clean_train, X_clean_test, y_train, y_test = train_test_split(
    X_clean,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42,
)

X_leaky_train, X_leaky_test, _, _ = train_test_split(
    X_leaky,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42,
)

def build_pipeline(X):
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])

    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical),
    ])

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced",
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])

# Fit clean model
clean_model = build_pipeline(X_clean_train)
clean_model.fit(X_clean_train, y_train)

clean_probs = clean_model.predict_proba(X_clean_test)[:, 1]
clean_auc = roc_auc_score(y_test, clean_probs)

# Fit deliberately leaky model
leaky_model = build_pipeline(X_leaky_train)
leaky_model.fit(X_leaky_train, y_train)

leaky_probs = leaky_model.predict_proba(X_leaky_test)[:, 1]
leaky_auc = roc_auc_score(y_test, leaky_probs)

# Output
print("\nLEAKAGE DEMONSTRATION")
print("=====================")
print(f"Clean model ROC-AUC: {clean_auc:.4f}")
print(f"Leaky model ROC-AUC: {leaky_auc:.4f}")
print(f"AUC inflation:       {leaky_auc - clean_auc:+.4f}")

assert 0 <= clean_auc <= 1
assert 0 <= leaky_auc <= 1

print("\nAUC assertions passed.")
print("WARNING: Leaky model includes post-outcome refund_issued.")
print("Do not use the leaky model for production predictions.")
