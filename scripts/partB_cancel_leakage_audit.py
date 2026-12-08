
import pandas as pd

# Load training data only
df = pd.read_csv("data/train_imputed.csv")

target = "cancelled"

# Columns excluded from the initial cancellation model
excluded_features = [
    "cancelled",           # Prediction target
    "refund_issued",       # May be an outcome of cancellation
    "delivery_time_min",   # Final delivery outcome; unavailable beforehand
    "is_value_outlier",    # Audit-derived flag; exclude initially
    "order_id",            # Unique identifier
    "customer_id",         # Identifier; avoid memorization initially
    "restaurant_id",       # Identifier; avoid memorization initially
    "order_ts",            # Raw timestamp; engineer time features separately
]

# Check whether all expected columns exist
missing_columns = [
    col for col in excluded_features
    if col not in df.columns
]

print("=" * 55)
print("CANCELLATION MODEL - LEAKAGE AND FEATURE AUDIT")
print("=" * 55)

print("\nDataset shape:", df.shape)
print("Target:", target)

print("\nExcluded columns and reasons:")
for col in excluded_features:
    if col in df.columns:
        print("-", col)

print("\nMissing expected columns:", missing_columns)

# Candidate model features
feature_columns = [
    col for col in df.columns
    if col not in excluded_features
]

X = df[feature_columns]
y = df[target]

print("\nCandidate prediction features:")
print(feature_columns)

print("\nFeature count:", X.shape[1])
print("Target count:", y.shape[1] if isinstance(y, pd.DataFrame) else len(y))

print("\nTarget distribution:")
print(y.value_counts())

print("\nLeakage check:")
print("Target present in X:", target in X.columns)
print("Refund present in X:", "refund_issued" in X.columns)
print("Delivery time present in X:", "delivery_time_min" in X.columns)

assert target not in X.columns
assert "refund_issued" not in X.columns
assert "delivery_time_min" not in X.columns

print("\nPASS: Target and suspected post-outcome features excluded.")

# Save audit findings to Markdown report
report = f"""# Part B — Cancellation-Risk Leakage Audit

## Dataset
- Source: `data/train_imputed.csv`
- Rows: {len(df)}
- Columns: {df.shape[1]}
- Target: `cancelled`

## Excluded Features

| Feature | Reason |
|---|---|
| cancelled | Prediction target |
| refund_issued | Potential post-cancellation outcome |
| delivery_time_min | Final delivery outcome |
| is_value_outlier | Audit-derived feature excluded initially |
| order_id | Unique identifier |
| customer_id | Identifier; potential memorization |
| restaurant_id | Identifier; potential memorization |
| order_ts | Raw timestamp; temporal features can be engineered |

## Candidate Prediction Features

{chr(10).join('- ' + col for col in feature_columns)}

Total candidate features: {len(feature_columns)}

## Leakage Verification
- Target excluded from X: PASS
- Refund excluded from X: PASS
- Delivery time excluded from X: PASS

## Conclusion

The initial feature set excludes the target and suspected
post-outcome information. These features will be used as
candidates for cancellation-risk modeling.

The test dataset was not used for feature selection or audit.
"""

with open("reports/partB_cancel_leakage_audit.md", "w", encoding="utf-8") as f:
    f.write(report)

print("\nReport saved to reports/partB_cancel_leakage_audit.md")