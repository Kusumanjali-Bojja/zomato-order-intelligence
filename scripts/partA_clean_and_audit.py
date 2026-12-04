
import pandas as pd
from sklearn.model_selection import train_test_split
from src.cleaning import (
    clean_orders,
    impute_train_test,
    flag_outliers
)

# Step 1: Load the original dataset
df = pd.read_csv(
    "data/orders.csv",
    keep_default_na=False,
    na_values=[""]
)

print("Original rows:", len(df))

# Step 2: Clean the dataset
cleaned_df = clean_orders(df)

# Step 3: Display the result
print("Cleaned rows:", len(cleaned_df))
print("Remaining duplicate rows:", cleaned_df.duplicated().sum())

print("\nFirst 5 cleaned records:")
print(cleaned_df.head())


# STEP 4: ASSERTION CHECKS

# 1. Check duplicate rows
assert cleaned_df.duplicated().sum() == 0

# 2. Check city names
expected_cities = {
    "Bengaluru",
    "Mumbai",
    "Delhi",
    "Hyderabad",
    "Pune"
}

assert set(cleaned_df["city"].unique()) == expected_cities

# 3. Items must be at least 1
assert (cleaned_df["items"] >= 1).all()

# 4. Distance must be positive wherever present
assert (cleaned_df["distance_km"].dropna() > 0).all()

# 5. Check timestamps
assert cleaned_df["order_ts"].notna().all()

assert cleaned_df["order_ts"].between(
    pd.Timestamp("2026-01-01 00:00"),
    pd.Timestamp("2026-04-30 23:59")
).all()

# 6. Check order value is numeric
assert pd.api.types.is_numeric_dtype(
    cleaned_df["order_value_inr"]
)

print("All assertion checks passed!")
print("Final cleaned rows:", len(cleaned_df))


# STEP 5: TRAIN-TEST SPLIT

train, test = train_test_split(
    cleaned_df,
    test_size=0.20,
    random_state=42,
    stratify=cleaned_df["cancelled"]
)

print("\nTRAIN-TEST SPLIT RESULTS")
print("Training rows:", len(train))
print("Testing rows:", len(test))

print("\nCancellation rate:")
print("Training:", round(train["cancelled"].mean(), 4))
print("Testing:", round(test["cancelled"].mean(), 4))


# STEP 6: SAVE ORIGINAL TRAIN AND TEST SPLITS

train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)

print("\nTRAIN AND TEST DATASETS SAVED")


# STEP 7: CHECK MISSING VALUES BEFORE IMPUTATION

print("\nMISSING VALUES BEFORE IMPUTATION")

print("\nTraining missing values:")
print(train.isnull().sum())

print("\nTesting missing values:")
print(test.isnull().sum())


# STEP 8: IMPUTE MISSING VALUES

train_imputed, test_imputed = impute_train_test(
    train,
    test
)

#print("\nMISSING VALUES AFTER IMPUTATION")
#print("Training:", train_imputed.isnull().sum().sum())
#print("Testing:", test_imputed.isnull().sum().sum())


# STEP 9: OUTLIER DETECTION

train_imputed, test_imputed = flag_outliers(
    train_imputed,
    test_imputed
)


# STEP 10: SAVE FINAL IMPUTED DATASETS

train_imputed.to_csv(
    "data/train_imputed.csv",
    index=False
)

test_imputed.to_csv(
    "data/test_imputed.csv",
    index=False
)

print("\nFINAL DATASETS SAVED SUCCESSFULLY")
print("Training: data/train_imputed.csv")
print("Testing: data/test_imputed.csv")

print("\nOUTLIER FLAG VERIFICATION")

print("Training outlier column:")
print(train_imputed["is_value_outlier"].value_counts())

print("\nTesting outlier column:")
print(test_imputed["is_value_outlier"].value_counts())

assert "is_value_outlier" in train_imputed.columns
assert "is_value_outlier" in test_imputed.columns

assert len(train_imputed) == 9568
assert len(test_imputed) == 2392

print("\nOUTLIER VERIFICATION PASSED!")