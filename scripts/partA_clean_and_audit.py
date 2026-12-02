
import pandas as pd
from sklearn.model_selection import train_test_split
from src.cleaning import clean_orders
from src.cleaning import clean_orders, impute_train_test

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

# STEP 6: OUTLIER DETECTION USING IQR

Q1 = train["order_value_inr"].quantile(0.25)
Q3 = train["order_value_inr"].quantile(0.75)

IQR = Q3 - Q1

lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR

# Apply training limits to both datasets
train["is_value_outlier"] = (
    (train["order_value_inr"] < lower_limit) |
    (train["order_value_inr"] > upper_limit)
)

test["is_value_outlier"] = (
    (test["order_value_inr"] < lower_limit) |
    (test["order_value_inr"] > upper_limit)
)

print("\nOUTLIER DETECTION RESULTS")
print("Q1:", Q1)
print("Q3:", Q3)
print("IQR:", IQR)
print("Lower limit:", lower_limit)
print("Upper limit:", upper_limit)

print("Training outliers:", train["is_value_outlier"].sum())
print("Testing outliers:", test["is_value_outlier"].sum())

# STEP 7: SAVE TRAIN AND TEST DATASETS

train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)

print("\nDATASETS SAVED SUCCESSFULLY")
print("Training file: data/train.csv")
print("Testing file: data/test.csv")

# STEP 8: CHECK MISSING VALUES

print("\nMISSING VALUES BEFORE IMPUTATION")

print("\nTraining dataset:")
print(train.isnull().sum())

print("\nTesting dataset:")
print(test.isnull().sum())

# STEP 7: IMPUTE MISSING VALUES

train_imputed, test_imputed = impute_train_test(train, test)

print("\nMISSING VALUES AFTER IMPUTATION")

print("\nTraining missing values:", train_imputed.isnull().sum().sum())
print("Testing missing values:", test_imputed.isnull().sum().sum())

# Save imputed datasets
train_imputed.to_csv("data/train_imputed.csv", index=False)
test_imputed.to_csv("data/test_imputed.csv", index=False)

print("\nIMPUTED DATASETS SAVED SUCCESSFULLY")