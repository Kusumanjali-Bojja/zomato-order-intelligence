
import pandas as pd
from sklearn.model_selection import train_test_split
from src.cleaning import (
    clean_orders,
    impute_train_test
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

# STEP 4: OUTLIER DETECTION USING IQR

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

train_imputed, test_imputed = impute_train_test(train, test)

print("\nMISSING VALUES AFTER IMPUTATION")

print("\nTraining missing values:", train_imputed.isnull().sum().sum())
print("Testing missing values:", test_imputed.isnull().sum().sum())

# Save imputed datasets
train_imputed.to_csv("data/train_imputed.csv", index=False)
test_imputed.to_csv("data/test_imputed.csv", index=False)

print("\nIMPUTED DATASETS SAVED SUCCESSFULLY")

# STEP 9: MERGE TRAINING DATA WITH RESTAURANTS AND CUSTOMERS

restaurants = pd.read_csv("data/restaurants.csv")
customers = pd.read_csv("data/customers.csv")

# Merge orders with restaurants
merged_df = train_imputed.merge(
    restaurants,
    on="restaurant_id",
    how="left",
    indicator="_merge_restaurant",
    suffixes=("", "_restaurant"),
    validate="many_to_one"
)

# Merge with customers
merged_df = merged_df.merge(
    customers,
    on="customer_id",
    how="left",
    indicator="_merge_customer",
    suffixes=("", "_customer"),
    validate="many_to_one"
)

# Display merge results
print("\nMERGE VERIFICATION")

print("\nRestaurant merge:")
print(merged_df["_merge_restaurant"].value_counts())

print("\nCustomer merge:")
print(merged_df["_merge_customer"].value_counts())

# Verify that every order found a matching record
assert (merged_df["_merge_restaurant"] == "both").all()
assert (merged_df["_merge_customer"] == "both").all()
assert len(merged_df) == len(train_imputed)
assert merged_df["order_id"].is_unique

print("\nMERGE VERIFICATION PASSED!")
print("Merged training rows:", len(merged_df))

# STEP 10: PANDAS GROUPED ANALYSIS

print("\nPANDAS GROUPED ANALYSIS")

# Group by city and weather
grouped_analysis = merged_df.groupby(
    ["city", "weather"]
).agg(
    mean_delivery_time=("delivery_time_min", "mean"),
    order_count=("order_id", "count"),
    cancellation_rate=("cancelled", "mean")
).reset_index()

print("\nCITY AND WEATHER ANALYSIS:")
print(grouped_analysis.round(3))

# Calculate percentage of orders above 60 minutes by city
city_slow_delivery = merged_df.groupby("city").agg(
    total_orders=("delivery_time_min", "count"),
    orders_above_60=("delivery_time_min", lambda x: (x > 60).sum())
)

city_slow_delivery["percentage_above_60"] = (
    city_slow_delivery["orders_above_60"] /
    city_slow_delivery["total_orders"] * 100
)

print("\nPERCENTAGE OF ORDERS ABOVE 60 MINUTES BY CITY:")
print(city_slow_delivery.round(2))

# STEP 11: NUMPY VERIFICATION

import numpy as np

# Convert columns into NumPy arrays
delivery_times = train_imputed["delivery_time_min"].to_numpy()
cities = train_imputed["city"].to_numpy()

print("\nNUMPY VERIFICATION")

for city in sorted(train_imputed["city"].unique()):

    city_mask = cities == city

    slow_mask = delivery_times > 60

    city_slow_orders = city_mask & slow_mask

    percentage = (
        city_slow_orders.sum() /
        city_mask.sum()
    ) * 100

    pandas_percentage = city_slow_delivery.loc[
        city, "percentage_above_60"
    ]

    print(
        city,
        "NumPy:", round(percentage, 2),
        "Pandas:", round(pandas_percentage, 2)
    )

    assert abs(percentage - pandas_percentage) < 1e-6

print("\nNUMPY AND PANDAS VERIFICATION PASSED!")

# STEP 12: NUMPY CITY-WEATHER MEAN MATRIX

city_list = sorted(train_imputed["city"].unique())

weather_list = ["clear", "heavy_rain", "rain"]

delivery_array = train_imputed["delivery_time_min"].to_numpy()
city_array = train_imputed["city"].to_numpy()
weather_array = train_imputed["weather"].to_numpy()

mean_matrix = np.zeros((5, 3))

for i, city in enumerate(city_list):

    for j, weather in enumerate(weather_list):

        mask = (
            (city_array == city) &
            (weather_array == weather)
        )

        mean_matrix[i, j] = delivery_array[mask].mean()

print("\nNUMPY 5 x 3 MEAN DELIVERY TIME MATRIX")

print("Cities:", city_list)
print("Weather:", weather_list)

print(mean_matrix.round(2))

assert mean_matrix.shape == (5, 3)

print("\nMATRIX SHAPE VERIFICATION PASSED!")

# STEP 13: VERIFY NUMPY MATRIX WITH PANDAS

pandas_matrix = merged_df.pivot_table(
    index="city",
    columns="weather",
    values="delivery_time_min",
    aggfunc="mean"
)

# Arrange rows and columns in the same order
pandas_matrix = pandas_matrix.reindex(
    index=city_list,
    columns=weather_list
)

print("\nPANDAS MEAN DELIVERY TIME MATRIX")
print(pandas_matrix.round(2))

# Compare NumPy and Pandas
assert np.allclose(
    mean_matrix,
    pandas_matrix.to_numpy(),
    atol=1e-6
)

print("\nNUMPY AND PANDAS MATRIX VERIFICATION PASSED!")

# STEP 14: SKEWNESS ANALYSIS

print("\nSKEWNESS ANALYSIS")

# Original skewness
delivery_skew = train_imputed["delivery_time_min"].skew()
order_value_skew = train_imputed["order_value_inr"].skew()

# Log-transformed skewness
delivery_log_skew = np.log1p(
    train_imputed["delivery_time_min"]
).skew()

order_value_log_skew = np.log1p(
    train_imputed["order_value_inr"]
).skew()

print("\nDELIVERY TIME")
print("Original skewness:", round(delivery_skew, 4))
print("Log skewness:", round(delivery_log_skew, 4))

print("\nORDER VALUE")
print("Original skewness:", round(order_value_skew, 4))
print("Log skewness:", round(order_value_log_skew, 4))

# STEP 15: CORRELATION ANALYSIS

print("\nCORRELATION ANALYSIS")

# Select numerical columns
numeric_df = train_imputed.select_dtypes(include="number")

# Calculate correlation matrix
correlation_matrix = numeric_df.corr()

# Get correlations with delivery time
delivery_correlations = correlation_matrix[
    "delivery_time_min"
].drop("delivery_time_min")

# Sort by absolute correlation
top_correlations = delivery_correlations.abs().sort_values(
    ascending=False
).head(3)

# Display actual correlation values
print("\nTOP 3 FEATURES CORRELATED WITH DELIVERY TIME")

for feature in top_correlations.index:
    print(
        feature,
        ":",
        round(delivery_correlations[feature], 4)
    )

# STEP 16: DATA QUALITY REPORT

print("\nDATA QUALITY REPORT")

quality_report = pd.DataFrame({
    "Dimension": [
        "Accuracy",
        "Completeness",
        "Consistency",
        "Timeliness"
    ],
    "Issue identified": [
        "Impossible orders and duplicate records",
        "Missing distance, preparation time, rider load and weather",
        "Inconsistent city names and timestamp formats",
        "Orders outside the required date range"
    ],
    "Cleaning action": [
        "Removed duplicates and impossible orders",
        "Imputed missing values using training statistics",
        "Standardised city names and parsed timestamps",
        "Validated timestamps against the required date range"
    ],
    "Final status": [
        "Validated",
        "No missing values after imputation",
        "Standardised",
        "Date range assertions passed"
    ]
})

print(quality_report.to_string(index=False))    

# SAVE DATA QUALITY REPORT

quality_report.to_csv(
    "reports/data_quality_report.csv",
    index=False
)

print("\nDATA QUALITY REPORT SAVED!")


# STEP 17: NORMALITY TEST

from scipy.stats import shapiro

clear_times = train_imputed.loc[
    train_imputed["weather"] == "clear",
    "delivery_time_min"
]

rain_times = train_imputed.loc[
    train_imputed["weather"] == "rain",
    "delivery_time_min"
]

# Select 500 observations from each group
clear_sample = clear_times.sample(n=500, random_state=42)
rain_sample = rain_times.sample(n=500, random_state=42)

# Perform Shapiro-Wilk tests
clear_stat, clear_p = shapiro(clear_sample)
rain_stat, rain_p = shapiro(rain_sample)

print("\nSHAPIRO-WILK NORMALITY TEST")

print("Clear weather:")
print("Statistic:", clear_stat)
print("P-value:", clear_p)

print("\nRain:")
print("Statistic:", rain_stat)
print("P-value:", rain_p)

if clear_p > 0.05 and rain_p > 0.05:
    print("\nBoth groups: no strong evidence against normality.")
else:
    print("\nAt least one group: evidence against normality.")


# STEP 18: MANN-WHITNEY U TEST

from scipy.stats import mannwhitneyu

# Compare clear-weather and rainy-weather delivery times
u_stat, p_value = mannwhitneyu(
    clear_times,
    rain_times,
    alternative="two-sided"
)

print("\nMANN-WHITNEY U TEST")

print("U statistic:", u_stat)
print("P-value:", p_value)

if p_value < 0.05:
    print(
        "Result: Statistically significant difference "
        "between clear and rainy weather delivery times."
    )
else:
    print(
        "Result: No statistically significant difference "
        "between clear and rainy weather delivery times."
    )

# STEP 19: KRUSKAL-WALLIS CITY COMPARISON

from scipy.stats import kruskal

city_groups = [
    group["delivery_time_min"].to_numpy()
    for city, group in train_imputed.groupby("city")
]

city_names = sorted(train_imputed["city"].unique())

h_stat, p_value = kruskal(*city_groups)

print("\nKRUSKAL-WALLIS TEST: DELIVERY TIME BY CITY")

print("Cities:", city_names)
print("H statistic:", h_stat)
print("P-value:", p_value)

if p_value < 0.05:
    print("Result: At least one city has a different delivery-time distribution.")
else:
    print("Result: No statistically significant difference across cities.")


# STEP 20: CHI-SQUARE TEST

from scipy.stats import chi2_contingency

observed = pd.crosstab(
    train_imputed["payment_mode"],
    train_imputed["cancelled"]
)

chi2_stat, p_value, degrees_freedom, expected = chi2_contingency(
    observed
)

expected_df = pd.DataFrame(
    expected,
    index=observed.index,
    columns=observed.columns
)

print("\nCHI-SQUARE TEST: PAYMENT MODE VS CANCELLATION")

print("\nOBSERVED FREQUENCIES")
print(observed)

print("\nEXPECTED FREQUENCIES")
print(expected_df.round(2))

print("\nChi-square statistic:", chi2_stat)
print("Degrees of freedom:", degrees_freedom)
print("P-value:", p_value)

if p_value < 0.05:
    print("Result: Significant association between payment mode and cancellation.")
else:
    print("Result: No statistically significant association detected.")


# STEP 21: 95% CONFIDENCE INTERVAL

import numpy as np

delivery = train_imputed["delivery_time_min"]

sample_mean = delivery.mean()
sample_std = delivery.std(ddof=1)
sample_size = len(delivery)

margin_error = 1.96 * (
    sample_std / np.sqrt(sample_size)
)

lower_ci = sample_mean - margin_error
upper_ci = sample_mean + margin_error

print("\n95% CONFIDENCE INTERVAL")

print("Sample mean:", sample_mean)
print("Sample standard deviation:", sample_std)
print("Sample size:", sample_size)
print("Margin of error:", margin_error)

print(
    "95% Confidence Interval:",
    (lower_ci, upper_ci)
)
