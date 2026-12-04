
import pandas as pd
import numpy as np

# Step 1: Load the imputed training dataset
train = pd.read_csv("data/train_imputed.csv")

# Step 2: Load restaurant and customer datasets
restaurants = pd.read_csv("data/restaurants.csv")
customers = pd.read_csv("data/customers.csv")

# Step 3: Remove customer city to avoid duplicate city columns
customers = customers.drop(columns=["city"])

# Step 4: Merge orders with restaurants
merged = train.merge(
    restaurants,
    on="restaurant_id",
    how="left",
    indicator="_merge_restaurant"
)

# Step 5: Merge with customers
merged = merged.merge(
    customers,
    on="customer_id",
    how="left",
    indicator="_merge_customer"
)

# Step 6: Verify that all orders matched
assert not (merged["_merge_restaurant"] == "left_only").any()
assert not (merged["_merge_customer"] == "left_only").any()

print("MERGE SUCCESSFUL")
print("Merged dataset shape:", merged.shape)

# Step 7: Calculate delivery time, order count,
# and cancellation rate by city and weather

pandas_table = merged.groupby(
    ["city", "weather"]
).agg(
    mean_delivery_time=("delivery_time_min", "mean"),
    order_count=("order_id", "count"),
    cancellation_rate=("cancelled", "mean")
).reset_index()

print("\nPANDAS CITY-WEATHER TABLE")
print(pandas_table)

# Step 8: Percentage of orders taking more than 60 minutes
pandas_city_pct = (
    merged.groupby("city")["delivery_time_min"]
    .apply(lambda x: (x > 60).mean() * 100)
)

print("\nPERCENTAGE OF ORDERS ABOVE 60 MINUTES")
print(pandas_city_pct)

# Step 9: NumPy exercise
delivery = merged["delivery_time_min"].to_numpy()
city_array = merged["city"].to_numpy()
weather_array = merged["weather"].to_numpy()

cities = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
weathers = ["clear", "rain", "heavy_rain"]

# Calculate percentage above 60 minutes using NumPy
numpy_city_pct = {}

for city in cities:
    mask = city_array == city
    numpy_city_pct[city] = np.mean(delivery[mask] > 60) * 100

# Calculate 5 x 3 mean delivery time matrix
numpy_matrix = np.zeros((5, 3))

for i, city in enumerate(cities):
    for j, weather in enumerate(weathers):
        mask = (city_array == city) & (weather_array == weather)
        numpy_matrix[i, j] = np.mean(delivery[mask])

# Step 10: Compare NumPy and Pandas results
pandas_pct_array = pandas_city_pct.reindex(cities).to_numpy()
numpy_pct_array = np.array([numpy_city_pct[c] for c in cities])

max_pct_diff = np.max(np.abs(
    pandas_pct_array - numpy_pct_array
))

pandas_matrix = pandas_table.pivot(
    index="city",
    columns="weather",
    values="mean_delivery_time"
).reindex(index=cities, columns=weathers).to_numpy()

max_matrix_diff = np.max(np.abs(
    pandas_matrix - numpy_matrix
))

print("\nNUMPY CITY PERCENTAGES")
print(numpy_city_pct)

print("\nNUMPY 5 X 3 MATRIX")
print(numpy_matrix)

print("\nMaximum percentage difference:", max_pct_diff)
print("Maximum matrix difference:", max_matrix_diff)

assert max_pct_diff < 1e-6
assert max_matrix_diff < 1e-6

print("\nALL NUMPY AND PANDAS CHECKS PASSED")
