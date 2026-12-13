
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances
from sklearn.decomposition import PCA


# Project root setup
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

# File paths
DATA_PATH = PROJECT_ROOT / "data" / "customers.csv"
REPORT_PATH = PROJECT_ROOT / "reports" / "partC_customer_intelligence.md"

# Required behavioural features
FEATURES = [
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share"
]

RANDOM_STATE = 42

print("PROJECT ROOT:", PROJECT_ROOT)
print("CUSTOMER DATA:", DATA_PATH)

# ============================================================
# TASK 1 — LOAD AND VALIDATE CUSTOMER DATA
# ============================================================

customers = pd.read_csv(DATA_PATH)

print("\nCUSTOMER DATA LOADED")
print("Shape:", customers.shape)
print("\nColumns:")
print(customers.columns.tolist())

print("\nFirst 5 rows:")
print(customers.head())

print("\nMissing values:")
print(customers[FEATURES].isnull().sum())

print("\nFeature summary:")
print(customers[FEATURES].describe())

# ============================================================
# TASK 1 — STANDARDIZE FEATURES AND EVALUATE KMEANS
# ============================================================

# Select the four required customer behavior features
X = customers[FEATURES].copy()

# Standardize features so each contributes on a comparable scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\nFEATURE STANDARDIZATION COMPLETE")
print("Standardized shape:", X_scaled.shape)
print("Feature means:", X_scaled.mean(axis=0).round(6))
print("Feature standard deviations:", X_scaled.std(axis=0).round(6))


# Calculate Dunn Index
def calculate_dunn_index(data, labels):
    distances = pairwise_distances(data)

    unique_clusters = np.unique(labels)

    # Maximum distance between points belonging to the same cluster
    max_intra_cluster_distance = 0.0

    for cluster in unique_clusters:
        cluster_points = np.where(labels == cluster)[0]

        if len(cluster_points) > 1:
            intra_distances = distances[
                np.ix_(cluster_points, cluster_points)
            ]

            max_distance = intra_distances.max()

            max_intra_cluster_distance = max(
                max_intra_cluster_distance,
                max_distance
            )

    # Minimum distance between points from different clusters
    min_inter_cluster_distance = np.inf

    for i in range(len(unique_clusters)):
        for j in range(i + 1, len(unique_clusters)):

            cluster_i = np.where(labels == unique_clusters[i])[0]
            cluster_j = np.where(labels == unique_clusters[j])[0]

            inter_distances = distances[
                np.ix_(cluster_i, cluster_j)
            ]

            min_distance = inter_distances.min()

            min_inter_cluster_distance = min(
                min_inter_cluster_distance,
                min_distance
            )

    if max_intra_cluster_distance == 0:
        return np.inf

    return (
        min_inter_cluster_distance
        / max_intra_cluster_distance
    )


# Evaluate K from 2 through 7
kmeans_results = []

for k in range(2, 8):

    model = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    labels = model.fit_predict(X_scaled)

    wcss = model.inertia_
    dunn_index = calculate_dunn_index(X_scaled, labels)

    kmeans_results.append({
        "K": k,
        "WCSS": wcss,
        "Dunn_Index": dunn_index
    })

    print(
        f"K={k} | "
        f"WCSS={wcss:.4f} | "
        f"Dunn Index={dunn_index:.6f}"
    )

kmeans_table = pd.DataFrame(kmeans_results)

print("\nKMEANS EVALUATION TABLE")
print(kmeans_table.to_string(index=False))

# ============================================================
# TASK 1 — FINAL CUSTOMER SEGMENTATION (K=3)
# ============================================================

FINAL_K = 3

final_kmeans = KMeans(
    n_clusters=FINAL_K,
    n_init=10,
    random_state=42
)

customers["cluster"] = final_kmeans.fit_predict(X_scaled)

# Cluster sizes
cluster_sizes = (
    customers["cluster"]
    .value_counts()
    .sort_index()
    .rename("customer_count")
)

print("\nFINAL CLUSTER SIZES")
print(cluster_sizes)

# Mean of original, unscaled customer features
cluster_profiles = (
    customers.groupby("cluster")[FEATURES]
    .mean()
    .round(3)
)

print("\nCLUSTER FEATURE PROFILES (ORIGINAL SCALE)")
print(cluster_profiles)

# Customer percentages per cluster
cluster_percentages = (
    customers["cluster"]
    .value_counts(normalize=True)
    .sort_index()
    .mul(100)
    .round(2)
)

print("\nCLUSTER PERCENTAGES")
print(cluster_percentages)

# ============================================================
# TASK 2 — PCA ANALYSIS
# ============================================================


# Fit PCA on the four standardized customer behavior features
pca = PCA()
X_pca = pca.fit_transform(X_scaled)

explained_variance = pca.explained_variance_ratio_
cumulative_variance = np.cumsum(explained_variance)

print("\nPCA EXPLAINED VARIANCE")
for i, ratio in enumerate(explained_variance, start=1):
    print(
        f"PC{i}: Explained variance={ratio:.6f} | "
        f"Cumulative={cumulative_variance[i - 1]:.6f}"
    )

# Number of components needed to explain at least 95% variance
components_95 = np.argmax(cumulative_variance >= 0.95) + 1

print("\nCOMPONENTS NEEDED FOR 95% VARIANCE:", components_95)

# Two-dimensional PCA for cluster centroid visualization
pca_2d = PCA(n_components=2)
X_pca_2d = pca_2d.fit_transform(X_scaled)

pca_customers = pd.DataFrame(
    X_pca_2d,
    columns=["PC1", "PC2"]
)

pca_customers["cluster"] = customers["cluster"].values

pca_centroids = (
    pca_customers.groupby("cluster")[["PC1", "PC2"]]
    .mean()
    .round(6)
)

print("\n2D PCA CLUSTER CENTROIDS")
print(pca_centroids)

print("\n2D PCA EXPLAINED VARIANCE")
print(pca_2d.explained_variance_ratio_)

# ============================================================
# TASK 3 — INSPECT ANOMALY DATA
# ============================================================

ORDERS_PATH = PROJECT_ROOT / "data" / "orders.csv"
TRUTH_PATH = PROJECT_ROOT / "data" / "anomaly_truth.csv"

orders = pd.read_csv(ORDERS_PATH)
anomaly_truth = pd.read_csv(TRUTH_PATH)

print("\nORDERS SHAPE:", orders.shape)
print("ORDERS COLUMNS:")
print(orders.columns.tolist())

print("\nANOMALY TRUTH SHAPE:", anomaly_truth.shape)
print("ANOMALY TRUTH COLUMNS:")
print(anomaly_truth.columns.tolist())

print("\nANOMALY TRUTH FIRST 5 ROWS:")
print(anomaly_truth.head())

print("\nORDERS FIRST 5 ROWS:")
print(orders.head())

# ============================================================
# TASK 3 — CLEAN ORDERS FOR ANOMALY DETECTION
# ============================================================

# Keep original order IDs for ground-truth matching
orders_clean = orders.copy()

# Convert order value from string to numeric
orders_clean["order_value_inr"] = pd.to_numeric(
    orders_clean["order_value_inr"],
    errors="coerce"
)

# Required anomaly detection features
ANOMALY_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load"
]

# Median-impute numeric feature columns
for column in ANOMALY_FEATURES:
    median_value = orders_clean[column].median()

    orders_clean[column] = orders_clean[column].fillna(
        median_value
    )

# Ground-truth anomaly label
truth_ids = set(anomaly_truth["order_id"])

orders_clean["actual_anomaly"] = (
    orders_clean["order_id"].isin(truth_ids).astype(int)
)

print("\nCLEANED ORDERS SHAPE:", orders_clean.shape)

print("\nMISSING VALUES AFTER IMPUTATION")
print(orders_clean[ANOMALY_FEATURES].isnull().sum())

print("\nORDER VALUE SKEWNESS")
print(orders_clean["order_value_inr"].skew())

print("\nGROUND-TRUTH ANOMALIES")
print(orders_clean["actual_anomaly"].sum())

print("\nCLEANED FEATURE SUMMARY")
print(orders_clean[ANOMALY_FEATURES].describe())

# ============================================================
# TASK 3 — VERIFY ANOMALY GROUND TRUTH
# ============================================================

print("\nGROUND TRUTH VALIDATION")

print("Truth file rows:", len(anomaly_truth))
print("Unique truth order IDs:", anomaly_truth["order_id"].nunique())

print(
    "Duplicate truth IDs:",
    anomaly_truth["order_id"].duplicated().sum()
)

print(
    "Duplicate order IDs in orders:",
    orders_clean["order_id"].duplicated().sum()
)

truth_ids = set(anomaly_truth["order_id"])

matched_rows = orders_clean[
    orders_clean["order_id"].isin(truth_ids)
]

matched_unique_ids = matched_rows["order_id"].nunique()

missing_truth_ids = truth_ids - set(orders_clean["order_id"])

print("Matched anomaly rows:", len(matched_rows))
print("Matched unique anomaly IDs:", matched_unique_ids)
print("Truth IDs absent from orders:", len(missing_truth_ids))

print("\nDUPLICATED ORDER IDs:")
print(
    orders_clean.loc[
        orders_clean["order_id"].duplicated(keep=False),
        "order_id"
    ].value_counts()
)

# ============================================================
# TASK 3 — DEDUPLICATE ORDERS FOR ANOMALY EVALUATION
# ============================================================

orders_clean = orders_clean.drop_duplicates(
    subset="order_id",
    keep="first"
).copy()

orders_clean["actual_anomaly"] = (
    orders_clean["order_id"].isin(truth_ids).astype(int)
)

print("\nDEDUPLICATED ORDERS")
print("Rows:", len(orders_clean))
print("Unique order IDs:", orders_clean["order_id"].nunique())
print("Actual anomalies:", orders_clean["actual_anomaly"].sum())

assert orders_clean["order_id"].is_unique
assert orders_clean["actual_anomaly"].sum() == 120

print("\nGROUND TRUTH VALIDATION PASSED")

# ============================================================
# TASK 3 — ANOMALY DETECTION METHODS
# ============================================================

from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score, f1_score

y_true = orders_clean["actual_anomaly"].values


# ------------------------------------------------------------
# METHOD 1 — Z-SCORE ON ORDER VALUE
# ------------------------------------------------------------

order_value_mean = orders_clean["order_value_inr"].mean()
order_value_std = orders_clean["order_value_inr"].std()

z_scores = (
    orders_clean["order_value_inr"] - order_value_mean
) / order_value_std

orders_clean["zscore_anomaly"] = (
    z_scores.abs() > 3
).astype(int)


# ------------------------------------------------------------
# METHOD 2 — IQR RULE ON ORDER VALUE
# ------------------------------------------------------------

q1 = orders_clean["order_value_inr"].quantile(0.25)
q3 = orders_clean["order_value_inr"].quantile(0.75)

iqr = q3 - q1

lower_bound = q1 - 1.5 * iqr
upper_bound = q3 + 1.5 * iqr

orders_clean["iqr_anomaly"] = (
    (orders_clean["order_value_inr"] < lower_bound)
    | (orders_clean["order_value_inr"] > upper_bound)
).astype(int)


# ------------------------------------------------------------
# METHOD 3 — ISOLATION FOREST
# ------------------------------------------------------------

isolation_features = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load"
]

isolation_forest = IsolationForest(
    contamination=0.01,
    random_state=42
)

isolation_predictions = isolation_forest.fit_predict(
    orders_clean[isolation_features]
)

# Isolation Forest: -1 means anomaly, +1 means normal
orders_clean["iforest_anomaly"] = (
    isolation_predictions == -1
).astype(int)


# ------------------------------------------------------------
# EVALUATION FUNCTION
# ------------------------------------------------------------

def evaluate_anomaly_method(method_name, predictions):

    tp = int(((predictions == 1) & (y_true == 1)).sum())

    precision = precision_score(
        y_true,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        predictions,
        zero_division=0
    )

    return {
        "Method": method_name,
        "Flagged": int(predictions.sum()),
        "TP": tp,
        "Precision": precision,
        "Recall": recall,
        "F1": f1
    }


# ------------------------------------------------------------
# COMPARISON TABLE
# ------------------------------------------------------------

anomaly_results = []

anomaly_results.append(
    evaluate_anomaly_method(
        "Z-Score",
        orders_clean["zscore_anomaly"].values
    )
)

anomaly_results.append(
    evaluate_anomaly_method(
        "IQR",
        orders_clean["iqr_anomaly"].values
    )
)

anomaly_results.append(
    evaluate_anomaly_method(
        "Isolation Forest 0.01",
        orders_clean["iforest_anomaly"].values
    )
)

anomaly_table = pd.DataFrame(anomaly_results)

print("\nANOMALY DETECTION COMPARISON")
print(
    anomaly_table.to_string(
        index=False,
        formatters={
            "Precision": "{:.4f}".format,
            "Recall": "{:.4f}".format,
            "F1": "{:.4f}".format
        }
    )
)

# ============================================================
# TASK 4 — ISOLATION FOREST CONTAMINATION SENSITIVITY
# ============================================================

contamination_values = [0.005, 0.01, 0.02]

sensitivity_results = []

for contamination in contamination_values:

    model = IsolationForest(
        contamination=contamination,
        random_state=42
    )

    predictions = model.fit_predict(
        orders_clean[isolation_features]
    )

    anomaly_predictions = (predictions == -1).astype(int)

    result = evaluate_anomaly_method(
        f"Isolation Forest {contamination}",
        anomaly_predictions
    )

    result["Contamination"] = contamination

    sensitivity_results.append(result)


sensitivity_table = pd.DataFrame(sensitivity_results)

print("\nISOLATION FOREST SENSITIVITY TABLE")

print(
    sensitivity_table[
        [
            "Contamination",
            "Flagged",
            "TP",
            "Precision",
            "Recall",
            "F1"
        ]
    ].to_string(
        index=False,
        formatters={
            "Precision": "{:.4f}".format,
            "Recall": "{:.4f}".format,
            "F1": "{:.4f}".format
        }
    )
)

# ============================================================
# TASK 5 — INSPECT COLLABORATIVE FILTERING DATA
# ============================================================

INTERACTIONS_PATH = PROJECT_ROOT / "data" / "interactions.csv"

interactions = pd.read_csv(INTERACTIONS_PATH)

print("\nINTERACTIONS DATA")
print("Shape:", interactions.shape)

print("\nColumns:")
print(interactions.columns.tolist())

print("\nFirst 10 rows:")
print(interactions.head(10))

print("\nData types:")
print(interactions.dtypes)

print("\nMissing values:")
print(interactions.isnull().sum())

print("\nUnique users:", interactions.iloc[:, 0].nunique())
print("Unique restaurants:", interactions.iloc[:, 1].nunique())

print("\nRating summary:")
print(interactions.iloc[:, 2].describe())

print("\nDuplicate user-restaurant pairs:")
print(interactions.duplicated(
    subset=interactions.columns[:2].tolist()
).sum())

# ============================================================
# TASK 5 — TRAIN/TEST SPLIT AND MATRIX SPARSITY
# ============================================================

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

# Reproducible 80/20 rating split
train_interactions, test_interactions = train_test_split(
    interactions,
    test_size=0.20,
    random_state=42
)

# Matrix dimensions based on all known user and restaurant IDs
n_users = interactions["user_id"].nunique()
n_restaurants = interactions["restaurant_id"].nunique()

total_possible_ratings = n_users * n_restaurants
observed_ratings = len(interactions)

sparsity = 1 - (
    observed_ratings / total_possible_ratings
)

print("\nCOLLABORATIVE FILTERING SPLIT")
print("Total ratings:", len(interactions))
print("Training ratings:", len(train_interactions))
print("Test ratings:", len(test_interactions))

print("\nRATING MATRIX")
print("Users:", n_users)
print("Restaurants:", n_restaurants)
print("Possible user-restaurant ratings:", total_possible_ratings)
print("Observed ratings:", observed_ratings)
print("Matrix sparsity:", f"{sparsity:.4%}")

print("\nTRAINING GLOBAL MEAN RATING")
global_mean = train_interactions["rating"].mean()
print(f"{global_mean:.6f}")

assert len(train_interactions) + len(test_interactions) == len(interactions)

# ============================================================
# TASK 5 — ITEM-BASED COLLABORATIVE FILTERING
# ============================================================

from sklearn.metrics.pairwise import cosine_similarity

# Create training-only user-restaurant rating matrix
train_matrix = train_interactions.pivot(
    index="user_id",
    columns="restaurant_id",
    values="rating"
)

# User means computed using training ratings only
user_means = train_matrix.mean(axis=1)

# Mean-center each user's ratings
centered_matrix = train_matrix.sub(
    user_means,
    axis=0
).fillna(0)

# Item-item cosine similarity
item_similarity = cosine_similarity(
    centered_matrix.T
)

item_similarity_df = pd.DataFrame(
    item_similarity,
    index=train_matrix.columns,
    columns=train_matrix.columns
)

print("\nITEM SIMILARITY MATRIX")
print("Shape:", item_similarity_df.shape)

print("\nTRAINING USER MEAN SUMMARY")
print(user_means.describe())


# ------------------------------------------------------------
# PREDICTION FUNCTION
# ------------------------------------------------------------

def predict_item_based(user_id, restaurant_id):

    # If user has no training ratings, use global mean
    if user_id not in train_matrix.index:
        return global_mean

    # If target restaurant was absent from training matrix
    if restaurant_id not in item_similarity_df.columns:
        return global_mean

    user_ratings = train_matrix.loc[user_id].dropna()

    # If user has no training ratings
    if len(user_ratings) == 0:
        return global_mean

    user_mean = user_means.loc[user_id]

    # Get similarities between target and restaurants rated by user
    similarities = item_similarity_df.loc[
        restaurant_id,
        user_ratings.index
    ]

    # Keep only positive similarities
    neighbors = similarities[similarities > 0]

    if len(neighbors) == 0:
        return user_mean

    # Sort by similarity descending, restaurant ID ascending
    neighbors = (
        neighbors.rename("similarity")
        .reset_index()
        .sort_values(
            ["similarity", "restaurant_id"],
            ascending=[False, True]
        )
        .head(10)
    )

    neighbor_ids = neighbors["restaurant_id"].tolist()

    neighbor_similarities = neighbors["similarity"].values

    neighbor_ratings = user_ratings[
        neighbor_ids
    ].values

    # Mean-centered neighbor ratings
    centered_ratings = neighbor_ratings - user_mean

    prediction = user_mean + (
        np.sum(
            neighbor_similarities * centered_ratings
        )
        / np.sum(np.abs(neighbor_similarities))
    )

    return prediction


print("\nITEM-BASED MODEL BUILT SUCCESSFULLY")


# TASK 6 — EVALUATE COLLABORATIVE FILTERING

from sklearn.metrics import mean_squared_error

# Actual test ratings
y_true = test_interactions["rating"].values

# Global-mean baseline predictions
baseline_predictions = np.full(
    len(test_interactions),
    global_mean
)

# Item-based collaborative filtering predictions
item_predictions = []

for row in test_interactions.itertuples(index=False):
    prediction = predict_item_based(
        row.user_id,
        row.restaurant_id
    )
    item_predictions.append(prediction)

item_predictions = np.array(item_predictions)

# Calculate RMSE
baseline_rmse = np.sqrt(
    mean_squared_error(y_true, baseline_predictions)
)

item_rmse = np.sqrt(
    mean_squared_error(y_true, item_predictions)
)

print("\nCOLLABORATIVE FILTERING EVALUATION")
print("Test rows:", len(test_interactions))
print(f"Global Mean Baseline RMSE: {baseline_rmse:.4f}")
print(f"Item-Based CF RMSE:        {item_rmse:.4f}")

if item_rmse < baseline_rmse:
    print("RESULT: Item-Based CF outperforms the baseline.")
else:
    print("RESULT: Item-Based CF does not outperform the baseline.")

print("\nTASK 6 COMPLETED")


# TASK 7 — FINAL MODEL AND TOP-5 RECOMMENDATIONS

# Refit the recommendation model using ALL interactions
full_matrix = interactions.pivot(
    index="user_id",
    columns="restaurant_id",
    values="rating"
)

full_user_means = full_matrix.mean(axis=1)

full_centered_matrix = full_matrix.sub(
    full_user_means,
    axis=0
).fillna(0)

full_item_similarity = cosine_similarity(
    full_centered_matrix.T
)

full_item_similarity_df = pd.DataFrame(
    full_item_similarity,
    index=full_matrix.columns,
    columns=full_matrix.columns
)

full_global_mean = interactions["rating"].mean()

# Predict ratings for restaurants a user has not rated
def predict_full_model(user_id, restaurant_id):

    if user_id not in full_matrix.index:
        return full_global_mean

    if restaurant_id not in full_item_similarity_df.columns:
        return full_global_mean

    user_ratings = full_matrix.loc[user_id].dropna()

    if len(user_ratings) == 0:
        return full_global_mean

    user_mean = full_user_means.loc[user_id]

    similarities = full_item_similarity_df.loc[
        restaurant_id,
        user_ratings.index
    ]

    neighbors = similarities[similarities > 0]

    if len(neighbors) == 0:
        return user_mean

    neighbors = (
        neighbors.rename("similarity")
        .reset_index()
        .sort_values(
            ["similarity", "restaurant_id"],
            ascending=[False, True]
        )
        .head(10)
    )

    neighbor_ids = neighbors["restaurant_id"].tolist()
    neighbor_similarities = neighbors["similarity"].values
    neighbor_ratings = user_ratings[neighbor_ids].values

    centered_ratings = neighbor_ratings - user_mean

    prediction = user_mean + (
        np.sum(neighbor_similarities * centered_ratings)
        / np.sum(np.abs(neighbor_similarities))
    )

    return prediction


# Generate top-5 recommendations
all_restaurants = interactions["restaurant_id"].unique()

print("\nTOP-5 RESTAURANT RECOMMENDATIONS")

for user_id in [1, 2, 3]:

    already_rated = set(
        full_matrix.loc[user_id].dropna().index
    )

    candidate_restaurants = [
        restaurant_id
        for restaurant_id in all_restaurants
        if restaurant_id not in already_rated
    ]

    recommendations = []

    for restaurant_id in candidate_restaurants:

        predicted_rating = predict_full_model(
            user_id,
            restaurant_id
        )

        recommendations.append(
            (restaurant_id, predicted_rating)
        )

    recommendations = sorted(
        recommendations,
        key=lambda x: (-round(x[1], 6), x[0])
    )[:5]

    print(f"\nUser {user_id}")

    for rank, (restaurant_id, predicted_rating) in enumerate(
        recommendations,
        start=1
    ):
        print(
            f"{rank}. Restaurant {restaurant_id} "
            f"| Predicted Rating: {predicted_rating:.4f}"
        )

print("\nTASK 7 COMPLETED")


# TASK 8 — GENERATE PART C FINAL REPORT

REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

report_text = """
# Part C — Customer Intelligence

## 1. Customer Segmentation

### Dataset and Features

Customer behavior was analyzed using four features:

- `monthly_orders`
- `avg_order_value_inr`
- `promo_share`
- `late_night_share`

The features were standardized before KMeans clustering to prevent variables
with larger numerical scales from dominating the distance calculations.

KMeans models with K values from 2 through 7 were evaluated using Within-Cluster
Sum of Squares (WCSS) and the Dunn Index.

### K Selection

| K | WCSS | Dunn Index |
|---|---:|---:|
| 2 | 3587.0425 | 0.174048 |
| 3 | 900.6426 | 0.334182 |
| 4 | 811.7905 | 0.010842 |
| 5 | 741.7513 | 0.013770 |
| 6 | 702.1487 | 0.028165 |
| 7 | 667.2131 | 0.028165 |

K=3 was selected because the WCSS reduction shows a substantial elbow at K=3,
and K=3 also achieved the highest Dunn Index among the evaluated models.

### Final Cluster Profiles

| Cluster | Customers | Share | Monthly Orders | Avg Order Value (₹) | Promo Share | Late-Night Share | Segment |
|---|---:|---:|---:|---:|---:|---:|---|
| 0 | 338 | 18.78% | 5.076 | 647.268 | 0.150 | 0.402 | Premium Late-Night Customers |
| 1 | 842 | 46.78% | 3.063 | 280.618 | 0.101 | 0.054 | Low-Frequency Value Customers |
| 2 | 620 | 34.44% | 9.008 | 421.314 | 0.451 | 0.097 | Frequent Promo-Responsive Customers |

### Business Actions

- **Premium Late-Night Customers:** Improve premium menu availability and late-night delivery experience.
- **Low-Frequency Value Customers:** Offer value combos and targeted repeat-order campaigns.
- **Frequent Promo-Responsive Customers:** Provide personalized promotions and loyalty incentives while monitoring discount costs.

These profiles describe behavioral groupings and should not be interpreted as fixed customer identities.

## 2. PCA Dimensionality Reduction

PCA was applied to the standardized customer features.

| Component | Explained Variance |
|---|---:|
| PC1 | 53.4105% |
| PC2 | 40.4574% |
| PC3 | 3.3699% |
| PC4 | 2.7622% |

The first two components explain 93.87% of total variance.
Three components explain 97.24%, exceeding the 95% target.

### Cluster Centroids in the First Two PCs

| Cluster | PC1 | PC2 |
|---|---:|---:|
| 0 | 1.433960 | 2.230463 |
| 1 | -1.510578 | 0.039807 |
| 2 | 1.269723 | -1.270023 |

### PCA Limitations

PCA is a linear dimensionality-reduction method. It may fail to preserve nonlinear
relationships in customer behavior. A two-dimensional projection retains about
93.87% of the variance but omits some information and can distort distances or
make clusters appear closer or more separated than they are in the full feature
space. Clustering was therefore performed on the standardized original features,
not on the two-dimensional PCA projection.

## 3. Order Anomaly Detection

### Dataset and Preparation

The raw orders dataset contained 12,400 rows and 16 columns.
There were 400 duplicate order IDs, so duplicate IDs were removed using
`drop_duplicates(subset="order_id", keep="first")`, resulting in 12,000 unique orders.

The anomaly truth dataset contained 120 unique labeled order IDs.
After deduplication, 120 orders were labeled as anomalies.

The `order_value_inr` column was stored as text and converted to numeric.
The anomaly models used:

- items
- order_value_inr
- distance_km
- prep_time_min
- rider_load

Missing numeric values were median-imputed.

Order value showed strong right skew, with skewness of 11.1583.

### Model Comparison

| Method | Flagged | True Positives | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Z-Score on order value (|z| > 3) | 106 | 106 | 1.0000 | 0.8833 | 0.9381 |
| IQR on order value | 205 | 106 | 0.5171 | 0.8833 | 0.6523 |
| Isolation Forest (0.01) | 120 | 106 | 0.8833 | 0.8833 | 0.8833 |

### Isolation Forest Contamination Sensitivity

| Contamination | Flagged | True Positives | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| 0.005 | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| 0.010 | 120 | 106 | 0.8833 | 0.8833 | 0.8833 |
| 0.020 | 240 | 110 | 0.4583 | 0.9167 | 0.6111 |

### Deployment Recommendation (under 120 words)

The Z-score rule achieved the highest F1 score on this labeled dataset, but it
uses only order value and should not be treated as a universal fraud or anomaly
detector. The order-value distribution is strongly right-skewed (skewness 11.16),
so mean and standard deviation can be distorted by extreme observations and may
mask anomalies or produce unstable thresholds. IQR is more robust to skew but
flagged many false positives in this evaluation. Isolation Forest at 1%
contamination provides a multivariate alternative with balanced precision and
recall. Before production deployment, validate against new labeled orders,
monitor false positives, and review flagged orders with human oversight.

## 4. Collaborative Filtering

### Dataset

The interaction dataset contained 19,694 user-restaurant ratings:

- Users: 2,996
- Restaurants: 80
- Rating scale: 1 to 5
- Missing user-restaurant rating combinations: 91.7832% sparsity

An 80/20 train-test split was created using `random_state=42`.

The item-based collaborative filtering model used mean-centered user ratings,
cosine similarity between restaurants, and up to 10 positive-similarity
neighbor restaurants for prediction.

### Test Evaluation

| Model | Test RMSE |
|---|---:|
| Global-Mean Baseline | 1.1751 |
| Item-Based Collaborative Filtering | 1.0055 |

Item-based collaborative filtering reduced test RMSE by approximately 14.4%
compared with the global-mean baseline.

### Top-5 Restaurant Recommendations

#### User 1

| Rank | Restaurant | Predicted Rating |
|---|---:|---:|
| 1 | 71 | 2.4691 |
| 2 | 58 | 2.3439 |
| 3 | 56 | 2.2886 |
| 4 | 46 | 2.2824 |
| 5 | 6 | 2.2787 |

#### User 2

| Rank | Restaurant | Predicted Rating |
|---|---:|---:|
| 1 | 42 | 4.7815 |
| 2 | 68 | 4.7236 |
| 3 | 10 | 4.6988 |
| 4 | 8 | 4.6801 |
| 5 | 59 | 4.6446 |

#### User 3

| Rank | Restaurant | Predicted Rating |
|---|---:|---:|
| 1 | 1 | 4.0000 |
| 2 | 11 | 4.0000 |
| 3 | 12 | 4.0000 |
| 4 | 13 | 4.0000 |
| 5 | 14 | 4.0000 |

Recommendations exclude restaurants already rated by each user and are sorted
by predicted rating, with restaurant ID used as a tie-breaker.

### Limitations

The interaction matrix is highly sparse, so many user-restaurant combinations
have no direct rating evidence. New users and new restaurants face cold-start
limitations. Predictions are estimates of preference, not guarantees of
satisfaction. A production recommender should monitor recommendation quality
and combine collaborative filtering with popularity, restaurant metadata,
and contextual signals.

## 5. Conclusion

Part C developed customer behavior segments, used PCA to assess dimensionality
reduction, compared order anomaly detection methods against labeled data, and
evaluated item-based collaborative filtering against a global-mean baseline.

The results demonstrate useful customer profiles, a high-performing order-value
anomaly rule on the available labels, and improved rating prediction from
collaborative filtering. Further validation is required before production use.
"""

REPORT_PATH.write_text(report_text, encoding="utf-8")

print("\nPART C REPORT CREATED")
print("Path:", REPORT_PATH)
print("File exists:", REPORT_PATH.exists())
print("Report size:", REPORT_PATH.stat().st_size, "bytes")

print("\nTASK 8 COMPLETED")
