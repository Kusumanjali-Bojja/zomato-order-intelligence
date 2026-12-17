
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


# Use cleaned Part A datasets as required by the capstone
TRAIN_PATH = PROJECT_ROOT / "data" / "train.csv"
TEST_PATH = PROJECT_ROOT / "data" / "test.csv"
TRUTH_PATH = PROJECT_ROOT / "data" / "anomaly_truth.csv"

train_orders = pd.read_csv(TRAIN_PATH)
test_orders = pd.read_csv(TEST_PATH)
anomaly_truth = pd.read_csv(TRUTH_PATH)

# Combine cleaned training and test orders
orders_clean = pd.concat(
    [train_orders, test_orders],
    ignore_index=True
)

assert len(orders_clean) == 11960
assert orders_clean["order_id"].is_unique
assert not (
    set(train_orders["order_id"])
    & set(test_orders["order_id"])
)
assert (orders_clean["items"] > 0).all()
assert not (orders_clean["distance_km"] < 0).any()

ANOMALY_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load"
]

# Median imputation on the combined cleaned dataset
orders_clean[ANOMALY_FEATURES] = (
    orders_clean[ANOMALY_FEATURES]
    .apply(pd.to_numeric, errors="coerce")
)

missing_before = (
    orders_clean[ANOMALY_FEATURES].isna().sum()
)

anomaly_medians = (
    orders_clean[ANOMALY_FEATURES].median()
)

orders_clean[ANOMALY_FEATURES] = (
    orders_clean[ANOMALY_FEATURES]
    .fillna(anomaly_medians)
)

assert not (
    orders_clean[ANOMALY_FEATURES]
    .isna().any().any()
)

# Ground truth is used only for evaluation
truth_ids = set(anomaly_truth["order_id"])

orders_clean["actual_anomaly"] = (
    orders_clean["order_id"]
    .isin(truth_ids)
    .astype(int)
)

matched_truth_count = int(
    orders_clean["actual_anomaly"].sum()
)

missing_truth_ids = (
    truth_ids - set(orders_clean["order_id"])
)

assert len(truth_ids) == 120
assert matched_truth_count == 120
assert not missing_truth_ids

# Skewness evidence
partA_skewness = train_orders["order_value_inr"].skew()

combined_skewness = (
    orders_clean["order_value_inr"].skew()
)

print("\nCLEANED ANOMALY DATASET")
print("Training rows:", len(train_orders))
print("Test rows:", len(test_orders))
print("Combined rows:", len(orders_clean))
print("Ground-truth anomalies:", matched_truth_count)

print("\nMISSING VALUES BEFORE IMPUTATION")
print(missing_before)

print("\nIMPUTATION MEDIANS")
print(anomaly_medians)

print("\nMISSING VALUES AFTER IMPUTATION")
print(orders_clean[ANOMALY_FEATURES].isna().sum())

print("\nORDER VALUE SKEWNESS")
print(f"Part A training: {partA_skewness:.4f}")
print(f"Combined cleaned: {combined_skewness:.4f}")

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
        return float(user_means.loc[user_id])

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
        return float(full_user_means.loc[user_id])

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



# ============================================================
# GENERATE PART C FINAL REPORT
# ============================================================

REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

# Customer segment names and business actions
segment_names = {
    0: "Premium Late-Night Customers",
    1: "Low-Frequency Value Customers",
    2: "Frequent Promo-Responsive Customers"
}

segment_actions = {
    0: "Improve premium menu availability and late-night delivery.",
    1: "Offer value combos and targeted repeat-order campaigns.",
    2: "Provide loyalty incentives while monitoring discount costs."
}

# Verify that business names match the observed profiles
assert cluster_profiles["late_night_share"].idxmax() == 0
assert cluster_profiles["monthly_orders"].idxmin() == 1
assert cluster_profiles["promo_share"].idxmax() == 2

# K-Means results
k_table = kmeans_table.to_markdown(
    index=False,
    floatfmt=(".0f", ".4f", ".6f")
)

assert FINAL_K == 3
assert int(
    kmeans_table.loc[
        kmeans_table["Dunn_Index"].idxmax(), "K"
    ]
) == FINAL_K

# Cluster profile table
profile_table = cluster_profiles.copy()

profile_table.insert(
    0, "Customers", cluster_sizes
)

profile_table.insert(
    1, "Share (%)", cluster_percentages
)

profile_table["Segment"] = [
    segment_names[int(cluster)]
    for cluster in profile_table.index
]

profile_table.index.name = "Cluster"

profile_md = profile_table.to_markdown(
    floatfmt=".3f"
)

actions_md = "\n".join(
    f"- **{segment_names[k]}:** {segment_actions[k]}"
    for k in sorted(segment_names)
)

# PCA results
pca_table = pd.DataFrame({
    "Component": [
        f"PC{i}"
        for i in range(1, len(explained_variance) + 1)
    ],
    "Explained Variance (%)": explained_variance * 100,
    "Cumulative Variance (%)": cumulative_variance * 100
})

pca_md = pca_table.to_markdown(
    index=False,
    floatfmt=".4f"
)

centroids_md = pca_centroids.to_markdown(
    floatfmt=".6f"
)

# Anomaly detection results
anomaly_md = anomaly_table.to_markdown(
    index=False,
    floatfmt=".4f"
)

sensitivity_md = sensitivity_table[
    [
        "Contamination",
        "Flagged",
        "TP",
        "Precision",
        "Recall",
        "F1"
    ]
].to_markdown(
    index=False,
    floatfmt=(".3f", ".0f", ".0f", ".4f", ".4f", ".4f")
)

best_anomaly = anomaly_table.loc[
    anomaly_table["F1"].idxmax()
]

zscore_result = anomaly_table.loc[
    anomaly_table["Method"] == "Z-Score"
].iloc[0]

deployment_recommendation = (
    f"I recommend {best_anomaly['Method']} for an initial "
    f"deployment because it achieved the highest observed "
    f"F1 score ({best_anomaly['F1']:.4f}). "
    f"Part A training order-value skewness was "
    f"{partA_skewness:.4f}, while combined cleaned skewness "
    f"was {combined_skewness:.4f}, confirming strong right skew. "
    "Extreme values can inflate the mean and standard deviation, "
    "masking anomalies under the Z-score rule. "
    f"Z-score recall was {zscore_result['Recall']:.4f}, "
    f"with {matched_truth_count - int(zscore_result['TP'])} "
    "labeled anomalies missed in this evaluation. "
    "Isolation Forest offers a multivariate alternative. "
    "These results are retrospective; validate on new labeled "
    "orders and monitor false positives before production use."
)

assert len(deployment_recommendation.split()) <= 120

# Recommender improvement
rmse_improvement = (
    (baseline_rmse - item_rmse)
    / baseline_rmse
    * 100
)

# Generate recommendations from the fitted full-data model
recommendation_rows = []

for user_id in [1, 2, 3]:

    already_rated = set(
        full_matrix.loc[user_id].dropna().index
    )

    candidates = [
        (
            restaurant_id,
            predict_full_model(user_id, restaurant_id)
        )
        for restaurant_id in all_restaurants
        if restaurant_id not in already_rated
    ]

    top_five = sorted(
        candidates,
        key=lambda x: (-round(x[1], 6), x[0])
    )[:5]

    assert len(top_five) == 5

    for rank, (restaurant_id, rating) in enumerate(
        top_five, start=1
    ):
        assert restaurant_id not in already_rated

        recommendation_rows.append({
            "User": user_id,
            "Rank": rank,
            "Restaurant": restaurant_id,
            "Predicted Rating": rating
        })

recommendations_md = pd.DataFrame(
    recommendation_rows
).to_markdown(
    index=False,
    floatfmt=(".0f", ".0f", ".0f", ".6f")
)

# Final consolidated report
report_text = f"""# Part C - Customer Intelligence

## Task 1 - Customer Segmentation

### Dataset and Features

Customers: {len(customers):,}

Four behavioural features were standardized:

- monthly_orders
- avg_order_value_inr
- promo_share
- late_night_share

K-Means used 10 initializations and random seed 42.

The Dunn index was calculated as the minimum inter-cluster
point distance divided by the maximum intra-cluster point
distance.

### K Selection

{k_table}

K={FINAL_K} was selected because the WCSS reduction shows
a substantial elbow at K=3, which also achieved the
highest Dunn index.

## Task 2 - Segment Profiles and PCA

### Original-Scale Cluster Profiles

{profile_md}

### Business Actions

{actions_md}

### PCA Explained Variance

PCA was fitted on the four standardized features.

{pca_md}

The first two components explain
{cumulative_variance[1]:.2%} of the variance.

Components needed to retain at least 95% variance:
{components_95}.

### Two-Dimensional Cluster Centroids

{centroids_md}

### PCA Limitations

PCA is linear and may fail to capture nonlinear
relationships in customer behaviour.
The two-dimensional projection omits
{1 - cumulative_variance[1]:.2%} of the variance and may
distort distances between customer groups.

## Task 3 - Anomaly Detection

### Dataset Preparation

- Cleaned training orders: {len(train_orders):,}
- Cleaned test orders: {len(test_orders):,}
- Combined orders: {len(orders_clean):,}
- Matched ground-truth anomalies: {matched_truth_count}
- Missing ground-truth IDs: {len(missing_truth_ids)}

The cleaned Part A training and test datasets were
combined before median imputation.

The five anomaly detection features were items,
order_value_inr, distance_km, prep_time_min and rider_load.

### Median Imputation

{anomaly_medians.to_frame("Median").to_markdown(floatfmt=".2f")}

Missing numeric values after imputation: 0.

### Skewness

- Part A training skewness: {partA_skewness:.4f}
- Combined cleaned skewness: {combined_skewness:.4f}

### Anomaly Detection Comparison

{anomaly_md}

Z-score uses absolute z greater than 3.
IQR uses the 1.5 times IQR fences.
Isolation Forest uses contamination 0.01 and seed 42.

Ground-truth labels are used only for scoring.

## Task 4 - Sensitivity and Limits

### Isolation Forest Contamination Sensitivity

{sensitivity_md}

### Deployment Recommendation

{deployment_recommendation}

## Task 5 - Item-Based Collaborative Filtering

### Dataset

- Ratings: {len(interactions):,}
- Users: {n_users:,}
- Restaurants: {n_restaurants}
- Matrix sparsity: {sparsity:.4%}
- Training ratings: {len(train_interactions):,}
- Test ratings: {len(test_interactions):,}

An 80/20 rating split was created using seed 42.

User means and item similarities were fitted using
training ratings only. Missing mean-centred ratings
were represented as zero for cosine similarity.

Predictions use up to ten positively similar restaurants,
with similarity ties resolved by smaller restaurant ID.

The predicted rating is the user's mean plus the
similarity-weighted mean-centred neighbour ratings,
divided by the sum of absolute neighbour similarities.

### Test Evaluation

| Model | Test RMSE |
|---|---:|
| Global-Mean Baseline | {baseline_rmse:.4f} |
| Item-Based Collaborative Filtering | {item_rmse:.4f} |

Item-based collaborative filtering reduced RMSE by
{rmse_improvement:.2f}% relative to the global mean.

Despite {sparsity:.4%} sparsity, shared restaurant-rating
patterns provide useful personalized signals that the
global-mean predictor ignores.

### Top-5 Restaurant Recommendations

The model was refitted on all ratings for final
recommendations.

{recommendations_md}

Restaurants already rated anywhere in the dataset
are excluded. Predictions are compared after rounding
to six decimals, with ties resolved by smaller
restaurant ID.

### Limitations

High sparsity limits available neighbours.
New users and restaurants face cold-start limitations.
Predictions are preference estimates, not guarantees
of satisfaction.

## Conclusion

Part C demonstrates customer segmentation, PCA,
anomaly detection and item-based collaborative filtering
using the required datasets and evaluation methods.
Further independent validation is needed before
production deployment.
"""

REPORT_PATH.write_text(
    report_text,
    encoding="utf-8"
)

print("\nPART C REPORT CREATED")
print("Path:", REPORT_PATH)
print("Report size:", REPORT_PATH.stat().st_size, "bytes")
print("Recommendation words:", len(
    deployment_recommendation.split()
))
print("\nPART C COMPLETED")
