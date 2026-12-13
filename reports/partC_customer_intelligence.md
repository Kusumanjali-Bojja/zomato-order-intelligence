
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
