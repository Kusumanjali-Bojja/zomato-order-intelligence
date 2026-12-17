# Part C - Customer Intelligence

## Task 1 - Customer Segmentation

### Dataset and Features

Customers: 1,800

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

|   K |      WCSS |   Dunn_Index |
|----:|----------:|-------------:|
|   2 | 3587.0425 |     0.174048 |
|   3 |  900.6426 |     0.334182 |
|   4 |  811.7905 |     0.010842 |
|   5 |  741.7513 |     0.013770 |
|   6 |  702.1487 |     0.028165 |
|   7 |  667.2131 |     0.028165 |

K=3 was selected because the WCSS reduction shows
a substantial elbow at K=3, which also achieved the
highest Dunn index.

## Task 2 - Segment Profiles and PCA

### Original-Scale Cluster Profiles

|   Cluster |   Customers |   Share (%) |   monthly_orders |   avg_order_value_inr |   promo_share |   late_night_share | Segment                             |
|----------:|------------:|------------:|-----------------:|----------------------:|--------------:|-------------------:|:------------------------------------|
|         0 |         338 |      18.780 |            5.076 |               647.268 |         0.150 |              0.402 | Premium Late-Night Customers        |
|         1 |         842 |      46.780 |            3.063 |               280.618 |         0.101 |              0.054 | Low-Frequency Value Customers       |
|         2 |         620 |      34.440 |            9.008 |               421.314 |         0.451 |              0.097 | Frequent Promo-Responsive Customers |

### Business Actions

- **Premium Late-Night Customers:** Improve premium menu availability and late-night delivery.
- **Low-Frequency Value Customers:** Offer value combos and targeted repeat-order campaigns.
- **Frequent Promo-Responsive Customers:** Provide loyalty incentives while monitoring discount costs.

### PCA Explained Variance

PCA was fitted on the four standardized features.

| Component   |   Explained Variance (%) |   Cumulative Variance (%) |
|:------------|-------------------------:|--------------------------:|
| PC1         |                  53.4105 |                   53.4105 |
| PC2         |                  40.4573 |                   93.8679 |
| PC3         |                   3.3699 |                   97.2378 |
| PC4         |                   2.7622 |                  100.0000 |

The first two components explain
93.87% of the variance.

Components needed to retain at least 95% variance:
3.

### Two-Dimensional Cluster Centroids

|   cluster |       PC1 |       PC2 |
|----------:|----------:|----------:|
|         0 |  1.433960 |  2.230463 |
|         1 | -1.510578 |  0.039807 |
|         2 |  1.269723 | -1.270023 |

### PCA Limitations

PCA is linear and may fail to capture nonlinear
relationships in customer behaviour.
The two-dimensional projection omits
6.13% of the variance and may
distort distances between customer groups.

## Task 3 - Anomaly Detection

### Dataset Preparation

- Cleaned training orders: 9,568
- Cleaned test orders: 2,392
- Combined orders: 11,960
- Matched ground-truth anomalies: 120
- Missing ground-truth IDs: 0

The cleaned Part A training and test datasets were
combined before median imputation.

The five anomaly detection features were items,
order_value_inr, distance_km, prep_time_min and rider_load.

### Median Imputation

|                 |   Median |
|:----------------|---------:|
| items           |     4.00 |
| order_value_inr |   710.00 |
| distance_km     |     3.55 |
| prep_time_min   |    18.20 |
| rider_load      |     2.00 |

Missing numeric values after imputation: 0.

### Skewness

- Part A training skewness: 10.5778
- Combined cleaned skewness: 10.4566

### Anomaly Detection Comparison

| Method                |   Flagged |   TP |   Precision |   Recall |     F1 |
|:----------------------|----------:|-----:|------------:|---------:|-------:|
| Z-Score               |       120 |  120 |      1.0000 |   1.0000 | 1.0000 |
| IQR                   |       156 |  120 |      0.7692 |   1.0000 | 0.8696 |
| Isolation Forest 0.01 |       120 |  117 |      0.9750 |   0.9750 | 0.9750 |

Z-score uses absolute z greater than 3.
IQR uses the 1.5 times IQR fences.
Isolation Forest uses contamination 0.01 and seed 42.

Ground-truth labels are used only for scoring.

## Task 4 - Sensitivity and Limits

### Isolation Forest Contamination Sensitivity

|   Contamination |   Flagged |   TP |   Precision |   Recall |     F1 |
|----------------:|----------:|-----:|------------:|---------:|-------:|
|           0.005 |        60 |   60 |      1.0000 |   0.5000 | 0.6667 |
|           0.010 |       120 |  117 |      0.9750 |   0.9750 | 0.9750 |
|           0.020 |       240 |  120 |      0.5000 |   1.0000 | 0.6667 |

### Deployment Recommendation

I recommend Z-Score for an initial deployment because it achieved the highest observed F1 score (1.0000). Part A training order-value skewness was 10.5778, while combined cleaned skewness was 10.4566, confirming strong right skew. Extreme values can inflate the mean and standard deviation, masking anomalies under the Z-score rule. Z-score recall was 1.0000, with 0 labeled anomalies missed in this evaluation. Isolation Forest offers a multivariate alternative. These results are retrospective; validate on new labeled orders and monitor false positives before production use.

## Task 5 - Item-Based Collaborative Filtering

### Dataset

- Ratings: 19,694
- Users: 2,996
- Restaurants: 80
- Matrix sparsity: 91.7832%
- Training ratings: 15,755
- Test ratings: 3,939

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
| Global-Mean Baseline | 1.1751 |
| Item-Based Collaborative Filtering | 1.0055 |

Item-based collaborative filtering reduced RMSE by
14.44% relative to the global mean.

Despite 91.7832% sparsity, shared restaurant-rating
patterns provide useful personalized signals that the
global-mean predictor ignores.

### Top-5 Restaurant Recommendations

The model was refitted on all ratings for final
recommendations.

|   User |   Rank |   Restaurant |   Predicted Rating |
|-------:|-------:|-------------:|-------------------:|
|      1 |      1 |           71 |           2.469076 |
|      1 |      2 |           58 |           2.343936 |
|      1 |      3 |           56 |           2.288605 |
|      1 |      4 |           46 |           2.282392 |
|      1 |      5 |            6 |           2.278685 |
|      2 |      1 |           42 |           4.781524 |
|      2 |      2 |           68 |           4.723649 |
|      2 |      3 |           10 |           4.698831 |
|      2 |      4 |            8 |           4.680101 |
|      2 |      5 |           59 |           4.644614 |
|      3 |      1 |            1 |           4.000000 |
|      3 |      2 |           11 |           4.000000 |
|      3 |      3 |           12 |           4.000000 |
|      3 |      4 |           13 |           4.000000 |
|      3 |      5 |           14 |           4.000000 |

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
