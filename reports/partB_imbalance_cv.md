# Part B - Cancellation Risk Imbalance CV

## Dataset and validation methodology

- Source: data/train.csv
- Training rows: 9568
- Positive cases: 626
- Negative cases: 8942
- Approved features: 9
- Stratified five-fold CV, shuffle=True, seed=42.
- Identical folds for all five approaches.
- Imputation and encoding fitted inside each fold.
- Numeric scaling applied to linear models only.
- Linear models use drop-first one-hot encoding.
- Tree models use full one-hot encoding.
- SMOTE applied only during training-fold fitting.
- XGBoost weight calculated from each fitting fold.
- Test dataset not accessed.
- SMOTE on encoded features is retained for the required comparison; interpolated categorical indicators may be fractional.
- PR-AUC refers to average precision.

## Model comparison

| Model                          |   Mean Precision |   Mean Recall |   Mean F1 |   Mean PR-AUC |   Mean ROC-AUC |   PR-AUC SD |
|:-------------------------------|-----------------:|--------------:|----------:|--------------:|---------------:|------------:|
| Logistic Regression - Default  |         0.545844 |      0.057511 |  0.103576 |      0.274547 |       0.787428 |    0.037316 |
| Logistic Regression - Balanced |         0.159326 |      0.712508 |  0.260336 |      0.270325 |       0.785353 |    0.038216 |
| Logistic Regression - SMOTE    |         0.153812 |      0.693371 |  0.251711 |      0.269142 |       0.782553 |    0.040437 |
| Random Forest - Balanced       |         0.358078 |      0.135835 |  0.196675 |      0.218371 |       0.758850 |    0.029288 |
| XGBoost - Weighted             |         0.229617 |      0.242870 |  0.234720 |      0.190679 |       0.704233 |    0.032814 |

## Individual fold results

|   Fold | Model                          |   Precision |   Recall |       F1 |   PR-AUC |   ROC-AUC |
|-------:|:-------------------------------|------------:|---------:|---------:|---------:|----------:|
|      1 | Logistic Regression - Default  |    0.636364 | 0.056000 | 0.102941 | 0.317289 |  0.823173 |
|      1 | Logistic Regression - Balanced |    0.169748 | 0.808000 | 0.280556 | 0.311336 |  0.820686 |
|      1 | Logistic Regression - SMOTE    |    0.164706 | 0.784000 | 0.272222 | 0.304674 |  0.816241 |
|      1 | Random Forest - Balanced       |    0.372549 | 0.152000 | 0.215909 | 0.252631 |  0.782504 |
|      1 | XGBoost - Weighted             |    0.242236 | 0.312000 | 0.272727 | 0.230731 |  0.745619 |
|      2 | Logistic Regression - Default  |    0.642857 | 0.072000 | 0.129496 | 0.302859 |  0.797469 |
|      2 | Logistic Regression - Balanced |    0.150519 | 0.696000 | 0.247511 | 0.301378 |  0.793122 |
|      2 | Logistic Regression - SMOTE    |    0.147260 | 0.688000 | 0.242595 | 0.311578 |  0.791392 |
|      2 | Random Forest - Balanced       |    0.442308 | 0.184000 | 0.259887 | 0.241558 |  0.756054 |
|      2 | XGBoost - Weighted             |    0.230769 | 0.264000 | 0.246269 | 0.207027 |  0.712510 |
|      3 | Logistic Regression - Default  |    0.500000 | 0.055556 | 0.100000 | 0.245586 |  0.767893 |
|      3 | Logistic Regression - Balanced |    0.154676 | 0.682540 | 0.252199 | 0.232814 |  0.766548 |
|      3 | Logistic Regression - SMOTE    |    0.148080 | 0.642857 | 0.240713 | 0.227647 |  0.759623 |
|      3 | Random Forest - Balanced       |    0.309524 | 0.103175 | 0.154762 | 0.209222 |  0.762253 |
|      3 | XGBoost - Weighted             |    0.222222 | 0.206349 | 0.213992 | 0.150272 |  0.666880 |
|      4 | Logistic Regression - Default  |    0.600000 | 0.048000 | 0.088889 | 0.278164 |  0.780966 |
|      4 | Logistic Regression - Balanced |    0.164751 | 0.688000 | 0.265842 | 0.277459 |  0.778926 |
|      4 | Logistic Regression - SMOTE    |    0.156134 | 0.672000 | 0.253394 | 0.274253 |  0.778161 |
|      4 | Random Forest - Balanced       |    0.318182 | 0.112000 | 0.165680 | 0.209543 |  0.753291 |
|      4 | XGBoost - Weighted             |    0.261682 | 0.224000 | 0.241379 | 0.201053 |  0.702685 |
|      5 | Logistic Regression - Default  |    0.350000 | 0.056000 | 0.096552 | 0.228836 |  0.767638 |
|      5 | Logistic Regression - Balanced |    0.156934 | 0.688000 | 0.255572 | 0.228641 |  0.767481 |
|      5 | Logistic Regression - SMOTE    |    0.152878 | 0.680000 | 0.249633 | 0.227558 |  0.767347 |
|      5 | Random Forest - Balanced       |    0.347826 | 0.128000 | 0.187135 | 0.178899 |  0.740148 |
|      5 | XGBoost - Weighted             |    0.191176 | 0.208000 | 0.199234 | 0.164311 |  0.693472 |

## Model selection

- Selected model: Logistic Regression - Default
- Mean CV PR-AUC: 0.274547
- Standard deviation: 0.037316
- Runner-up: Logistic Regression - Balanced
- PR-AUC difference: 0.004221
- Reference standard deviation: 0.038216
- Descriptive near tie: True
- Near-tie rule is descriptive, not a significance test.
- Selection criterion: highest mean CV PR-AUC.
- Business-cost threshold tuning follows model selection.

## Verification

- All 25 model-fold evaluations completed.
- Each training order appeared in validation exactly once.
- No overlap between fitting and validation indices.
- All predicted probabilities finite and within [0, 1].
