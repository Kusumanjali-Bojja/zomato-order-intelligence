# Part B - Cancellation Risk Classification



## Stage 2 - Cancellation-risk classifier



This report consolidates the corrected classical cancellation-risk experiments for Tasks 9 to 16.



## Executive Summary



- Positive class: cancelled = 1.

- Training orders: 9,568.

- Test orders: 2,392.

- Selected classifier: Default Logistic Regression.

- Selection criterion: training CV average precision.

- Selected business threshold: 0.10.

- Threshold selected using training out-of-fold predictions.

- Test results are audit re-evaluations, not tuning inputs.

- SHAP explains a separate XGBoost classifier.

- Stage 3 neural challenger comparison is reported separately.



## Contents

1. Task 9 - Class Imbalance and Baseline

2. Task 10 - Leakage Audit and Evidence

3. Task 11 - Logistic Regression

4. Task 12 - Imbalance Handling and Cross-Validation

5. Task 13 - Decision Tree and Pruning

6. Task 14 - Cost-Sensitive Threshold Tuning

7. Task 15 - SHAP Explainability

8. Task 16 - Final Pipeline and Artifact Verification

---

## Task 9 - Class Imbalance and Baseline

Source report: `partB_cancel_risk_audit.md`

### Part B — Cancellation-Risk Classification Audit

#### Dataset
- Dataset: `data/train_imputed.csv`
- Rows: 9568
- Columns: 17
- Target: `cancelled`

#### Class Distribution

| Outcome | Count | Percentage |
|---|---:|---:|
| Not cancelled (0) | 8942 | 93.46% |
| Cancelled (1) | 626 | 6.54% |

- Imbalance ratio: 14.28:1

#### Naive Baseline

The baseline predicts every order as not cancelled.

| Metric | Result |
|---|---:|
| Accuracy | 93.46% |
| Cancellation Recall | 0.0000 |
| Cancellation Precision | 0.0000 |

#### Confusion Matrix

Rows represent actual classes; columns represent predicted classes.
Order: [Not cancelled, Cancelled]

```text
[[8942    0]
 [ 626    0]]
```

#### Findings

The cancellation class represents only 6.54% of the training data.
The majority class is 14.28 times larger than the minority class.

The naive baseline achieves 93.46% accuracy but has
zero cancellation recall and therefore misses every cancelled order.

Accuracy alone is not sufficient for this business problem.
Further models should be evaluated using cancellation recall,
precision, F1-score, confusion matrix, and business cost.

#### Data Safety

This audit uses the training dataset only.
The test dataset has not been used for model selection.

---

## Task 10 - Leakage Audit and Evidence

Source report: `partB_cancel_leakage_audit.md`

### Part B - Cancellation Leakage Audit

#### Task 10: Controlled leakage demonstration

- Training rows: 9568
- Test rows: 2392
- Both experiments use Logistic Regression.
- Both use the same Part A train/test split.
- Imputation, scaling and encoding fitted on training only.
- Clean model uses nine approved features.
- Leaky model adds refund_issued and delivery_time_min.
- Test ROC-AUC is a reporting figure only.

#### Experimental results

| Model | Test ROC-AUC |
|---|---:|
| Clean Logistic Regression | 0.808783 |
| Deliberately leaky Logistic Regression | 0.998102 |

ROC-AUC difference: 0.189319.

#### Interpretation

Refund status and realized delivery time are downstream
outcomes unavailable when the order is initially placed.
Using them creates target leakage and invalidates the
model as an order-time cancellation predictor.

The deliberately leaky model is for demonstration only.
It is not eligible for model selection or deployment.

#### Leakage register

| Excluded feature   | Reason                                                |
|:-------------------|:------------------------------------------------------|
| cancelled          | Prediction target; unavailable at inference.          |
| refund_issued      | Post-order outcome; unavailable at order time.        |
| delivery_time_min  | Realized delivery outcome; unavailable at order time. |
| order_id           | Identifier, not a meaningful predictive input.        |
| customer_id        | Raw identifier excluded from this feature design.     |
| restaurant_id      | Raw identifier excluded from classifier inputs.       |
| order_ts           | Raw timestamp excluded from classifier inputs.        |
| is_value_outlier   | Derived audit flag excluded from this classifier.     |

#### Approved classifier features

- order_value_inr
- distance_km
- prep_time_min
- rider_load
- promo_used
- city
- items
- weather
- payment_mode

#### Prediction-time availability assumptions

- prep_time_min must represent an estimate available at prediction time, not realized preparation duration.
- rider_load must represent a current or estimated workload available at prediction time.
- If either field is only available after the prediction event, the feature must be removed and the model revalidated.
- The current synthetic dataset does not independently establish these production availability assumptions.

#### Verification

- Training and test order IDs do not overlap.
- Both leakage features excluded from the clean classifier.
- No production model or threshold artifact modified.
- Test figures are audit re-evaluations.

---

## Task 11 - Logistic Regression

Source report: `partB_logistic_regression.md`

### Part B - Logistic Regression Cancellation Classification

#### Dataset and methodology

- Training rows: 9568
- Test rows: 2392
- Target: cancelled
- Approved features: 9
- Classification threshold: 0.50
- Source: cleaned train.csv and test.csv
- Median/mode imputation fitted on training only.
- Numeric features standardized.
- One-hot encoding uses drop-first.
- Full design matrix rank verified.
- Test data used for evaluation only.
- Preparation time and rider load are assumed available at prediction time.

#### Model comparison

| Model                        |   TN |   FP |   FN |   TP |   Accuracy |   Precision |   Recall |       F1 |   PR-AUC |   ROC-AUC |   Cost per 1000 |
|:-----------------------------|-----:|-----:|-----:|-----:|-----------:|------------:|---------:|---------:|---------:|----------:|----------------:|
| Default Logistic Regression  | 2229 |    6 |  144 |   13 |   0.937291 |    0.684211 | 0.082803 | 0.147727 | 0.331291 |  0.808783 |     7261.705686 |
| Balanced Logistic Regression | 1646 |  589 |   45 |  112 |   0.734950 |    0.159772 | 0.713376 | 0.261072 | 0.326799 |  0.808498 |     5951.086957 |

#### Default Logistic Regression

Confusion matrix: rows actual, columns predicted.

```text
[[2229    6]
 [ 144   13]]
```

##### Manual metric verification

- Accuracy: (2229 + 13) / 2392 = 0.937291
- Precision: 13 / (13 + 6) = 0.684211
- Recall: 13 / (13 + 144) = 0.082803
- F1: (2 x 13) / (2 x 13 + 6 + 144) = 0.147727
- All manual metric assertions: PASSED

#### Balanced Logistic Regression

Confusion matrix: rows actual, columns predicted.

```text
[[1646  589]
 [  45  112]]
```

##### Manual metric verification

- Accuracy: (1646 + 112) / 2392 = 0.734950
- Precision: 112 / (112 + 589) = 0.159772
- Recall: 112 / (112 + 45) = 0.713376
- F1: (2 x 112) / (2 x 112 + 589 + 45) = 0.261072
- All manual metric assertions: PASSED

#### Five test order predictions

|      order_id |   actual |   default_probability |   default_prediction |   balanced_probability |   balanced_prediction |
|--------------:|---------:|----------------------:|---------------------:|-----------------------:|----------------------:|
| 100376.000000 | 0.000000 |              0.016224 |             0.000000 |               0.193504 |              0.000000 |
| 105045.000000 | 0.000000 |              0.264870 |             0.000000 |               0.833168 |              1.000000 |
| 105272.000000 | 0.000000 |              0.011280 |             0.000000 |               0.144087 |              0.000000 |
| 104708.000000 | 0.000000 |              0.008522 |             0.000000 |               0.114974 |              0.000000 |
| 101619.000000 | 1.000000 |              0.514613 |             1.000000 |               0.935116 |              1.000000 |

#### Interpretation

- Default recall: 0.082803
- Balanced recall: 0.713376
- Default false negatives: 144
- Balanced false negatives: 45
- Class weighting increases the importance of cancellation cases.
- Accuracy alone is insufficient for this imbalanced problem.
- Business cost uses INR 120 per FN and INR 15 per FP.
- Final model selection will use training cross-validation.
- These results are audit re-evaluations of a previously examined test set.

---

## Task 12 - Imbalance Handling and Cross-Validation

Source report: `partB_imbalance_cv.md`

### Part B - Cancellation Risk Imbalance CV

#### Dataset and validation methodology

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

#### Model comparison

| Model                          |   Mean Precision |   Mean Recall |   Mean F1 |   Mean PR-AUC |   Mean ROC-AUC |   PR-AUC SD |
|:-------------------------------|-----------------:|--------------:|----------:|--------------:|---------------:|------------:|
| Logistic Regression - Default  |         0.545844 |      0.057511 |  0.103576 |      0.274547 |       0.787428 |    0.037316 |
| Logistic Regression - Balanced |         0.159326 |      0.712508 |  0.260336 |      0.270325 |       0.785353 |    0.038216 |
| Logistic Regression - SMOTE    |         0.153812 |      0.693371 |  0.251711 |      0.269142 |       0.782553 |    0.040437 |
| Random Forest - Balanced       |         0.358078 |      0.135835 |  0.196675 |      0.218371 |       0.758850 |    0.029288 |
| XGBoost - Weighted             |         0.229617 |      0.242870 |  0.234720 |      0.190679 |       0.704233 |    0.032814 |

#### Individual fold results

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

#### Model selection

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

#### Verification

- All 25 model-fold evaluations completed.
- Each training order appeared in validation exactly once.
- No overlap between fitting and validation indices.
- All predicted probabilities finite and within [0, 1].

---

## Task 13 - Decision Tree and Pruning

Source report: `partB_decision_tree_pruning.md`

### Part B - Interpretable Decision Tree and Pruning

#### Dataset

- Training dataset: `data/train.csv`
- Test dataset: `data/test.csv`
- Training rows: 9568
- Test rows: 2392
- Target: `cancelled`
- Metric: Average Precision (PR-AUC)
- Preprocessing was fitted only on training data.
- Median/mode imputation uses training statistics.
- Full one-hot encoding is used for tree models.
- Numeric features are not standardized.
- Results are audit re-evaluations of a previously examined test set.

#### Unpruned Decision Tree

- Criterion: Gini
- Maximum depth: None
- Minimum samples per leaf: 1
- Actual tree depth: 27
- Leaf nodes: 844
- Training PR-AUC: 1.000000
- Test PR-AUC: 0.086039
- Train-test gap: 0.913961

#### Pruned Decision Tree

- Criterion: Gini
- Maximum depth: 4
- Minimum samples per leaf: 50
- Actual tree depth: 4
- Leaf nodes: 14
- Training PR-AUC: 0.201850
- Test PR-AUC: 0.203576
- Train-test gap: -0.001725

#### Train-Test Gap Comparison

- Unpruned gap: 0.913961
- Pruned gap: -0.001725
- Gap reduction: 0.915686

Interpretation: Pruning reduced the train-test PR-AUC gap.

#### Root Node Gini Impurity Verification

Training class counts:

- Non-cancelled: 8942
- Cancelled: 626

Class proportions:

- Non-cancelled: 0.9345735786
- Cancelled: 0.0654264214

Manual root impurity: 0.122291609574

Library root impurity: 0.122291609574

Absolute difference: 0.000000000000

Assertion tolerance: 1e-9

Assertion passed: manual and library Gini impurity match.

#### Pruned Tree Rules

Rules exported with maximum display depth of 4:

```text
|--- numeric__distance_km <= 8.27
|   |--- categorical__payment_mode_cod <= 0.50
|   |   |--- numeric__order_value_inr <= 1073.50
|   |   |   |--- numeric__rider_load <= 2.50
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__rider_load >  2.50
|   |   |   |   |--- class: 0
|   |   |--- numeric__order_value_inr >  1073.50
|   |   |   |--- numeric__rider_load <= 3.50
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__rider_load >  3.50
|   |   |   |   |--- class: 0
|   |--- categorical__payment_mode_cod >  0.50
|   |   |--- numeric__rider_load <= 4.50
|   |   |   |--- numeric__order_value_inr <= 1150.00
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__order_value_inr >  1150.00
|   |   |   |   |--- class: 0
|   |   |--- numeric__rider_load >  4.50
|   |   |   |--- class: 0
|--- numeric__distance_km >  8.27
|   |--- numeric__rider_load <= 2.50
|   |   |--- categorical__payment_mode_cod <= 0.50
|   |   |   |--- categorical__items_6 <= 0.50
|   |   |   |   |--- class: 0
|   |   |   |--- categorical__items_6 >  0.50
|   |   |   |   |--- class: 0
|   |   |--- categorical__payment_mode_cod >  0.50
|   |   |   |--- class: 0
|   |--- numeric__rider_load >  2.50
|   |   |--- numeric__order_value_inr <= 580.50
|   |   |   |--- numeric__distance_km <= 10.09
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__distance_km >  10.09
|   |   |   |   |--- class: 0
|   |   |--- numeric__order_value_inr >  580.50
|   |   |   |--- numeric__order_value_inr <= 1032.50
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__order_value_inr >  1032.50
|   |   |   |   |--- class: 0

```

#### Conclusion

The unpruned tree is allowed to grow without a depth limit and may fit training data very closely.

The pruned tree restricts complexity using `max_depth=4` and
`min_samples_leaf=50`.

Compare the training and test PR-AUC values and their gaps to
evaluate whether pruning improved generalization.

---

## Task 14 - Cost-Sensitive Threshold Tuning

Source report: `partB_cancel_threshold_tuning.md`

### Part B - Cancellation Threshold Optimization

#### Methodology

- Model: Default Logistic Regression
- Selection: highest mean training CV average precision.
- Training rows: 9568
- Test rows: 2392
- Stratified five-fold CV, shuffle=True, seed=42.
- Fold-safe imputation, scaling and encoding.
- Threshold selected using training OOF probabilities.
- Threshold range: 0.05 to 0.95, step 0.01.
- Ties resolved using the lower threshold.
- False negative cost: INR 120.
- False positive cost: INR 15.
- Test data accessed only after threshold selection.

#### Complete OOF threshold sweep

|   Threshold |          TN |          FP |         FN |         TP |   Precision |   Recall |       F1 |   Total Cost INR |   Cost per 1000 |
|------------:|------------:|------------:|-----------:|-----------:|------------:|---------:|---------:|-----------------:|----------------:|
|    0.050000 | 5744.000000 | 3198.000000 | 140.000000 | 486.000000 |    0.131922 | 0.776358 | 0.225522 |     64770.000000 |     6769.439799 |
|    0.060000 | 6290.000000 | 2652.000000 | 166.000000 | 460.000000 |    0.147815 | 0.734824 | 0.246121 |     59700.000000 |     6239.548495 |
|    0.070000 | 6738.000000 | 2204.000000 | 191.000000 | 435.000000 |    0.164835 | 0.694888 | 0.266462 |     55980.000000 |     5850.752508 |
|    0.080000 | 7044.000000 | 1898.000000 | 220.000000 | 406.000000 |    0.176215 | 0.648562 | 0.277133 |     54870.000000 |     5734.740803 |
|    0.090000 | 7323.000000 | 1619.000000 | 249.000000 | 377.000000 |    0.188878 | 0.602236 | 0.287567 |     54165.000000 |     5661.057692 |
|    0.100000 | 7544.000000 | 1398.000000 | 274.000000 | 352.000000 |    0.201143 | 0.562300 | 0.296296 |     53850.000000 |     5628.135452 |
|    0.110000 | 7731.000000 | 1211.000000 | 302.000000 | 324.000000 |    0.211075 | 0.517572 | 0.299861 |     54405.000000 |     5686.141304 |
|    0.120000 | 7885.000000 | 1057.000000 | 324.000000 | 302.000000 |    0.222222 | 0.482428 | 0.304282 |     54735.000000 |     5720.631271 |
|    0.130000 | 8006.000000 |  936.000000 | 346.000000 | 280.000000 |    0.230263 | 0.447284 | 0.304017 |     55560.000000 |     5806.856187 |
|    0.140000 | 8113.000000 |  829.000000 | 362.000000 | 264.000000 |    0.241537 | 0.421725 | 0.307155 |     55875.000000 |     5839.778428 |
|    0.150000 | 8195.000000 |  747.000000 | 379.000000 | 247.000000 |    0.248491 | 0.394569 | 0.304938 |     56685.000000 |     5924.435619 |
|    0.160000 | 8297.000000 |  645.000000 | 391.000000 | 235.000000 |    0.267045 | 0.375399 | 0.312085 |     56595.000000 |     5915.029264 |
|    0.170000 | 8355.000000 |  587.000000 | 404.000000 | 222.000000 |    0.274413 | 0.354633 | 0.309408 |     57285.000000 |     5987.144649 |
|    0.180000 | 8412.000000 |  530.000000 | 416.000000 | 210.000000 |    0.283784 | 0.335463 | 0.307467 |     57870.000000 |     6048.285953 |
|    0.190000 | 8480.000000 |  462.000000 | 423.000000 | 203.000000 |    0.305263 | 0.324281 | 0.314485 |     57690.000000 |     6029.473244 |
|    0.200000 | 8526.000000 |  416.000000 | 436.000000 | 190.000000 |    0.313531 | 0.303514 | 0.308442 |     58560.000000 |     6120.401338 |
|    0.210000 | 8568.000000 |  374.000000 | 446.000000 | 180.000000 |    0.324910 | 0.287540 | 0.305085 |     59130.000000 |     6179.974916 |
|    0.220000 | 8603.000000 |  339.000000 | 453.000000 | 173.000000 |    0.337891 | 0.276358 | 0.304042 |     59445.000000 |     6212.897157 |
|    0.230000 | 8637.000000 |  305.000000 | 460.000000 | 166.000000 |    0.352442 | 0.265176 | 0.302644 |     59775.000000 |     6247.387124 |
|    0.240000 | 8665.000000 |  277.000000 | 467.000000 | 159.000000 |    0.364679 | 0.253994 | 0.299435 |     60195.000000 |     6291.283445 |
|    0.250000 | 8697.000000 |  245.000000 | 478.000000 | 148.000000 |    0.376590 | 0.236422 | 0.290481 |     61035.000000 |     6379.076087 |
|    0.260000 | 8727.000000 |  215.000000 | 488.000000 | 138.000000 |    0.390935 | 0.220447 | 0.281920 |     61785.000000 |     6457.462375 |
|    0.270000 | 8751.000000 |  191.000000 | 498.000000 | 128.000000 |    0.401254 | 0.204473 | 0.270899 |     62625.000000 |     6545.255017 |
|    0.280000 | 8776.000000 |  166.000000 | 503.000000 | 123.000000 |    0.425606 | 0.196486 | 0.268852 |     62850.000000 |     6568.770903 |
|    0.290000 | 8792.000000 |  150.000000 | 508.000000 | 118.000000 |    0.440299 | 0.188498 | 0.263982 |     63210.000000 |     6606.396321 |
|    0.300000 | 8806.000000 |  136.000000 | 511.000000 | 115.000000 |    0.458167 | 0.183706 | 0.262258 |     63360.000000 |     6622.073579 |
|    0.310000 | 8821.000000 |  121.000000 | 513.000000 | 113.000000 |    0.482906 | 0.180511 | 0.262791 |     63375.000000 |     6623.641304 |
|    0.320000 | 8829.000000 |  113.000000 | 515.000000 | 111.000000 |    0.495536 | 0.177316 | 0.261176 |     63495.000000 |     6636.183110 |
|    0.330000 | 8835.000000 |  107.000000 | 520.000000 | 106.000000 |    0.497653 | 0.169329 | 0.252682 |     64005.000000 |     6689.485786 |
|    0.340000 | 8842.000000 |  100.000000 | 523.000000 | 103.000000 |    0.507389 | 0.164537 | 0.248492 |     64260.000000 |     6716.137124 |
|    0.350000 | 8856.000000 |   86.000000 | 529.000000 |  97.000000 |    0.530055 | 0.154952 | 0.239802 |     64770.000000 |     6769.439799 |
|    0.360000 | 8863.000000 |   79.000000 | 532.000000 |  94.000000 |    0.543353 | 0.150160 | 0.235294 |     65025.000000 |     6796.091137 |
|    0.370000 | 8866.000000 |   76.000000 | 538.000000 |  88.000000 |    0.536585 | 0.140575 | 0.222785 |     65700.000000 |     6866.638796 |
|    0.380000 | 8872.000000 |   70.000000 | 542.000000 |  84.000000 |    0.545455 | 0.134185 | 0.215385 |     66090.000000 |     6907.399666 |
|    0.390000 | 8875.000000 |   67.000000 | 548.000000 |  78.000000 |    0.537931 | 0.124601 | 0.202335 |     66765.000000 |     6977.947324 |
|    0.400000 | 8879.000000 |   63.000000 | 553.000000 |  73.000000 |    0.536765 | 0.116613 | 0.191601 |     67305.000000 |     7034.385452 |
|    0.410000 | 8884.000000 |   58.000000 | 555.000000 |  71.000000 |    0.550388 | 0.113419 | 0.188079 |     67470.000000 |     7051.630435 |
|    0.420000 | 8886.000000 |   56.000000 | 557.000000 |  69.000000 |    0.552000 | 0.110224 | 0.183755 |     67680.000000 |     7073.578595 |
|    0.430000 | 8886.000000 |   56.000000 | 560.000000 |  66.000000 |    0.540984 | 0.105431 | 0.176471 |     68040.000000 |     7111.204013 |
|    0.440000 | 8890.000000 |   52.000000 | 567.000000 |  59.000000 |    0.531532 | 0.094249 | 0.160109 |     68820.000000 |     7192.725753 |
|    0.450000 | 8893.000000 |   49.000000 | 575.000000 |  51.000000 |    0.510000 | 0.081470 | 0.140496 |     69735.000000 |     7288.357023 |
|    0.460000 | 8897.000000 |   45.000000 | 582.000000 |  44.000000 |    0.494382 | 0.070288 | 0.123077 |     70515.000000 |     7369.878763 |
|    0.470000 | 8898.000000 |   44.000000 | 583.000000 |  43.000000 |    0.494253 | 0.068690 | 0.120617 |     70620.000000 |     7380.852843 |
|    0.480000 | 8904.000000 |   38.000000 | 585.000000 |  41.000000 |    0.518987 | 0.065495 | 0.116312 |     70770.000000 |     7396.530100 |
|    0.490000 | 8907.000000 |   35.000000 | 589.000000 |  37.000000 |    0.513889 | 0.059105 | 0.106017 |     71205.000000 |     7441.994147 |
|    0.500000 | 8909.000000 |   33.000000 | 590.000000 |  36.000000 |    0.521739 | 0.057508 | 0.103597 |     71295.000000 |     7451.400502 |
|    0.510000 | 8910.000000 |   32.000000 | 593.000000 |  33.000000 |    0.507692 | 0.052716 | 0.095514 |     71640.000000 |     7487.458194 |
|    0.520000 | 8914.000000 |   28.000000 | 596.000000 |  30.000000 |    0.517241 | 0.047923 | 0.087719 |     71940.000000 |     7518.812709 |
|    0.530000 | 8916.000000 |   26.000000 | 597.000000 |  29.000000 |    0.527273 | 0.046326 | 0.085169 |     72030.000000 |     7528.219064 |
|    0.540000 | 8919.000000 |   23.000000 | 600.000000 |  26.000000 |    0.530612 | 0.041534 | 0.077037 |     72345.000000 |     7561.141304 |
|    0.550000 | 8920.000000 |   22.000000 | 602.000000 |  24.000000 |    0.521739 | 0.038339 | 0.071429 |     72570.000000 |     7584.657191 |
|    0.560000 | 8922.000000 |   20.000000 | 603.000000 |  23.000000 |    0.534884 | 0.036741 | 0.068759 |     72660.000000 |     7594.063545 |
|    0.570000 | 8923.000000 |   19.000000 | 605.000000 |  21.000000 |    0.525000 | 0.033546 | 0.063063 |     72885.000000 |     7617.579431 |
|    0.580000 | 8925.000000 |   17.000000 | 607.000000 |  19.000000 |    0.527778 | 0.030351 | 0.057402 |     73095.000000 |     7639.527592 |
|    0.590000 | 8926.000000 |   16.000000 | 608.000000 |  18.000000 |    0.529412 | 0.028754 | 0.054545 |     73200.000000 |     7650.501672 |
|    0.600000 | 8928.000000 |   14.000000 | 608.000000 |  18.000000 |    0.562500 | 0.028754 | 0.054711 |     73170.000000 |     7647.366221 |
|    0.610000 | 8928.000000 |   14.000000 | 611.000000 |  15.000000 |    0.517241 | 0.023962 | 0.045802 |     73530.000000 |     7684.991639 |
|    0.620000 | 8929.000000 |   13.000000 | 616.000000 |  10.000000 |    0.434783 | 0.015974 | 0.030817 |     74115.000000 |     7746.132943 |
|    0.630000 | 8929.000000 |   13.000000 | 621.000000 |   5.000000 |    0.277778 | 0.007987 | 0.015528 |     74715.000000 |     7808.841973 |
|    0.640000 | 8929.000000 |   13.000000 | 621.000000 |   5.000000 |    0.277778 | 0.007987 | 0.015528 |     74715.000000 |     7808.841973 |
|    0.650000 | 8932.000000 |   10.000000 | 621.000000 |   5.000000 |    0.333333 | 0.007987 | 0.015601 |     74670.000000 |     7804.138796 |
|    0.660000 | 8933.000000 |    9.000000 | 621.000000 |   5.000000 |    0.357143 | 0.007987 | 0.015625 |     74655.000000 |     7802.571070 |
|    0.670000 | 8933.000000 |    9.000000 | 621.000000 |   5.000000 |    0.357143 | 0.007987 | 0.015625 |     74655.000000 |     7802.571070 |
|    0.680000 | 8935.000000 |    7.000000 | 621.000000 |   5.000000 |    0.416667 | 0.007987 | 0.015674 |     74625.000000 |     7799.435619 |
|    0.690000 | 8937.000000 |    5.000000 | 621.000000 |   5.000000 |    0.500000 | 0.007987 | 0.015723 |     74595.000000 |     7796.300167 |
|    0.700000 | 8937.000000 |    5.000000 | 622.000000 |   4.000000 |    0.444444 | 0.006390 | 0.012598 |     74715.000000 |     7808.841973 |
|    0.710000 | 8937.000000 |    5.000000 | 622.000000 |   4.000000 |    0.444444 | 0.006390 | 0.012598 |     74715.000000 |     7808.841973 |
|    0.720000 | 8938.000000 |    4.000000 | 622.000000 |   4.000000 |    0.500000 | 0.006390 | 0.012618 |     74700.000000 |     7807.274247 |
|    0.730000 | 8940.000000 |    2.000000 | 623.000000 |   3.000000 |    0.600000 | 0.004792 | 0.009509 |     74790.000000 |     7816.680602 |
|    0.740000 | 8940.000000 |    2.000000 | 623.000000 |   3.000000 |    0.600000 | 0.004792 | 0.009509 |     74790.000000 |     7816.680602 |
|    0.750000 | 8941.000000 |    1.000000 | 623.000000 |   3.000000 |    0.750000 | 0.004792 | 0.009524 |     74775.000000 |     7815.112876 |
|    0.760000 | 8941.000000 |    1.000000 | 624.000000 |   2.000000 |    0.666667 | 0.003195 | 0.006359 |     74895.000000 |     7827.654682 |
|    0.770000 | 8941.000000 |    1.000000 | 624.000000 |   2.000000 |    0.666667 | 0.003195 | 0.006359 |     74895.000000 |     7827.654682 |
|    0.780000 | 8941.000000 |    1.000000 | 624.000000 |   2.000000 |    0.666667 | 0.003195 | 0.006359 |     74895.000000 |     7827.654682 |
|    0.790000 | 8941.000000 |    1.000000 | 624.000000 |   2.000000 |    0.666667 | 0.003195 | 0.006359 |     74895.000000 |     7827.654682 |
|    0.800000 | 8941.000000 |    1.000000 | 624.000000 |   2.000000 |    0.666667 | 0.003195 | 0.006359 |     74895.000000 |     7827.654682 |
|    0.810000 | 8941.000000 |    1.000000 | 624.000000 |   2.000000 |    0.666667 | 0.003195 | 0.006359 |     74895.000000 |     7827.654682 |
|    0.820000 | 8941.000000 |    1.000000 | 624.000000 |   2.000000 |    0.666667 | 0.003195 | 0.006359 |     74895.000000 |     7827.654682 |
|    0.830000 | 8941.000000 |    1.000000 | 624.000000 |   2.000000 |    0.666667 | 0.003195 | 0.006359 |     74895.000000 |     7827.654682 |
|    0.840000 | 8941.000000 |    1.000000 | 625.000000 |   1.000000 |    0.500000 | 0.001597 | 0.003185 |     75015.000000 |     7840.196488 |
|    0.850000 | 8941.000000 |    1.000000 | 625.000000 |   1.000000 |    0.500000 | 0.001597 | 0.003185 |     75015.000000 |     7840.196488 |
|    0.860000 | 8941.000000 |    1.000000 | 625.000000 |   1.000000 |    0.500000 | 0.001597 | 0.003185 |     75015.000000 |     7840.196488 |
|    0.870000 | 8942.000000 |    0.000000 | 625.000000 |   1.000000 |    1.000000 | 0.001597 | 0.003190 |     75000.000000 |     7838.628763 |
|    0.880000 | 8942.000000 |    0.000000 | 625.000000 |   1.000000 |    1.000000 | 0.001597 | 0.003190 |     75000.000000 |     7838.628763 |
|    0.890000 | 8942.000000 |    0.000000 | 625.000000 |   1.000000 |    1.000000 | 0.001597 | 0.003190 |     75000.000000 |     7838.628763 |
|    0.900000 | 8942.000000 |    0.000000 | 626.000000 |   0.000000 |    0.000000 | 0.000000 | 0.000000 |     75120.000000 |     7851.170569 |
|    0.910000 | 8942.000000 |    0.000000 | 626.000000 |   0.000000 |    0.000000 | 0.000000 | 0.000000 |     75120.000000 |     7851.170569 |
|    0.920000 | 8942.000000 |    0.000000 | 626.000000 |   0.000000 |    0.000000 | 0.000000 | 0.000000 |     75120.000000 |     7851.170569 |
|    0.930000 | 8942.000000 |    0.000000 | 626.000000 |   0.000000 |    0.000000 | 0.000000 | 0.000000 |     75120.000000 |     7851.170569 |
|    0.940000 | 8942.000000 |    0.000000 | 626.000000 |   0.000000 |    0.000000 | 0.000000 | 0.000000 |     75120.000000 |     7851.170569 |
|    0.950000 | 8942.000000 |    0.000000 | 626.000000 |   0.000000 |    0.000000 | 0.000000 | 0.000000 |     75120.000000 |     7851.170569 |

#### Selected threshold

- Threshold: 0.10
- Selected OOF cost per 1000: INR 5628.14
- Default OOF cost per 1000: INR 7451.40

#### Test evaluation

| Scenario            |   Threshold |   TN |   FP |   FN |   TP |   Precision |   Recall |       F1 |   Total Cost INR |   Cost per 1000 |
|:--------------------|------------:|-----:|-----:|-----:|-----:|------------:|---------:|---------:|-----------------:|----------------:|
| Default threshold   |    0.500000 | 2229 |    6 |  144 |   13 |    0.684211 | 0.082803 | 0.147727 |            17370 |     7261.705686 |
| Optimized threshold |    0.100000 | 1895 |  340 |   61 |   96 |    0.220183 | 0.611465 | 0.323777 |            12420 |     5192.307692 |

- Test PR-AUC: 0.331291
- Test ROC-AUC: 0.808783
- Dummy baseline cost per 1000: INR 7876.25
- Savings per 1000 versus default threshold: INR 2069.40
- Savings versus default threshold: 28.4974%
- Savings versus dummy baseline: 34.0764%

#### Limitations

- Costs are project assumptions, not observed financial losses.
- The test set has been examined in earlier experiments.
- Results are audit re-evaluations, not pristine holdout estimates.
- OOF threshold-selection cost is not an independent estimate.
- The production model and threshold remain unchanged pending final serialization.

---

## Task 15 - SHAP Explainability

Source report: `partB_cancel_shap_explanation.md`

### Task 15 — SHAP Explanation for Cancellation Risk
#### Model and evaluation
- Model: XGBoost binary tree classifier
- This is a separate XGBoost explainability experiment, not an explanation of the selected Logistic Regression model.
- Shared preprocessing fitted on cleaned training data only.
- Test results are audit re-evaluations.
- Explainer: SHAP TreeExplainer
- Positive class: cancelled = 1
- Test rows: 2392
- Test PR-AUC: 0.3077
- XGBoost raw output is the log-odds margin (predict with output_margin=True), not probability.
#### Global feature importance — top five
| Rank | Feature | Mean absolute SHAP value |
|---:|---|---:|
| 1 | numeric__distance_km | 0.578091 |
| 2 | numeric__order_value_inr | 0.555222 |
| 3 | numeric__rider_load | 0.518560 |
| 4 | categorical__payment_mode_cod | 0.418814 |
| 5 | numeric__promo_used | 0.273346 |

#### Three individual test-order explanations
##### Highest predicted risk
- Test row index: 92
- Actual cancellation label: 1
- Predicted cancellation probability: 0.9596
- Base value (log-odds): 0.083216
- Raw model output (log-odds margin): 3.166789
- Sum of SHAP values: 3.083574
- Base + SHAP sum: 3.166790
- Absolute difference: 0.0000005662
- Additivity assertion: PASSED (tolerance 1e-4)

Top three feature contributions:
| Feature | SHAP contribution | Direction |
|---|---:|---|
| numeric__distance_km | +1.094278 | Raises cancellation log-odds |
| categorical__weather_heavy_rain | +0.926908 | Raises cancellation log-odds |
| numeric__rider_load | +0.866511 | Raises cancellation log-odds |

**Operations interpretation:** Operationally, numeric__distance_km, categorical__weather_heavy_rain, numeric__rider_load push this order toward cancellation risk, and the model estimates a probability of 96.0%.

##### Near median predicted risk
- Test row index: 339
- Actual cancellation label: 0
- Predicted cancellation probability: 0.2284
- Base value (log-odds): 0.083216
- Raw model output (log-odds margin): -1.217388
- Sum of SHAP values: -1.300604
- Base + SHAP sum: -1.217388
- Absolute difference: 0.0000000894
- Additivity assertion: PASSED (tolerance 1e-4)

Top three feature contributions:
| Feature | SHAP contribution | Direction |
|---|---:|---|
| numeric__distance_km | -0.661821 | Lowers cancellation log-odds |
| numeric__prep_time_min | -0.568638 | Lowers cancellation log-odds |
| numeric__rider_load | +0.479342 | Raises cancellation log-odds |

**Operations interpretation:** Operationally, this order's risk is pushed up by numeric__rider_load, while numeric__distance_km, numeric__prep_time_min push the risk down; the model estimates a cancellation probability of 22.8%.

##### Lowest predicted risk
- Test row index: 1063
- Actual cancellation label: 0
- Predicted cancellation probability: 0.0032
- Base value (log-odds): 0.083216
- Raw model output (log-odds margin): -5.746153
- Sum of SHAP values: -5.829369
- Base + SHAP sum: -5.746154
- Absolute difference: 0.0000006258
- Additivity assertion: PASSED (tolerance 1e-4)

Top three feature contributions:
| Feature | SHAP contribution | Direction |
|---|---:|---|
| numeric__distance_km | -1.886779 | Lowers cancellation log-odds |
| numeric__rider_load | -1.463900 | Lowers cancellation log-odds |
| numeric__order_value_inr | -1.120398 | Lowers cancellation log-odds |

**Operations interpretation:** Operationally, numeric__distance_km, numeric__rider_load, numeric__order_value_inr reduce this order's cancellation risk, with the model estimating a probability of 0.3%.

---

## Task 16 - Final Pipeline and Artifact Verification

Source report: `partB_cancel_pipeline_verification.md`

### Final Cancellation Pipeline Verification

#### Model and preprocessing

- Selected classifier: Default Logistic Regression.
- Selection criterion: training CV average precision.
- Mean CV PR-AUC: 0.274547
- First step: FunctionTransformer(src.features.build_features).
- Restaurant frequency counts stored in kw_args.
- Counts use training data only and no target values.
- Nine approved inputs retained by ColumnTransformer.
- Additional engineered features are not used by this classifier.
- Median/mode imputation and scaling fitted on training only.
- Drop-first one-hot encoding.
- Encoded features: 34
- Design matrix rank: 35/35
- Reference pipeline prediction equivalence: PASSED.

#### Test results

- Threshold: 0.10
- TN: 1895, FP: 340, FN: 61, TP: 96
- PR-AUC: 0.331291
- ROC-AUC: 0.808783
- Cost per 1000 orders: INR 5192.31
- Results are audit re-evaluations.

#### Five example predictions

|      order_id |   actual |   probability |   flagged |
|--------------:|---------:|--------------:|----------:|
| 100376.000000 | 0.000000 |      0.016224 |  0.000000 |
| 105045.000000 | 0.000000 |      0.264870 |  1.000000 |
| 105272.000000 | 0.000000 |      0.011280 |  0.000000 |
| 104708.000000 | 0.000000 |      0.008522 |  0.000000 |
| 101619.000000 | 1.000000 |      0.514613 |  1.000000 |

#### Saved artifacts

- models/cancel_pipeline.joblib
- models/cancel_threshold.json
- Model size: 3488 bytes
- Model SHA-256: 14c1a482ae52532801bcb0a4bd7211451761a391e509ec4016be059c52ebe601
- Training SHA-256: 36d96ffe54cd047906ccdbb84b6eac932f3fd67033a5465f75761f3c2a9b60ef
- Test SHA-256: 1f948266327a5df7b49d728e8ac5362a1060faf2b267970306dc2e7e5cd77c32
- Threshold metadata contains the matching model hash.
- Serialization and prediction equality checks: PASSED.
- Never load a joblib artifact from an untrusted source.
- Independent fresh-process loading verification follows.

---

## Independent artifact verification



- Saved model loaded successfully from the repository root.

- Saved model loaded successfully from a different working directory.

- Both runs reproduced the same test metrics and predictions.

- Training script was not imported during loading.

- Artifact hashes and modification times remained unchanged.

- The model and threshold metadata refer to the same classifier.



Verification command:



```powershell

python scripts/test_load_cancel_pipeline.py

```



## Limitations and deployment considerations



- Cancellation is a rare event; accuracy alone is misleading.

- Preparation time and rider load must be available at prediction time.

- The synthetic dataset does not establish real production availability.

- SHAP importance does not establish causal relationships.

- The test set was previously evaluated during earlier experiments.

- Local API integration has been verified in Part E. Fresh-environment compatibility was verified using Python 3.14.2 in a separate working copy on the same Windows computer. Independent-machine and Docker compatibility remain unverified.

- Never load joblib artifacts from untrusted sources.
