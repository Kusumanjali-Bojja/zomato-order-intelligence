# Part B — Cancellation Risk Classification

This report consolidates the cancellation-risk classification experiments, evaluation results, business-cost analysis and model explanations.

## Contents

1. Class Imbalance and Baseline

2. Data Leakage Prevention

3. Logistic Regression

4. Decision Tree and Pruning

5. Imbalance Handling and Cross-Validation

6. Cancellation Model Comparison

7. Cost-Sensitive Threshold Tuning

8. SHAP Explainability

---

## 1. Class Imbalance and Baseline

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

## 2. Data Leakage Prevention

Source report: `partB_cancel_leakage_audit.md`

### Part B — Cancellation-Risk Leakage Audit

#### Dataset
- Source: `data/train_imputed.csv`
- Rows: 9568
- Columns: 17
- Target: `cancelled`

#### Excluded Features

| Feature | Reason |
|---|---|
| cancelled | Prediction target |
| refund_issued | Potential post-cancellation outcome |
| delivery_time_min | Final delivery outcome |
| is_value_outlier | Audit-derived feature excluded initially |
| order_id | Unique identifier |
| customer_id | Identifier; potential memorization |
| restaurant_id | Identifier; potential memorization |
| order_ts | Raw timestamp; temporal features can be engineered |

#### Candidate Prediction Features

- city
- items
- order_value_inr
- distance_km
- prep_time_min
- rider_load
- weather
- payment_mode
- promo_used

Total candidate features: 9

#### Leakage Verification
- Target excluded from X: PASS
- Refund excluded from X: PASS
- Delivery time excluded from X: PASS

#### Conclusion

The initial feature set excludes the target and suspected
post-outcome information. These features will be used as
candidates for cancellation-risk modeling.

The test dataset was not used for feature selection or audit.

#### Leakage Demonstration: Clean vs Leaky Model

A controlled experiment was conducted using the same stratified
train-test split (test_size=0.20, random_state=42).

| Model | Features | Test ROC-AUC |
|---|---|---:|
| Clean model | 9 candidate features | 0.7539 |
| Leaky model | 9 candidate features + refund_issued | 0.9958 |

- ROC-AUC inflation from leakage: +0.2419
- AUC assertions: PASS

##### Interpretation

Including refund_issued, a post-outcome feature, artificially
increased test ROC-AUC from 0.7539 to 0.9958.

This demonstrates how post-outcome information can create
misleadingly strong model performance.

The leaky model is used for audit demonstration only and must
not be used for production prediction.

---

## 3. Logistic Regression

Source report: `partB_logistic_regression.md`

### Part B — Logistic Regression Cancellation Classification

#### Dataset
- Training rows: 9568
- Testing rows: 2392
- Features: 9
- Target: cancelled
- Threshold: 0.5

#### Default Logistic Regression

##### Confusion Matrix
Rows = actual classes; columns = predicted classes.

```text
[[2232    3]
 [ 147   10]]
```

- Accuracy: 0.9373
- Precision: 0.7692
- Recall: 0.0637
- F1: 0.1176

#### Balanced Class-Weight Logistic Regression

##### Confusion Matrix
```text
[[1638  597]
 [  43  114]]
```

- Accuracy: 0.7324
- Precision: 0.1603
- Recall: 0.7261
- F1: 0.2627

#### Manual Metric Verification

Both models' precision, recall and F1 were calculated
directly from confusion-matrix cells and compared with
scikit-learn metric functions.

#### Five Test Order Predictions

For each order, the predicted class is determined by
whether the cancellation probability is at least 0.5.

#### Conclusion

Class weighting is used to give greater importance to
the minority cancellation class. Performance is compared
using accuracy, precision, recall and F1.


#### Manual Metric Verification Details

##### Default Model
- Manual Precision: 0.7692
- Manual Recall: 0.0637
- Manual F1: 0.1176
- Library and manual metrics matched: PASS

##### Balanced Model
- Manual Precision: 0.1603
- Manual Recall: 0.7261
- Manual F1: 0.2627
- Library and manual metrics matched: PASS

#### Five Test Order Predictions

```text
 order_id  actual_class  predicted_class  cancellation_probability
   100376             0                0                  0.021290
   105045             0                0                  0.232718
   105272             0                0                  0.015089
   104708             0                0                  0.007589
   101619             1                0                  0.455535
```

The predicted class is based on the 0.5 probability threshold.
A probability below 0.5 results in class 0, while a probability
of 0.5 or greater results in class 1.

---

## 4. Decision Tree and Pruning

Source report: `partB_decision_tree_pruning.md`

### Part B - Interpretable Decision Tree and Pruning

#### Dataset

- Training dataset: `data/train_imputed.csv`
- Test dataset: `data/test_imputed.csv`
- Training rows: 9568
- Test rows: 2392
- Target: `cancelled`
- Metric: Average Precision (PR-AUC)
- Preprocessing was fitted only on training data.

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

## 5. Imbalance Handling and Cross-Validation

Source report: `partB_imbalance_cv.md`

### Part B - Cancellation Risk Imbalance CV

#### Dataset

- Dataset: `data/train_imputed.csv`
- Training rows: 9568
- Features: 9
- Validation: Stratified 5-fold CV
- Shuffle: True
- Random state: 42
- Same folds used for all five approaches
- Test set was not used during model comparison
- SMOTE was applied only inside training folds

#### Class Distribution

- Negative class (0): 8942
- Positive class (1): 626
- Negative/positive ratio: 14.2843

#### Model Comparison

| Model                          |   Mean Precision |   Mean Recall |   Mean F1 |   Mean PR-AUC |   Mean ROC-AUC |   PR-AUC SD |
|:-------------------------------|-----------------:|--------------:|----------:|--------------:|---------------:|------------:|
| Logistic Regression - Default  |           0.5458 |        0.0575 |    0.1036 |        0.2733 |         0.7868 |      0.0377 |
| Logistic Regression - Balanced |           0.1588 |        0.7109 |    0.2595 |        0.2703 |         0.7852 |      0.0385 |
| Logistic Regression - SMOTE    |           0.1565 |        0.6997 |    0.2557 |        0.2689 |         0.7844 |      0.0387 |
| Random Forest - Balanced       |           0.3745 |        0.1390 |    0.2025 |        0.2182 |         0.7594 |      0.0291 |
| XGBoost - Weighted             |           0.2128 |        0.2333 |    0.2214 |        0.1866 |         0.7007 |      0.0330 |

#### Best Model

- Selected model: **Logistic Regression - Default**
- Mean CV PR-AUC: 0.2733
- PR-AUC standard deviation: 0.0377
- Selection criterion: highest mean CV PR-AUC

#### Near-Tie Assessment
The top two mean CV PR-AUC values differ by less than the larger of their fold PR-AUC standard deviations. The result is considered a near tie. The model with the highest mean CV PR-AUC is still selected.

#### Leakage and Resampling Controls
- The held-out test set was not used in this comparison.
- The same stratified folds were used for every approach.
- Preprocessing was fitted separately within each training fold.
- SMOTE was performed only inside the imbalanced-learn pipeline during training-fold fitting.
- Validation folds were never oversampled.
- PR-AUC refers to average precision.

---

## 6. Cancellation Model Comparison

Source report: `partB_cancel_model_comparison.md`

### Part B - Task 21: Cancellation Model Comparison

#### Dataset

- Training rows: 9568
- Validation rows: 1914
- Test rows: 2392
- Target: cancelled
- Test set: same 2,392 orders for all models

#### Business Cost

- False Negative cost: INR 120
- False Positive cost: INR 15
- Cost per 1000 orders = (FN x 120 + FP x 15) / N x 1000

#### Threshold Selection

| Model | Threshold | Selection Method |
|---|---:|---|
| Logistic Regression | 0.10 | Saved 5-fold OOF training cost-minimization threshold |
| XGBoost | 0.60 | Validation split cost minimization |
| Neural Network | 0.69 | Task 20 validation split cost minimization |

Test data was not used to select thresholds.

#### Test Results

|                     |   PR-AUC |   Precision |   Recall |        TN |       FP |      FN |      TP |   Cost INR per 1000 |   Threshold |
|:--------------------|---------:|------------:|---------:|----------:|---------:|--------:|--------:|--------------------:|------------:|
| Logistic Regression |   0.3308 |      0.2210 |   0.6178 | 1893.0000 | 342.0000 | 60.0000 | 97.0000 |           5154.6823 |      0.1000 |
| XGBoost             |   0.3256 |      0.2368 |   0.5414 | 1961.0000 | 274.0000 | 72.0000 | 85.0000 |           5330.2676 |      0.6000 |
| Neural Network      |   0.3398 |      0.2761 |   0.5223 | 2020.0000 | 215.0000 | 75.0000 | 82.0000 |           5110.7860 |      0.6900 |

#### Confusion Matrix Counts

| Model | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| Logistic Regression | 1893 | 342 | 60 | 97 |
| XGBoost | 1961 | 274 | 72 | 85 |
| Neural Network | 2020 | 215 | 75 | 82 |

#### Methodological Notes

- All models are evaluated on the same held-out test orders.
- PR-AUC is computed from predicted probabilities.
- Precision, recall, and business cost use each model's training-derived threshold.
- Logistic Regression uses the feature set and preprocessing from the threshold-tuning script.
- XGBoost uses the saved Task 16 pipeline.
- Neural Network uses the Task 20 saved checkpoint.
- XGBoost threshold selection uses a validation subset with a model fitted only on the remaining training subset.
- The neural checkpoint was selected using Task 20 validation PR-AUC; its threshold is selected on that same validation subset.
- Logistic Regression and XGBoost final models use all training rows. The neural checkpoint was trained on the Task 20 training subset.

#### Recommendation

Choose the model with the best test business cost while considering PR-AUC, recall, precision, interpretability, and operating complexity.

Logistic Regression is easier to explain and maintain. XGBoost can capture nonlinear patterns but has greater model complexity. The neural network adds training and deployment complexity and should be preferred only if its measured results justify that added burden.

Final model selection should be based on the measured results above, not accuracy alone.

---

## 7. Cost-Sensitive Threshold Tuning

Source report: `partB_cancel_threshold_tuning.md`

### Part B - Cancellation Risk Threshold Tuning by Business Cost

#### Dataset

- Training rows: 9568
- Test rows: 2392
- Target: cancelled
- Model: Default Logistic Regression
- Training threshold selection: Out-of-fold probabilities
- CV: Stratified 5-fold
- Shuffle: True
- Random state: 42

#### Business Cost Assumptions

- False Negative cost: INR 120
- False Positive cost: INR 15

Cost per 1000 orders:

Total cost = (120 x False Negatives + 15 x False Positives)
             / Number of orders x 1000

#### Threshold Sweep

Thresholds from 0.05 to 0.95 in increments of 0.01.

|   Threshold |      TN |      FP |     FN |     TP |   Total Cost INR |   Cost INR per 1000 Orders |
|------------:|--------:|--------:|-------:|-------:|-----------------:|---------------------------:|
|        0.05 | 5746.00 | 3196.00 | 141.00 | 485.00 |         64860.00 |                    6778.85 |
|        0.06 | 6285.00 | 2657.00 | 166.00 | 460.00 |         59775.00 |                    6247.39 |
|        0.07 | 6740.00 | 2202.00 | 195.00 | 431.00 |         56430.00 |                    5897.78 |
|        0.08 | 7042.00 | 1900.00 | 219.00 | 407.00 |         54780.00 |                    5725.33 |
|        0.09 | 7324.00 | 1618.00 | 247.00 | 379.00 |         53910.00 |                    5634.41 |
|        0.10 | 7542.00 | 1400.00 | 274.00 | 352.00 |         53880.00 |                    5631.27 |
|        0.11 | 7731.00 | 1211.00 | 301.00 | 325.00 |         54285.00 |                    5673.60 |
|        0.12 | 7880.00 | 1062.00 | 323.00 | 303.00 |         54690.00 |                    5715.93 |
|        0.13 | 8002.00 |  940.00 | 345.00 | 281.00 |         55500.00 |                    5800.59 |
|        0.14 | 8116.00 |  826.00 | 361.00 | 265.00 |         55710.00 |                    5822.53 |
|        0.15 | 8198.00 |  744.00 | 380.00 | 246.00 |         56760.00 |                    5932.27 |
|        0.16 | 8291.00 |  651.00 | 393.00 | 233.00 |         56925.00 |                    5949.52 |
|        0.17 | 8353.00 |  589.00 | 404.00 | 222.00 |         57315.00 |                    5990.28 |
|        0.18 | 8411.00 |  531.00 | 415.00 | 211.00 |         57765.00 |                    6037.31 |
|        0.19 | 8479.00 |  463.00 | 421.00 | 205.00 |         57465.00 |                    6005.96 |
|        0.20 | 8520.00 |  422.00 | 436.00 | 190.00 |         58650.00 |                    6129.81 |
|        0.21 | 8563.00 |  379.00 | 446.00 | 180.00 |         59205.00 |                    6187.81 |
|        0.22 | 8598.00 |  344.00 | 452.00 | 174.00 |         59400.00 |                    6208.19 |
|        0.23 | 8629.00 |  313.00 | 459.00 | 167.00 |         59775.00 |                    6247.39 |
|        0.24 | 8665.00 |  277.00 | 468.00 | 158.00 |         60315.00 |                    6303.83 |
|        0.25 | 8689.00 |  253.00 | 477.00 | 149.00 |         61035.00 |                    6379.08 |
|        0.26 | 8723.00 |  219.00 | 488.00 | 138.00 |         61845.00 |                    6463.73 |
|        0.27 | 8749.00 |  193.00 | 497.00 | 129.00 |         62535.00 |                    6535.85 |
|        0.28 | 8771.00 |  171.00 | 502.00 | 124.00 |         62805.00 |                    6564.07 |
|        0.29 | 8788.00 |  154.00 | 508.00 | 118.00 |         63270.00 |                    6612.67 |
|        0.30 | 8804.00 |  138.00 | 510.00 | 116.00 |         63270.00 |                    6612.67 |
|        0.31 | 8817.00 |  125.00 | 515.00 | 111.00 |         63675.00 |                    6655.00 |
|        0.32 | 8826.00 |  116.00 | 515.00 | 111.00 |         63540.00 |                    6640.89 |
|        0.33 | 8833.00 |  109.00 | 517.00 | 109.00 |         63675.00 |                    6655.00 |
|        0.34 | 8839.00 |  103.00 | 523.00 | 103.00 |         64305.00 |                    6720.84 |
|        0.35 | 8853.00 |   89.00 | 528.00 |  98.00 |         64695.00 |                    6761.60 |
|        0.36 | 8860.00 |   82.00 | 533.00 |  93.00 |         65190.00 |                    6813.34 |
|        0.37 | 8863.00 |   79.00 | 537.00 |  89.00 |         65625.00 |                    6858.80 |
|        0.38 | 8868.00 |   74.00 | 541.00 |  85.00 |         66030.00 |                    6901.13 |
|        0.39 | 8875.00 |   67.00 | 548.00 |  78.00 |         66765.00 |                    6977.95 |
|        0.40 | 8879.00 |   63.00 | 552.00 |  74.00 |         67185.00 |                    7021.84 |
|        0.41 | 8882.00 |   60.00 | 555.00 |  71.00 |         67500.00 |                    7054.77 |
|        0.42 | 8886.00 |   56.00 | 558.00 |  68.00 |         67800.00 |                    7086.12 |
|        0.43 | 8887.00 |   55.00 | 560.00 |  66.00 |         68025.00 |                    7109.64 |
|        0.44 | 8890.00 |   52.00 | 565.00 |  61.00 |         68580.00 |                    7167.64 |
|        0.45 | 8893.00 |   49.00 | 573.00 |  53.00 |         69495.00 |                    7263.27 |
|        0.46 | 8894.00 |   48.00 | 581.00 |  45.00 |         70440.00 |                    7362.04 |
|        0.47 | 8898.00 |   44.00 | 582.00 |  44.00 |         70500.00 |                    7368.31 |
|        0.48 | 8903.00 |   39.00 | 585.00 |  41.00 |         70785.00 |                    7398.10 |
|        0.49 | 8905.00 |   37.00 | 589.00 |  37.00 |         71235.00 |                    7445.13 |
|        0.50 | 8909.00 |   33.00 | 590.00 |  36.00 |         71295.00 |                    7451.40 |
|        0.51 | 8911.00 |   31.00 | 594.00 |  32.00 |         71745.00 |                    7498.43 |
|        0.52 | 8914.00 |   28.00 | 596.00 |  30.00 |         71940.00 |                    7518.81 |
|        0.53 | 8916.00 |   26.00 | 597.00 |  29.00 |         72030.00 |                    7528.22 |
|        0.54 | 8918.00 |   24.00 | 599.00 |  27.00 |         72240.00 |                    7550.17 |
|        0.55 | 8920.00 |   22.00 | 602.00 |  24.00 |         72570.00 |                    7584.66 |
|        0.56 | 8920.00 |   22.00 | 603.00 |  23.00 |         72690.00 |                    7597.20 |
|        0.57 | 8923.00 |   19.00 | 605.00 |  21.00 |         72885.00 |                    7617.58 |
|        0.58 | 8925.00 |   17.00 | 607.00 |  19.00 |         73095.00 |                    7639.53 |
|        0.59 | 8925.00 |   17.00 | 608.00 |  18.00 |         73215.00 |                    7652.07 |
|        0.60 | 8928.00 |   14.00 | 608.00 |  18.00 |         73170.00 |                    7647.37 |
|        0.61 | 8928.00 |   14.00 | 611.00 |  15.00 |         73530.00 |                    7684.99 |
|        0.62 | 8929.00 |   13.00 | 616.00 |  10.00 |         74115.00 |                    7746.13 |
|        0.63 | 8929.00 |   13.00 | 619.00 |   7.00 |         74475.00 |                    7783.76 |
|        0.64 | 8929.00 |   13.00 | 621.00 |   5.00 |         74715.00 |                    7808.84 |
|        0.65 | 8932.00 |   10.00 | 621.00 |   5.00 |         74670.00 |                    7804.14 |
|        0.66 | 8933.00 |    9.00 | 621.00 |   5.00 |         74655.00 |                    7802.57 |
|        0.67 | 8933.00 |    9.00 | 621.00 |   5.00 |         74655.00 |                    7802.57 |
|        0.68 | 8934.00 |    8.00 | 621.00 |   5.00 |         74640.00 |                    7801.00 |
|        0.69 | 8937.00 |    5.00 | 621.00 |   5.00 |         74595.00 |                    7796.30 |
|        0.70 | 8937.00 |    5.00 | 622.00 |   4.00 |         74715.00 |                    7808.84 |
|        0.71 | 8937.00 |    5.00 | 622.00 |   4.00 |         74715.00 |                    7808.84 |
|        0.72 | 8938.00 |    4.00 | 622.00 |   4.00 |         74700.00 |                    7807.27 |
|        0.73 | 8940.00 |    2.00 | 623.00 |   3.00 |         74790.00 |                    7816.68 |
|        0.74 | 8940.00 |    2.00 | 623.00 |   3.00 |         74790.00 |                    7816.68 |
|        0.75 | 8941.00 |    1.00 | 623.00 |   3.00 |         74775.00 |                    7815.11 |
|        0.76 | 8941.00 |    1.00 | 624.00 |   2.00 |         74895.00 |                    7827.65 |
|        0.77 | 8941.00 |    1.00 | 624.00 |   2.00 |         74895.00 |                    7827.65 |
|        0.78 | 8941.00 |    1.00 | 624.00 |   2.00 |         74895.00 |                    7827.65 |
|        0.79 | 8941.00 |    1.00 | 624.00 |   2.00 |         74895.00 |                    7827.65 |
|        0.80 | 8941.00 |    1.00 | 624.00 |   2.00 |         74895.00 |                    7827.65 |
|        0.81 | 8941.00 |    1.00 | 624.00 |   2.00 |         74895.00 |                    7827.65 |
|        0.82 | 8941.00 |    1.00 | 624.00 |   2.00 |         74895.00 |                    7827.65 |
|        0.83 | 8941.00 |    1.00 | 624.00 |   2.00 |         74895.00 |                    7827.65 |
|        0.84 | 8941.00 |    1.00 | 624.00 |   2.00 |         74895.00 |                    7827.65 |
|        0.85 | 8941.00 |    1.00 | 625.00 |   1.00 |         75015.00 |                    7840.20 |
|        0.86 | 8941.00 |    1.00 | 625.00 |   1.00 |         75015.00 |                    7840.20 |
|        0.87 | 8942.00 |    0.00 | 625.00 |   1.00 |         75000.00 |                    7838.63 |
|        0.88 | 8942.00 |    0.00 | 625.00 |   1.00 |         75000.00 |                    7838.63 |
|        0.89 | 8942.00 |    0.00 | 625.00 |   1.00 |         75000.00 |                    7838.63 |
|        0.90 | 8942.00 |    0.00 | 625.00 |   1.00 |         75000.00 |                    7838.63 |
|        0.91 | 8942.00 |    0.00 | 626.00 |   0.00 |         75120.00 |                    7851.17 |
|        0.92 | 8942.00 |    0.00 | 626.00 |   0.00 |         75120.00 |                    7851.17 |
|        0.93 | 8942.00 |    0.00 | 626.00 |   0.00 |         75120.00 |                    7851.17 |
|        0.94 | 8942.00 |    0.00 | 626.00 |   0.00 |         75120.00 |                    7851.17 |
|        0.95 | 8942.00 |    0.00 | 626.00 |   0.00 |         75120.00 |                    7851.17 |

#### Selected Threshold

- Selected threshold: 0.10
- Selection method: Lowest OOF business cost
- OOF cost per 1000 orders: INR 5631.27

#### Test Results at Selected Threshold

- Threshold: 0.10
- Confusion matrix: [[1893, 342], [60, 97]]
- Precision: 0.2210
- Recall: 0.6178
- Cost per 1000 orders: INR 5154.68

#### Test Results at Default Threshold 0.50

- Threshold: 0.50
- Confusion matrix: [[2229, 6], [144, 13]]
- Precision: 0.6842
- Recall: 0.0828
- Cost per 1000 orders: INR 7261.71

#### Business Cost Comparison

- Selected threshold test cost: INR 5154.68 per 1000 orders
- Default threshold test cost: INR 7261.71 per 1000 orders
- Test cost difference: INR 2107.02 per 1000 orders

#### Leakage Controls

- Threshold selected using out-of-fold training probabilities only.
- Test set was not used to select the threshold.
- Model fitted on the complete training set before test evaluation.
- Fixed selected threshold applied to test predictions.

#### Saved Threshold

- File: `models/cancel_threshold.json`

---

## 8. SHAP Explainability

Source report: `partB_cancel_shap_explanation.md`

### Task 15 — SHAP Explanation for Cancellation Risk
#### Model and evaluation
- Model: XGBoost binary tree classifier
- Explainer: SHAP TreeExplainer
- Positive class: cancelled = 1
- Test rows: 2392
- Test PR-AUC: 0.3222
- XGBoost raw output is the log-odds margin (predict with output_margin=True), not probability.
#### Global feature importance — top five
| Rank | Feature | Mean absolute SHAP value |
|---:|---|---:|
| 1 | numeric__distance_km | 0.576522 |
| 2 | numeric__order_value_inr | 0.569774 |
| 3 | numeric__rider_load | 0.519991 |
| 4 | categorical__payment_mode_cod | 0.418400 |
| 5 | categorical__promo_used_0 | 0.267357 |

#### Three individual test-order explanations
##### Highest predicted risk
- Test row index: 1222
- Actual cancellation label: 1
- Predicted cancellation probability: 0.9508
- Base value (log-odds): 0.084339
- Raw model output (log-odds margin): 2.961221
- Sum of SHAP values: 2.876883
- Base + SHAP sum: 2.961222
- Absolute difference: 0.0000009835
- Additivity assertion: PASSED (tolerance 1e-4)

Top three feature contributions:
| Feature | SHAP contribution | Direction |
|---|---:|---|
| numeric__rider_load | +1.189508 | Raises cancellation log-odds |
| categorical__payment_mode_cod | +0.861810 | Raises cancellation log-odds |
| numeric__order_value_inr | +0.747216 | Raises cancellation log-odds |

**Operations interpretation:** Operationally, numeric__rider_load, categorical__payment_mode_cod, numeric__order_value_inr push this order toward cancellation risk, and the model estimates a probability of 95.1%.

##### Near median predicted risk
- Test row index: 921
- Actual cancellation label: 0
- Predicted cancellation probability: 0.2257
- Base value (log-odds): 0.084339
- Raw model output (log-odds margin): -1.232854
- Sum of SHAP values: -1.317193
- Base + SHAP sum: -1.232854
- Absolute difference: 0.0000000298
- Additivity assertion: PASSED (tolerance 1e-4)

Top three feature contributions:
| Feature | SHAP contribution | Direction |
|---|---:|---|
| numeric__prep_time_min | -0.413652 | Lowers cancellation log-odds |
| categorical__payment_mode_cod | -0.312290 | Lowers cancellation log-odds |
| numeric__order_value_inr | -0.293043 | Lowers cancellation log-odds |

**Operations interpretation:** Operationally, numeric__prep_time_min, categorical__payment_mode_cod, numeric__order_value_inr reduce this order's cancellation risk, with the model estimating a probability of 22.6%.

##### Lowest predicted risk
- Test row index: 1063
- Actual cancellation label: 0
- Predicted cancellation probability: 0.0039
- Base value (log-odds): 0.084339
- Raw model output (log-odds margin): -5.538686
- Sum of SHAP values: -5.623026
- Base + SHAP sum: -5.538687
- Absolute difference: 0.0000014007
- Additivity assertion: PASSED (tolerance 1e-4)

Top three feature contributions:
| Feature | SHAP contribution | Direction |
|---|---:|---|
| numeric__distance_km | -1.830290 | Lowers cancellation log-odds |
| numeric__rider_load | -1.384252 | Lowers cancellation log-odds |
| numeric__order_value_inr | -1.205748 | Lowers cancellation log-odds |

**Operations interpretation:** Operationally, numeric__distance_km, numeric__rider_load, numeric__order_value_inr reduce this order's cancellation risk, with the model estimating a probability of 0.4%.
