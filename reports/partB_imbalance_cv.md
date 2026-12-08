# Part B - Cancellation Risk Imbalance CV

## Dataset

- Dataset: `data/train_imputed.csv`
- Training rows: 9568
- Features: 9
- Validation: Stratified 5-fold CV
- Shuffle: True
- Random state: 42
- Same folds used for all five approaches
- Test set was not used during model comparison
- SMOTE was applied only inside training folds

## Class Distribution

- Negative class (0): 8942
- Positive class (1): 626
- Negative/positive ratio: 14.2843

## Model Comparison

| Model                          |   Mean Precision |   Mean Recall |   Mean F1 |   Mean PR-AUC |   Mean ROC-AUC |   PR-AUC SD |
|:-------------------------------|-----------------:|--------------:|----------:|--------------:|---------------:|------------:|
| Logistic Regression - Default  |           0.5458 |        0.0575 |    0.1036 |        0.2733 |         0.7868 |      0.0377 |
| Logistic Regression - Balanced |           0.1588 |        0.7109 |    0.2595 |        0.2703 |         0.7852 |      0.0385 |
| Logistic Regression - SMOTE    |           0.1565 |        0.6997 |    0.2557 |        0.2689 |         0.7844 |      0.0387 |
| Random Forest - Balanced       |           0.3745 |        0.1390 |    0.2025 |        0.2182 |         0.7594 |      0.0291 |
| XGBoost - Weighted             |           0.2128 |        0.2333 |    0.2214 |        0.1866 |         0.7007 |      0.0330 |

## Best Model

- Selected model: **Logistic Regression - Default**
- Mean CV PR-AUC: 0.2733
- PR-AUC standard deviation: 0.0377
- Selection criterion: highest mean CV PR-AUC

## Near-Tie Assessment
The top two mean CV PR-AUC values differ by less than the larger of their fold PR-AUC standard deviations. The result is considered a near tie. The model with the highest mean CV PR-AUC is still selected.

## Leakage and Resampling Controls
- The held-out test set was not used in this comparison.
- The same stratified folds were used for every approach.
- Preprocessing was fitted separately within each training fold.
- SMOTE was performed only inside the imbalanced-learn pipeline during training-fold fitting.
- Validation folds were never oversampled.
- PR-AUC refers to average precision.