
# Part B - Interpretable Decision Tree and Pruning

## Dataset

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

## Unpruned Decision Tree

- Criterion: Gini
- Maximum depth: None
- Minimum samples per leaf: 1
- Actual tree depth: 27
- Leaf nodes: 844
- Training PR-AUC: 1.000000
- Test PR-AUC: 0.086039
- Train-test gap: 0.913961

## Pruned Decision Tree

- Criterion: Gini
- Maximum depth: 4
- Minimum samples per leaf: 50
- Actual tree depth: 4
- Leaf nodes: 14
- Training PR-AUC: 0.201850
- Test PR-AUC: 0.203576
- Train-test gap: -0.001725

## Train-Test Gap Comparison

- Unpruned gap: 0.913961
- Pruned gap: -0.001725
- Gap reduction: 0.915686

Interpretation: Pruning reduced the train-test PR-AUC gap.

## Root Node Gini Impurity Verification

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

## Pruned Tree Rules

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

## Conclusion

The unpruned tree is allowed to grow without a depth limit and may fit training data very closely.

The pruned tree restricts complexity using `max_depth=4` and
`min_samples_leaf=50`.

Compare the training and test PR-AUC values and their gaps to
evaluate whether pruning improved generalization.
