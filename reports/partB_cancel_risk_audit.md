
# Part B — Cancellation-Risk Classification Audit

## Dataset
- Dataset: `data/train_imputed.csv`
- Rows: 9568
- Columns: 17
- Target: `cancelled`

## Class Distribution

| Outcome | Count | Percentage |
|---|---:|---:|
| Not cancelled (0) | 8942 | 93.46% |
| Cancelled (1) | 626 | 6.54% |

- Imbalance ratio: 14.28:1

## Naive Baseline

The baseline predicts every order as not cancelled.

| Metric | Result |
|---|---:|
| Accuracy | 93.46% |
| Cancellation Recall | 0.0000 |
| Cancellation Precision | 0.0000 |

## Confusion Matrix

Rows represent actual classes; columns represent predicted classes.
Order: [Not cancelled, Cancelled]

```text
[[8942    0]
 [ 626    0]]
```

## Findings

The cancellation class represents only 6.54% of the training data.
The majority class is 14.28 times larger than the minority class.

The naive baseline achieves 93.46% accuracy but has
zero cancellation recall and therefore misses every cancelled order.

Accuracy alone is not sufficient for this business problem.
Further models should be evaluated using cancellation recall,
precision, F1-score, confusion matrix, and business cost.

## Data Safety

This audit uses the training dataset only.
The test dataset has not been used for model selection.
