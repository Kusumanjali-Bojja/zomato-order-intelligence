# Part B — Logistic Regression Cancellation Classification

## Dataset
- Training rows: 9568
- Testing rows: 2392
- Features: 9
- Target: cancelled
- Threshold: 0.5

## Default Logistic Regression

### Confusion Matrix
Rows = actual classes; columns = predicted classes.

```text
[[2232    3]
 [ 147   10]]
```

- Accuracy: 0.9373
- Precision: 0.7692
- Recall: 0.0637
- F1: 0.1176

## Balanced Class-Weight Logistic Regression

### Confusion Matrix
```text
[[1638  597]
 [  43  114]]
```

- Accuracy: 0.7324
- Precision: 0.1603
- Recall: 0.7261
- F1: 0.2627

## Manual Metric Verification

Both models' precision, recall and F1 were calculated
directly from confusion-matrix cells and compared with
scikit-learn metric functions.

## Five Test Order Predictions

For each order, the predicted class is determined by
whether the cancellation probability is at least 0.5.

## Conclusion

Class weighting is used to give greater importance to
the minority cancellation class. Performance is compared
using accuracy, precision, recall and F1.


## Manual Metric Verification Details

### Default Model
- Manual Precision: 0.7692
- Manual Recall: 0.0637
- Manual F1: 0.1176
- Library and manual metrics matched: PASS

### Balanced Model
- Manual Precision: 0.1603
- Manual Recall: 0.7261
- Manual F1: 0.2627
- Library and manual metrics matched: PASS

## Five Test Order Predictions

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
