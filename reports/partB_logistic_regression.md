# Part B - Logistic Regression Cancellation Classification

## Dataset and methodology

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

## Model comparison

| Model                        |   TN |   FP |   FN |   TP |   Accuracy |   Precision |   Recall |       F1 |   PR-AUC |   ROC-AUC |   Cost per 1000 |
|:-----------------------------|-----:|-----:|-----:|-----:|-----------:|------------:|---------:|---------:|---------:|----------:|----------------:|
| Default Logistic Regression  | 2229 |    6 |  144 |   13 |   0.937291 |    0.684211 | 0.082803 | 0.147727 | 0.331291 |  0.808783 |     7261.705686 |
| Balanced Logistic Regression | 1646 |  589 |   45 |  112 |   0.734950 |    0.159772 | 0.713376 | 0.261072 | 0.326799 |  0.808498 |     5951.086957 |

## Default Logistic Regression

Confusion matrix: rows actual, columns predicted.

```text
[[2229    6]
 [ 144   13]]
```

### Manual metric verification

- Accuracy: (2229 + 13) / 2392 = 0.937291
- Precision: 13 / (13 + 6) = 0.684211
- Recall: 13 / (13 + 144) = 0.082803
- F1: (2 x 13) / (2 x 13 + 6 + 144) = 0.147727
- All manual metric assertions: PASSED

## Balanced Logistic Regression

Confusion matrix: rows actual, columns predicted.

```text
[[1646  589]
 [  45  112]]
```

### Manual metric verification

- Accuracy: (1646 + 112) / 2392 = 0.734950
- Precision: 112 / (112 + 589) = 0.159772
- Recall: 112 / (112 + 45) = 0.713376
- F1: (2 x 112) / (2 x 112 + 589 + 45) = 0.261072
- All manual metric assertions: PASSED

## Five test order predictions

|      order_id |   actual |   default_probability |   default_prediction |   balanced_probability |   balanced_prediction |
|--------------:|---------:|----------------------:|---------------------:|-----------------------:|----------------------:|
| 100376.000000 | 0.000000 |              0.016224 |             0.000000 |               0.193504 |              0.000000 |
| 105045.000000 | 0.000000 |              0.264870 |             0.000000 |               0.833168 |              1.000000 |
| 105272.000000 | 0.000000 |              0.011280 |             0.000000 |               0.144087 |              0.000000 |
| 104708.000000 | 0.000000 |              0.008522 |             0.000000 |               0.114974 |              0.000000 |
| 101619.000000 | 1.000000 |              0.514613 |             1.000000 |               0.935116 |              1.000000 |

## Interpretation

- Default recall: 0.082803
- Balanced recall: 0.713376
- Default false negatives: 144
- Balanced false negatives: 45
- Class weighting increases the importance of cancellation cases.
- Accuracy alone is insufficient for this imbalanced problem.
- Business cost uses INR 120 per FN and INR 15 per FP.
- Final model selection will use training cross-validation.
- These results are audit re-evaluations of a previously examined test set.
