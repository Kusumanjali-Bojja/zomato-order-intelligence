# Part B - Cancellation Model Comparison

## Task 21 - Model Comparison

### Evaluation Protocol

- Identical held-out test set: 2,392 orders.
- Positive cases: 157.
- Same fitted Stage 2 preprocessing.
- Classical threshold selected by training OOF cost.
- Neural threshold selected by validation cost.
- Both thresholds fixed before test evaluation.
- False negative cost: INR 120.
- False positive cost: INR 15.
- No model fitting or threshold tuning on test data.

### Test Results

| Metric | Logistic Regression | Neural Network |
|---|---:|---:|
| Threshold | 0.100000 | 0.710000 |
| PR-AUC | 0.331291 | 0.307021 |
| ROC-AUC | 0.808783 | 0.794591 |
| Accuracy | 0.832358 | 0.891722 |
| Precision | 0.220183 | 0.297619 |
| Recall | 0.611465 | 0.477707 |
| F1-score | 0.323777 | 0.366748 |
| Cost per 1,000 orders (INR) | 5192.307692 | 5223.662207 |

### Confusion Matrices

| Outcome | Logistic Regression | Neural Network |
|---|---:|---:|
| TN | 1895 | 2058 |
| FP | 340 | 177 |
| FN | 61 | 82 |
| TP | 96 | 75 |

### Operating Cost Comparison

- Neural minus classical cost per 1,000: INR 31.354515
- Neural minus classical PR-AUC: -0.024270

### Recommendation

Retain Logistic Regression as the production model selected by Stage 2 training-only cross-validation. On the shared test set, Logistic Regression achieves PR-AUC 0.3313, accuracy 0.8324, and cost INR 5192.31 per 1,000 orders. The neural challenger achieves PR-AUC 0.3070, accuracy 0.8917, and cost INR 5223.66. Logistic Regression has the lower observed operating cost. Logistic Regression offers simpler coefficient interpretation and deployment. Treat the test comparison as retrospective evidence, not a new model-selection procedure. Any production switch requires confirmation using independent validation data.

Word count: 81

### Limitations

- Neural validation was reused for early stopping and threshold selection.
- Fitted preprocessing includes neural validation rows.
- The classical and neural fitting budgets differ.
- The test set was evaluated in earlier project runs.
- The current comparison is an audit re-evaluation.
- Production model and threshold remain unchanged.
