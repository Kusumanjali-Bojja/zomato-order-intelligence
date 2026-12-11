
# Part B - Task 21: Cancellation Model Comparison

## Dataset

- Training rows: 9568
- Validation rows: 1914
- Test rows: 2392
- Target: cancelled
- Test set: same 2,392 orders for all models

## Business Cost

- False Negative cost: INR 120
- False Positive cost: INR 15
- Cost per 1000 orders = (FN x 120 + FP x 15) / N x 1000

## Threshold Selection

| Model | Threshold | Selection Method |
|---|---:|---|
| Logistic Regression | 0.10 | Saved 5-fold OOF training cost-minimization threshold |
| XGBoost | 0.60 | Validation split cost minimization |
| Neural Network | 0.69 | Task 20 validation split cost minimization |

Test data was not used to select thresholds.

## Test Results

|                     |   PR-AUC |   Precision |   Recall |        TN |       FP |      FN |      TP |   Cost INR per 1000 |   Threshold |
|:--------------------|---------:|------------:|---------:|----------:|---------:|--------:|--------:|--------------------:|------------:|
| Logistic Regression |   0.3308 |      0.2210 |   0.6178 | 1893.0000 | 342.0000 | 60.0000 | 97.0000 |           5154.6823 |      0.1000 |
| XGBoost             |   0.3256 |      0.2368 |   0.5414 | 1961.0000 | 274.0000 | 72.0000 | 85.0000 |           5330.2676 |      0.6000 |
| Neural Network      |   0.3398 |      0.2761 |   0.5223 | 2020.0000 | 215.0000 | 75.0000 | 82.0000 |           5110.7860 |      0.6900 |

## Confusion Matrix Counts

| Model | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| Logistic Regression | 1893 | 342 | 60 | 97 |
| XGBoost | 1961 | 274 | 72 | 85 |
| Neural Network | 2020 | 215 | 75 | 82 |

## Methodological Notes

- All models are evaluated on the same held-out test orders.
- PR-AUC is computed from predicted probabilities.
- Precision, recall, and business cost use each model's training-derived threshold.
- Logistic Regression uses the feature set and preprocessing from the threshold-tuning script.
- XGBoost uses the saved Task 16 pipeline.
- Neural Network uses the Task 20 saved checkpoint.
- XGBoost threshold selection uses a validation subset with a model fitted only on the remaining training subset.
- The neural checkpoint was selected using Task 20 validation PR-AUC; its threshold is selected on that same validation subset.
- Logistic Regression and XGBoost final models use all training rows. The neural checkpoint was trained on the Task 20 training subset.

## Recommendation

Choose the model with the best test business cost while considering PR-AUC, recall, precision, interpretability, and operating complexity.

Logistic Regression is easier to explain and maintain. XGBoost can capture nonlinear patterns but has greater model complexity. The neural network adds training and deployment complexity and should be preferred only if its measured results justify that added burden.

Final model selection should be based on the measured results above, not accuracy alone.
