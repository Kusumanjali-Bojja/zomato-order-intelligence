
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    recall_score,
    precision_score,
    confusion_matrix
)

# Step 1: Load the training dataset
df = pd.read_csv("data/train_imputed.csv")

# Step 2: Identify the target
y = df["cancelled"]

# Step 3: Calculate class distribution
counts = y.value_counts().sort_index()
percentages = y.value_counts(normalize=True).sort_index() * 100

majority_count = counts[0]
minority_count = counts[1]
imbalance_ratio = majority_count / minority_count

# Step 4: Create a naive baseline
# The baseline predicts every order as not cancelled
y_pred = [0] * len(y)

accuracy = accuracy_score(y, y_pred)
recall = recall_score(y, y_pred, zero_division=0)
precision = precision_score(y, y_pred, zero_division=0)
cm = confusion_matrix(y, y_pred, labels=[0, 1])

# Step 5: Print results
print("=" * 50)
print("CANCELLATION-RISK CLASSIFICATION AUDIT")
print("=" * 50)

print("\nDataset shape:", df.shape)

print("\nClass counts:")
print(counts)

print("\nClass percentages:")
print(percentages.round(2))

print("\nImbalance ratio (majority / minority):")
print(round(imbalance_ratio, 2))

print("\nNAIVE BASELINE METRICS")
print("Accuracy:", round(accuracy * 100, 2), "%")
print("Cancellation Recall:", round(recall, 4))
print("Cancellation Precision:", round(precision, 4))

print("\nConfusion Matrix:")
print(cm)

# Step 6: Save the findings in a Markdown report
report = f"""
# Part B — Cancellation-Risk Classification Audit

## Dataset
- Dataset: `data/train_imputed.csv`
- Rows: {len(df)}
- Columns: {df.shape[1]}
- Target: `cancelled`

## Class Distribution

| Outcome | Count | Percentage |
|---|---:|---:|
| Not cancelled (0) | {counts[0]} | {percentages[0]:.2f}% |
| Cancelled (1) | {counts[1]} | {percentages[1]:.2f}% |

- Imbalance ratio: {imbalance_ratio:.2f}:1

## Naive Baseline

The baseline predicts every order as not cancelled.

| Metric | Result |
|---|---:|
| Accuracy | {accuracy * 100:.2f}% |
| Cancellation Recall | {recall:.4f} |
| Cancellation Precision | {precision:.4f} |

## Confusion Matrix

Rows represent actual classes; columns represent predicted classes.
Order: [Not cancelled, Cancelled]

```text
{cm}
```

## Findings

The cancellation class represents only {percentages[1]:.2f}% of the training data.
The majority class is {imbalance_ratio:.2f} times larger than the minority class.

The naive baseline achieves {accuracy * 100:.2f}% accuracy but has
zero cancellation recall and therefore misses every cancelled order.

Accuracy alone is not sufficient for this business problem.
Further models should be evaluated using cancellation recall,
precision, F1-score, confusion matrix, and business cost.

## Data Safety

This audit uses the training dataset only.
The test dataset has not been used for model selection.
"""

with open("reports/partB_cancel_risk_audit.md", "w", encoding="utf-8") as f:
    f.write(report)

print("\nReport saved to reports/partB_cancel_risk_audit.md")
