
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import average_precision_score


# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from src.cancel_features import (
    TARGET,
    FEATURES,
    build_cancel_features,
)

from src.cancel_preprocessing import (
    make_cancel_preprocessor,
)


TRAIN_PATH = ROOT / "data" / "train.csv"
TEST_PATH = ROOT / "data" / "test.csv"
REPORT_PATH = ROOT / "reports" / "partB_decision_tree_pruning.md"


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

X_train = build_cancel_features(train_df)
y_train = train_df[TARGET].astype(int)

X_test = build_cancel_features(test_df)
y_test = test_df[TARGET].astype(int)

assert len(X_train) == 9568
assert len(X_test) == 2392

assert set(train_df["order_id"]).isdisjoint(
    test_df["order_id"]
)


print("=" * 60)
print("DECISION TREE - INTERPRETABILITY AND PRUNING")
print("=" * 60)

print("Training rows:", len(X_train))
print("Test rows:", len(X_test))
print("Training cancellation count:", int(y_train.sum()))
print("Test cancellation count:", int(y_test.sum()))


# --------------------------------------------------
# 3. PREPROCESSING
# --------------------------------------------------

preprocessor = make_cancel_preprocessor(
    linear=False
)

# Fit preprocessing on training data only.
X_train_transformed = preprocessor.fit_transform(X_train)

# Test data only receives the transformation.
X_test_transformed = preprocessor.transform(X_test)

feature_names = preprocessor.get_feature_names_out()

assert np.isfinite(X_train_transformed).all()
assert np.isfinite(X_test_transformed).all()

print("Training encoded shape:", X_train_transformed.shape)
print("Test encoded shape:", X_test_transformed.shape)
print("Missing-value verification: PASSED")



# --------------------------------------------------
# 4. UNPRUNED TREE
# --------------------------------------------------

unpruned_tree = DecisionTreeClassifier(
    criterion="gini",
    max_depth=None,
    min_samples_leaf=1,
    random_state=42,
)

unpruned_tree.fit(
    X_train_transformed,
    y_train,
)

unpruned_train_prob = unpruned_tree.predict_proba(
    X_train_transformed
)[:, 1]

unpruned_test_prob = unpruned_tree.predict_proba(
    X_test_transformed
)[:, 1]

unpruned_train_pr_auc = average_precision_score(
    y_train,
    unpruned_train_prob,
)

unpruned_test_pr_auc = average_precision_score(
    y_test,
    unpruned_test_prob,
)

unpruned_gap = (
    unpruned_train_pr_auc - unpruned_test_pr_auc
)

print("\nUNPRUNED TREE")
print("Tree depth:", unpruned_tree.get_depth())
print("Leaf nodes:", unpruned_tree.get_n_leaves())
print("Training PR-AUC:", round(unpruned_train_pr_auc, 4))
print("Test PR-AUC:", round(unpruned_test_pr_auc, 4))
print("Train-test gap:", round(unpruned_gap, 4))


# --------------------------------------------------
# 5. MANUAL ROOT GINI IMPURITY VERIFICATION
# --------------------------------------------------

class_counts = np.bincount(
    y_train.astype(int),
    minlength=2,
)

class_proportions = class_counts / class_counts.sum()

manual_root_gini = 1 - np.sum(
    class_proportions ** 2
)

library_root_gini = unpruned_tree.tree_.impurity[0]

print("\nROOT NODE GINI VERIFICATION")
print("Class counts:", class_counts)
print("Class proportions:", class_proportions)
print("Manual root Gini:", manual_root_gini)
print("Library root Gini:", library_root_gini)

assert abs(
    manual_root_gini - library_root_gini
) < 1e-9

print("Gini assertion passed!")


# --------------------------------------------------
# 6. PRUNED TREE
# --------------------------------------------------

pruned_tree = DecisionTreeClassifier(
    criterion="gini",
    max_depth=4,
    min_samples_leaf=50,
    random_state=42,
)

pruned_tree.fit(
    X_train_transformed,
    y_train,
)

pruned_train_prob = pruned_tree.predict_proba(
    X_train_transformed
)[:, 1]

pruned_test_prob = pruned_tree.predict_proba(
    X_test_transformed
)[:, 1]

pruned_train_pr_auc = average_precision_score(
    y_train,
    pruned_train_prob,
)

pruned_test_pr_auc = average_precision_score(
    y_test,
    pruned_test_prob,
)

pruned_gap = (
    pruned_train_pr_auc - pruned_test_pr_auc
)

print("\nPRUNED TREE")
print("Tree depth:", pruned_tree.get_depth())
print("Leaf nodes:", pruned_tree.get_n_leaves())
print("Training PR-AUC:", round(pruned_train_pr_auc, 4))
print("Test PR-AUC:", round(pruned_test_pr_auc, 4))
print("Train-test gap:", round(pruned_gap, 4))


# --------------------------------------------------
# 7. GAP COMPARISON
# --------------------------------------------------

gap_change = unpruned_gap - pruned_gap

print("\nTRAIN-TEST GAP COMPARISON")
print("Unpruned gap:", round(unpruned_gap, 4))
print("Pruned gap:", round(pruned_gap, 4))
print("Gap reduction:", round(gap_change, 4))

if gap_change > 0:
    gap_interpretation = (
        "Pruning reduced the train-test PR-AUC gap."
    )
elif gap_change < 0:
    gap_interpretation = (
        "Pruning increased the train-test PR-AUC gap."
    )
else:
    gap_interpretation = (
        "Pruning did not change the train-test PR-AUC gap."
    )

print(gap_interpretation)


# --------------------------------------------------
# 8. EXPORT PRUNED TREE RULES
# --------------------------------------------------

tree_rules = export_text(
    pruned_tree,
    feature_names=list(feature_names),
    max_depth=4,
)

print("\nPRUNED TREE RULES")
print(tree_rules)


# --------------------------------------------------
# 9. SAVE REPORT
# --------------------------------------------------

report = f"""
# Part B - Interpretable Decision Tree and Pruning

## Dataset

- Training dataset: `data/train.csv`
- Test dataset: `data/test.csv`
- Training rows: {len(X_train)}
- Test rows: {len(X_test)}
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
- Actual tree depth: {unpruned_tree.get_depth()}
- Leaf nodes: {unpruned_tree.get_n_leaves()}
- Training PR-AUC: {unpruned_train_pr_auc:.6f}
- Test PR-AUC: {unpruned_test_pr_auc:.6f}
- Train-test gap: {unpruned_gap:.6f}

## Pruned Decision Tree

- Criterion: Gini
- Maximum depth: 4
- Minimum samples per leaf: 50
- Actual tree depth: {pruned_tree.get_depth()}
- Leaf nodes: {pruned_tree.get_n_leaves()}
- Training PR-AUC: {pruned_train_pr_auc:.6f}
- Test PR-AUC: {pruned_test_pr_auc:.6f}
- Train-test gap: {pruned_gap:.6f}

## Train-Test Gap Comparison

- Unpruned gap: {unpruned_gap:.6f}
- Pruned gap: {pruned_gap:.6f}
- Gap reduction: {gap_change:.6f}

Interpretation: {gap_interpretation}

## Root Node Gini Impurity Verification

Training class counts:

- Non-cancelled: {class_counts[0]}
- Cancelled: {class_counts[1]}

Class proportions:

- Non-cancelled: {class_proportions[0]:.10f}
- Cancelled: {class_proportions[1]:.10f}

Manual root impurity: {manual_root_gini:.12f}

Library root impurity: {library_root_gini:.12f}

Absolute difference: {abs(manual_root_gini - library_root_gini):.12f}

Assertion tolerance: 1e-9

Assertion passed: manual and library Gini impurity match.

## Pruned Tree Rules

Rules exported with maximum display depth of 4:

```text
{tree_rules}
```

## Conclusion

The unpruned tree is allowed to grow without a depth limit and may fit training data very closely.

The pruned tree restricts complexity using `max_depth=4` and
`min_samples_leaf=50`.

Compare the training and test PR-AUC values and their gaps to
evaluate whether pruning improved generalization.
"""

REPORT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True,
)

REPORT_PATH.write_text(
    report,
    encoding="utf-8",
)

print("\nReport saved to:")
print(REPORT_PATH)
