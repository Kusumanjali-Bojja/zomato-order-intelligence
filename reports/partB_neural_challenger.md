# Part B - Neural Network Challenger

## Task 17 - Architecture and Parameter Count

- Input features: 34
- Hidden layers: 64 and 32
- Batch normalization before both ReLU activations.
- Output: one linear logit.
- He/Kaiming initialization for all linear layers.
- Formula parameter count: 4545
- PyTorch parameter count: 4545
- Parameter count equality: PASSED

## Task 18 - Loss and Optimizer

- Loss: BCEWithLogitsLoss
- Optimizer: Adam
- Initial learning rate: 0.001
- Training positive count: 501
- Training negative count: 7153
- Positive class weight: 14.27744484

## Task 19 - Data Split and Training Loop

- Seed: 42
- Device: CPU
- Deterministic algorithms enabled.
- Training rows: 7654
- Validation rows: 1914
- Batch size: 256
- Training shuffle: True
- Validation shuffle: False
- Stratified 80:20 split.
- Five-step training loop verified.
- Evaluation uses torch.no_grad().
- Epoch losses are weighted by sample count.

## Task 20 - Scheduler and Early Stopping

- Scheduler: ReduceLROnPlateau
- Scheduler mode: max
- Scheduler patience: 3
- Scheduler factor: 0.5
- Maximum epochs: 60
- Early stopping patience: 8
- Monitoring metric: validation Average Precision (PR-AUC).

| Epoch | Train Loss | Val Loss | Val PR-AUC | LR Used | Next LR |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.265843 | 1.132335 | 0.176366 | 0.00100000 | 0.00100000 |
| 2 | 1.112057 | 1.083812 | 0.216258 | 0.00100000 | 0.00100000 |
| 3 | 1.062819 | 1.060114 | 0.237915 | 0.00100000 | 0.00100000 |
| 4 | 1.039920 | 1.043977 | 0.255244 | 0.00100000 | 0.00100000 |
| 5 | 1.019252 | 1.038526 | 0.266383 | 0.00100000 | 0.00100000 |
| 6 | 1.000117 | 1.031835 | 0.273427 | 0.00100000 | 0.00100000 |
| 7 | 0.985955 | 1.026859 | 0.276245 | 0.00100000 | 0.00100000 |
| 8 | 0.971354 | 1.030054 | 0.276725 | 0.00100000 | 0.00100000 |
| 9 | 0.964687 | 1.027183 | 0.281644 | 0.00100000 | 0.00100000 |
| 10 | 0.953833 | 1.037876 | 0.276249 | 0.00100000 | 0.00100000 |
| 11 | 0.945941 | 1.035859 | 0.278740 | 0.00100000 | 0.00100000 |
| 12 | 0.938839 | 1.046704 | 0.276178 | 0.00100000 | 0.00100000 |
| 13 | 0.921751 | 1.047465 | 0.274791 | 0.00100000 | 0.00050000 |
| 14 | 0.912017 | 1.060285 | 0.276974 | 0.00050000 | 0.00050000 |
| 15 | 0.908812 | 1.060300 | 0.274188 | 0.00050000 | 0.00050000 |
| 16 | 0.907918 | 1.058286 | 0.274892 | 0.00050000 | 0.00050000 |
| 17 | 0.899095 | 1.068146 | 0.268558 | 0.00050000 | 0.00025000 |

### Best Model and Checkpoint Verification

- Best epoch: 9
- Best validation PR-AUC: 0.281644
- Epochs completed: 17
- Early stopping triggered: True
- Learning-rate reductions: 2
- Checkpoint: `models/cancel_mlp.pt`
- Checkpoint size: 24821 bytes
- Checkpoint SHA-256: `fc1c33ca20aa45329b2c1cac3ce38e5d6ce2b2f68cbda13bb468e5c201211713`
- Reload max logit difference: 0.0000000000
- Checkpoint reload verification: PASSED

## Reproducibility and Limitations

- Stage 2 pipeline SHA-256: `14c1a482ae52532801bcb0a4bd7211451761a391e509ec4016be059c52ebe601`
- Training data SHA-256: `36d96ffe54cd047906ccdbb84b6eac932f3fd67033a5465f75761f3c2a9b60ef`
- Uses the same fitted Stage 2 preprocessing as required.
- The preprocessing was fitted on the full Part A training set.
- Neural validation therefore has unsupervised preprocessing overlap.
- Positive class weights use only the neural fitting subset.
- No test data was accessed during neural training.
- Stage 2 production artifacts were not modified.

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
