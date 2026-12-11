
import torch
import torch.nn as nn
import sys
import joblib
import __main__
import pandas as pd
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
import copy
import numpy as np
from sklearn.metrics import average_precision_score

class CancelRiskMLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),

            nn.Linear(32, 1)
        )

        # He / Kaiming initialization for all Linear layers
        for layer in self.network:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(
                    layer.weight,
                    nonlinearity="relu"
                )
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        return self.network(x)


if __name__ == "__main__":
    input_dim = 39  # Temporary value for architecture verification

    model = CancelRiskMLP(input_dim)

    # Calculate expected parameter count
    expected = (
        (input_dim * 64 + 64) +  # Linear 1
        (64 * 2) +               # BatchNorm 1
        (64 * 32 + 32) +         # Linear 2
        (32 * 2) +               # BatchNorm 2
        (32 * 1 + 1)             # Output layer
    )

    actual = sum(p.numel() for p in model.parameters())

    print("MODEL ARCHITECTURE")
    print(model)
    print("Expected parameters:", expected)
    print("Actual parameters:", actual)

    assert expected == actual
    print("TASK 17 PARAMETER COUNT VERIFICATION PASSED")


# ============================================================
# TASK 18 - LOSS FUNCTION, CLASS WEIGHTING AND ADAM OPTIMIZER
# ============================================================

from partB_cancel_pipeline import build_cancel_features

# Make custom feature function available to joblib
__main__.build_cancel_features = build_cancel_features

# Load training dataset
train_df = pd.read_csv("data/train_imputed.csv")

y_train = train_df["cancelled"].astype("int64")

# Load saved cancellation pipeline
pipeline = joblib.load("models/cancel_pipeline.joblib")

# Apply feature engineering
X_features = pipeline.named_steps["build_features"].transform(
    train_df.drop(columns=["cancelled"])
)

# Apply preprocessing
X_train = pipeline.named_steps["preprocessor"].transform(
    X_features
)

# Convert sparse matrix to dense if needed
if hasattr(X_train, "toarray"):
    X_train = X_train.toarray()

# Convert data to PyTorch tensors
X_train_tensor = torch.tensor(
    X_train,
    dtype=torch.float32
)

y_train_tensor = torch.tensor(
    y_train.to_numpy(),
    dtype=torch.float32
).reshape(-1, 1)

# Input dimension from actual preprocessed data
input_dim = X_train_tensor.shape[1]

# Calculate class counts
positive_count = int(y_train.sum())
negative_count = int(len(y_train) - positive_count)

# Positive class weight = negatives / positives
pos_weight = torch.tensor(
    [negative_count / positive_count],
    dtype=torch.float32
)

# Initialize neural network
model = CancelRiskMLP(input_dim)

# Binary classification loss with class imbalance weighting
criterion = nn.BCEWithLogitsLoss(
    pos_weight=pos_weight
)

# Adam optimizer
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

print("\nTASK 18 - TRAINING CONFIGURATION")
print("Training rows:", len(train_df))
print("Input features:", input_dim)
print("Positive class count:", positive_count)
print("Negative class count:", negative_count)
print("Positive class weight:", pos_weight.item())
print("Loss function:", criterion)
print("Optimizer:", optimizer)

print("TASK 18 CONFIGURATION PASSED")


# ============================================================
# TASK 19 - STRATIFIED VALIDATION, DATALOADER AND TRAINING LOOP
# ============================================================

# Split row indices so the class proportions stay similar
indices = list(range(len(y_train)))

train_indices, val_indices = train_test_split(
    indices,
    test_size=0.20,
    random_state=42,
    stratify=y_train
)

# Convert indices into PyTorch tensors
train_idx_tensor = torch.tensor(train_indices, dtype=torch.long)
val_idx_tensor = torch.tensor(val_indices, dtype=torch.long)

# Create training and validation datasets
train_dataset = TensorDataset(
    X_train_tensor[train_idx_tensor],
    y_train_tensor[train_idx_tensor]
)

val_dataset = TensorDataset(
    X_train_tensor[val_idx_tensor],
    y_train_tensor[val_idx_tensor]
)

# DataLoader for training
train_loader = DataLoader(
    train_dataset,
    batch_size=256,
    shuffle=True
)

# DataLoader for validation
val_loader = DataLoader(
    val_dataset,
    batch_size=256,
    shuffle=False
)

print("\nTASK 19 - DATA SPLIT")
print("Training subset rows:", len(train_dataset))
print("Validation rows:", len(val_dataset))
print("Training batches:", len(train_loader))
print("Validation batches:", len(val_loader))

# One training epoch to verify the required loop
model.train()

for batch_X, batch_y in train_loader:

    # 1. Zero gradients
    optimizer.zero_grad()

    # 2. Forward pass
    logits = model(batch_X)

    # 3. Calculate loss
    loss = criterion(logits, batch_y)

    # 4. Backward pass
    loss.backward()

    # 5. Update model weights
    optimizer.step()

print("One training epoch completed.")
print("Last batch training loss:", loss.item())

# Evaluate on validation data without gradients
model.eval()

validation_losses = []
validation_logits = []

with torch.no_grad():
    for batch_X, batch_y in val_loader:

        logits = model(batch_X)

        val_loss = criterion(logits, batch_y)

        validation_losses.append(val_loss.item())
        validation_logits.append(logits)

mean_val_loss = sum(validation_losses) / len(validation_losses)

validation_logits = torch.cat(validation_logits, dim=0)

print("Validation logits shape:", validation_logits.shape)
print("Mean validation loss:", mean_val_loss)

print("TASK 19 TRAINING LOOP VERIFICATION PASSED")



# ============================================================
# TASK 20 - FULL TRAINING, EARLY STOPPING AND MODEL SAVING
# ============================================================

MAX_EPOCHS = 60
EARLY_STOPPING_PATIENCE = 8

# Fresh model for full training
model = CancelRiskMLP(input_dim)

criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=3
)

best_val_pr_auc = -1.0
epochs_without_improvement = 0
best_model_state = None

epoch_logs = []

for epoch in range(1, MAX_EPOCHS + 1):

    # ---------------- TRAINING ----------------
    model.train()

    total_train_loss = 0.0
    total_train_samples = 0

    for batch_X, batch_y in train_loader:

        optimizer.zero_grad()

        logits = model(batch_X)

        loss = criterion(logits, batch_y)

        loss.backward()

        optimizer.step()

        total_train_loss += loss.item() * len(batch_X)
        total_train_samples += len(batch_X)

    mean_train_loss = total_train_loss / total_train_samples

    # ---------------- VALIDATION ----------------
    model.eval()

    val_losses = []
    val_logits_all = []
    val_targets_all = []

    with torch.no_grad():

        for batch_X, batch_y in val_loader:

            logits = model(batch_X)

            val_loss = criterion(logits, batch_y)

            val_losses.append(val_loss.item())

            val_logits_all.append(logits.cpu())
            val_targets_all.append(batch_y.cpu())

    mean_val_loss = sum(val_losses) / len(val_losses)

    val_logits_all = torch.cat(val_logits_all).numpy().ravel()
    val_targets_all = torch.cat(val_targets_all).numpy().ravel()

    # Convert logits into probabilities
    val_probabilities = 1 / (1 + np.exp(-val_logits_all))

    # Validation PR-AUC (Average Precision)
    val_pr_auc = average_precision_score(
        val_targets_all,
        val_probabilities
    )

    # Scheduler adjusts LR based on validation PR-AUC
    scheduler.step(val_pr_auc)

    current_lr = optimizer.param_groups[0]["lr"]

    epoch_line = (
        f"Epoch {epoch:02d} | "
        f"Train Loss: {mean_train_loss:.4f} | "
        f"Val Loss: {mean_val_loss:.4f} | "
        f"Val PR-AUC: {val_pr_auc:.4f} | "
        f"LR: {current_lr:.6f}"
    )

    print(epoch_line)
    epoch_logs.append(epoch_line)

    # ---------------- BEST MODEL / EARLY STOPPING ----------------
    if val_pr_auc > best_val_pr_auc:

        best_val_pr_auc = val_pr_auc
        epochs_without_improvement = 0

        best_model_state = copy.deepcopy(model.state_dict())

        torch.save(
            best_model_state,
            "models/cancel_mlp.pt"
        )

    else:
        epochs_without_improvement += 1

    if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:

        print(
            f"Early stopping at epoch {epoch}. "
            f"Best validation PR-AUC: {best_val_pr_auc:.4f}"
        )

        break

# Restore best weights into current model
model.load_state_dict(best_model_state)
model.eval()

# ---------------- RELOAD VERIFICATION ----------------
with torch.no_grad():

    reference_logits = model(
        X_train_tensor[val_idx_tensor]
    ).cpu()

# Create a fresh model and load saved weights
reloaded_model = CancelRiskMLP(input_dim)

reloaded_model.load_state_dict(
    torch.load(
        "models/cancel_mlp.pt",
        map_location="cpu"
    )
)

reloaded_model.eval()

with torch.no_grad():

    reloaded_logits = reloaded_model(
        X_train_tensor[val_idx_tensor]
    ).cpu()

max_logit_difference = torch.max(
    torch.abs(reference_logits - reloaded_logits)
).item()

print("\nTASK 20 RELOAD VERIFICATION")
print("Best validation PR-AUC:", best_val_pr_auc)
print("Max logit difference:", max_logit_difference)

assert max_logit_difference <= 1e-6

# ---------------- SAVE REPORT ----------------
import os

os.makedirs("reports", exist_ok=True)
os.makedirs("models", exist_ok=True)

with open(
    "reports/partB_neural_challenger.md",
    "w",
    encoding="utf-8"
) as report:

    report.write("# Part B — Neural Network Challenger\n\n")
    report.write("## Training Configuration\n\n")
    report.write(f"- Maximum epochs: {MAX_EPOCHS}\n")
    report.write(f"- Early stopping patience: {EARLY_STOPPING_PATIENCE}\n")
    report.write("- Validation metric: PR-AUC (Average Precision)\n")
    report.write("- Optimizer: Adam\n")
    report.write("- Learning rate scheduler: ReduceLROnPlateau\n")
    report.write("- Batch size: 256\n")
    report.write("- Positive class weighting: BCEWithLogitsLoss\n\n")

    report.write("## Epoch Log\n\n")
    report.write("```text\n")

    for line in epoch_logs:
        report.write(line + "\n")

    report.write("```\n\n")
    report.write("## Best Model\n\n")
    report.write(f"- Best validation PR-AUC: {best_val_pr_auc:.6f}\n")
    report.write("- Saved model: `models/cancel_mlp.pt`\n")
    report.write(f"- Reload max logit difference: {max_logit_difference:.10f}\n")
    report.write("- Reload verification: PASSED\n")

print("Training report saved.")
print("Best model saved: models/cancel_mlp.pt")
print("TASK 20 TRAINING AND RELOAD VERIFICATION PASSED")
