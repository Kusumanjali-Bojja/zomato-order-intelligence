
"""Part B Tasks 17-20: train and verify the neural challenger."""

import copy
import hashlib
import json
import random
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cancel_mlp import (
    CancelRiskMLP,
    expected_parameter_count,
)


# ==================================================
# CONFIGURATION
# ==================================================

SEED = 42
BATCH_SIZE = 256
LEARNING_RATE = 0.001
MAX_EPOCHS = 60
EARLY_STOPPING_PATIENCE = 8
SCHEDULER_PATIENCE = 3
SCHEDULER_FACTOR = 0.5

DEVICE = torch.device("cpu")

TRAIN_PATH = ROOT / "data/train.csv"

PIPELINE_PATH = ROOT / "models/cancel_pipeline.joblib"
THRESHOLD_PATH = ROOT / "models/cancel_threshold.json"
MODEL_PATH = ROOT / "models/cancel_mlp.pt"

REPORT_PATH = ROOT / "reports/partB_neural_challenger.md"
METRICS_PATH = ROOT / "reports/partB_neural_metrics.json"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def transform_features(pipeline, frame):

    engineered = pipeline.named_steps[
        "build_features"
    ].transform(frame)

    encoded = pipeline.named_steps[
        "preprocessor"
    ].transform(engineered)

    if hasattr(encoded, "toarray"):
        encoded = encoded.toarray()

    encoded = np.asarray(encoded, dtype=np.float32)

    assert np.isfinite(encoded).all()

    return encoded


# ==================================================
# TASK 19: TRAINING AND EVALUATION
# ==================================================

def train_one_epoch(model, loader, criterion, optimizer):

    model.train()

    total_loss = 0.0
    total_samples = 0

    for batch_X, batch_y in loader:

        batch_X = batch_X.to(DEVICE)
        batch_y = batch_y.to(DEVICE)

        # 1. Zero gradients
        optimizer.zero_grad()

        # 2. Forward pass
        logits = model(batch_X)

        # 3. Calculate loss
        loss = criterion(logits, batch_y)

        assert torch.isfinite(loss)

        # 4. Backward pass
        loss.backward()

        # 5. Optimizer step
        optimizer.step()

        total_loss += loss.item() * len(batch_X)
        total_samples += len(batch_X)

    assert total_samples == len(loader.dataset)

    return total_loss / total_samples


def evaluate(model, loader, criterion):

    model.eval()

    total_loss = 0.0
    total_samples = 0

    probabilities = []
    targets = []

    with torch.no_grad():

        for batch_X, batch_y in loader:

            batch_X = batch_X.to(DEVICE)
            batch_y = batch_y.to(DEVICE)

            logits = model(batch_X)

            assert not logits.requires_grad

            loss = criterion(logits, batch_y)

            assert torch.isfinite(loss)

            probs = torch.sigmoid(logits)

            probabilities.append(
                probs.cpu().numpy().ravel()
            )

            targets.append(
                batch_y.cpu().numpy().ravel()
            )

            total_loss += loss.item() * len(batch_X)
            total_samples += len(batch_X)

    assert total_samples == len(loader.dataset)

    probabilities = np.concatenate(probabilities)
    targets = np.concatenate(targets)

    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()

    return {
        "loss": total_loss / total_samples,
        "pr_auc": float(
            average_precision_score(targets, probabilities)
        ),
        "probabilities": probabilities,
        "targets": targets,
    }


# ==================================================
# REPORT GENERATION
# ==================================================

def write_report(metrics, epoch_logs):

    lines = [
        "# Part B - Neural Network Challenger",
        "",
        "## Task 17 - Architecture and Parameter Count",
        "",
        f"- Input features: {metrics['input_dim']}",
        "- Hidden layers: 64 and 32",
        "- Batch normalization before both ReLU activations.",
        "- Output: one linear logit.",
        "- He/Kaiming initialization for all linear layers.",
        f"- Formula parameter count: {metrics['expected_parameters']}",
        f"- PyTorch parameter count: {metrics['actual_parameters']}",
        "- Parameter count equality: PASSED",
        "",
        "## Task 18 - Loss and Optimizer",
        "",
        "- Loss: BCEWithLogitsLoss",
        "- Optimizer: Adam",
        f"- Initial learning rate: {LEARNING_RATE}",
        f"- Training positive count: {metrics['positive_count']}",
        f"- Training negative count: {metrics['negative_count']}",
        f"- Positive class weight: {metrics['positive_weight']:.8f}",
        "",
        "## Task 19 - Data Split and Training Loop",
        "",
        f"- Seed: {SEED}",
        "- Device: CPU",
        "- Deterministic algorithms enabled.",
        f"- Training rows: {metrics['training_rows']}",
        f"- Validation rows: {metrics['validation_rows']}",
        f"- Batch size: {BATCH_SIZE}",
        "- Training shuffle: True",
        "- Validation shuffle: False",
        "- Stratified 80:20 split.",
        "- Five-step training loop verified.",
        "- Evaluation uses torch.no_grad().",
        "- Epoch losses are weighted by sample count.",
        "",
        "## Task 20 - Scheduler and Early Stopping",
        "",
        "- Scheduler: ReduceLROnPlateau",
        "- Scheduler mode: max",
        f"- Scheduler patience: {SCHEDULER_PATIENCE}",
        f"- Scheduler factor: {SCHEDULER_FACTOR}",
        f"- Maximum epochs: {MAX_EPOCHS}",
        f"- Early stopping patience: {EARLY_STOPPING_PATIENCE}",
        "- Monitoring metric: validation Average Precision (PR-AUC).",
        "",
        "| Epoch | Train Loss | Val Loss | Val PR-AUC | LR Used | Next LR |",
        "|---:|---:|---:|---:|---:|---:|",
    ]

    for row in epoch_logs:

        lines.append(
            f"| {row['epoch']} "
            f"| {row['train_loss']:.6f} "
            f"| {row['val_loss']:.6f} "
            f"| {row['val_pr_auc']:.6f} "
            f"| {row['lr_used']:.8f} "
            f"| {row['next_lr']:.8f} |"
        )

    lines.extend([
        "",
        "### Best Model and Checkpoint Verification",
        "",
        f"- Best epoch: {metrics['best_epoch']}",
        f"- Best validation PR-AUC: {metrics['best_val_pr_auc']:.6f}",
        f"- Epochs completed: {metrics['epochs_completed']}",
        f"- Early stopping triggered: {metrics['early_stopped']}",
        f"- Learning-rate reductions: {metrics['lr_reductions']}",
        "- Checkpoint: `models/cancel_mlp.pt`",
        f"- Checkpoint size: {metrics['model_size_bytes']} bytes",
        f"- Checkpoint SHA-256: `{metrics['model_sha256']}`",
        f"- Reload max logit difference: {metrics['reload_max_difference']:.10f}",
        "- Checkpoint reload verification: PASSED",
        "",
        "## Reproducibility and Limitations",
        "",
        f"- Stage 2 pipeline SHA-256: `{metrics['pipeline_sha256']}`",
        f"- Training data SHA-256: `{metrics['train_sha256']}`",
        "- Uses the same fitted Stage 2 preprocessing as required.",
        "- The preprocessing was fitted on the full Part A training set.",
        "- Neural validation therefore has unsupervised preprocessing overlap.",
        "- Positive class weights use only the neural fitting subset.",
        "- No test data was accessed during neural training.",
        "- Stage 2 production artifacts were not modified.",
        "",
        "## Task 21 - Model Comparison",
        "",
        "Pending validation-based threshold selection and test evaluation.",
        "",
    ])

    REPORT_PATH.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


# ==================================================
# MAIN TRAINING WORKFLOW
# ==================================================

def main():

    set_seed()

    print("=" * 65)
    print("PART B - CORRECTED NEURAL CHALLENGER")
    print("=" * 65)

    protected_paths = [
        PIPELINE_PATH,
        THRESHOLD_PATH,
        TRAIN_PATH,
    ]

    before = {
        path: sha256(path)
        for path in protected_paths
    }

    threshold_metadata = json.loads(
        THRESHOLD_PATH.read_text(encoding="utf-8")
    )

    assert (
        before[PIPELINE_PATH]
        == threshold_metadata["model_sha256"]
    )

    assert (
        before[TRAIN_PATH]
        == threshold_metadata["train_sha256"]
    )

    pipeline = joblib.load(PIPELINE_PATH)

    train = pd.read_csv(TRAIN_PATH)

    X = train.drop(columns=["cancelled"])
    y = train["cancelled"].astype(int).to_numpy()

    encoded = transform_features(pipeline, X)

    input_dim = encoded.shape[1]

    fit_idx, val_idx = train_test_split(
        np.arange(len(y)),
        test_size=0.20,
        random_state=SEED,
        stratify=y,
    )

    assert not set(fit_idx).intersection(val_idx)
    assert len(fit_idx) + len(val_idx) == len(y)

    X_fit = torch.tensor(
        encoded[fit_idx],
        dtype=torch.float32,
    )

    y_fit = torch.tensor(
        y[fit_idx],
        dtype=torch.float32,
    ).reshape(-1, 1)

    X_val = torch.tensor(
        encoded[val_idx],
        dtype=torch.float32,
    )

    y_val = torch.tensor(
        y[val_idx],
        dtype=torch.float32,
    ).reshape(-1, 1)

    positive_count = int(y_fit.sum().item())
    negative_count = len(y_fit) - positive_count

    pos_weight = torch.tensor(
        [negative_count / positive_count],
        dtype=torch.float32,
        device=DEVICE,
    )

    generator = torch.Generator()
    generator.manual_seed(SEED)

    train_loader = DataLoader(
        TensorDataset(X_fit, y_fit),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )

    val_loader = DataLoader(
        TensorDataset(X_val, y_val),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    # Task 17: Architecture

    model = CancelRiskMLP(input_dim).to(DEVICE)

    expected = expected_parameter_count(input_dim)
    actual = sum(p.numel() for p in model.parameters())

    assert expected == actual

    print("\nMODEL ARCHITECTURE")
    print(model)
    print("Expected parameters:", expected)
    print("Actual parameters:", actual)

    # Task 18: Loss and optimizer

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=pos_weight
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    # Task 20: Scheduler

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=SCHEDULER_FACTOR,
        patience=SCHEDULER_PATIENCE,
    )

    print("\nTRAINING CONFIGURATION")
    print("Input features:", input_dim)
    print("Training rows:", len(X_fit))
    print("Validation rows:", len(X_val))
    print("Positive weight:", pos_weight.item())
    print("Maximum epochs:", MAX_EPOCHS)

    best_val_pr_auc = -1.0
    best_epoch = 0
    best_model_state = None

    epochs_without_improvement = 0
    early_stopped = False
    lr_reductions = 0

    epoch_logs = []

    print("\nTRAINING STARTED")

    for epoch in range(1, MAX_EPOCHS + 1):

        lr_used = optimizer.param_groups[0]["lr"]

        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
        )

        val = evaluate(
            model,
            val_loader,
            criterion,
        )

        assert np.array_equal(
            val["targets"],
            y[val_idx],
        )

        val_pr_auc = val["pr_auc"]

        scheduler.step(val_pr_auc)

        next_lr = optimizer.param_groups[0]["lr"]

        if next_lr < lr_used:
            lr_reductions += 1

        epoch_logs.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val["loss"],
            "val_pr_auc": val_pr_auc,
            "lr_used": lr_used,
            "next_lr": next_lr,
        })

        print(
            f"Epoch {epoch:02d} | "
            f"Train Loss: {train_loss:.6f} | "
            f"Val Loss: {val['loss']:.6f} | "
            f"Val PR-AUC: {val_pr_auc:.6f} | "
            f"LR: {lr_used:.8f} -> {next_lr:.8f}"
        )

        if val_pr_auc > best_val_pr_auc:

            best_val_pr_auc = val_pr_auc
            best_epoch = epoch

            best_model_state = copy.deepcopy(
                model.state_dict()
            )

            epochs_without_improvement = 0

        else:

            epochs_without_improvement += 1

        if (
            epochs_without_improvement
            >= EARLY_STOPPING_PATIENCE
        ):

            early_stopped = True

            print(f"Early stopping at epoch {epoch}")

            break

    assert best_model_state is not None

    assert len(epoch_logs) <= MAX_EPOCHS

    # Restore the best checkpoint.

    model.load_state_dict(best_model_state)
    model.eval()

    with torch.no_grad():
        reference_logits = model(X_val).cpu()

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Save a temporary candidate before replacing the
    # existing checkpoint.

    with tempfile.TemporaryDirectory(
        dir=MODEL_PATH.parent
    ) as temp_dir:

        candidate_path = (
            Path(temp_dir) / "cancel_mlp.pt"
        )

        torch.save(
            model.state_dict(),
            candidate_path,
        )

        reloaded_model = CancelRiskMLP(
            input_dim
        ).to(DEVICE)

        reloaded_model.load_state_dict(
            torch.load(
                candidate_path,
                map_location="cpu",
                weights_only=True,
            )
        )

        reloaded_model.eval()

        with torch.no_grad():
            reloaded_logits = reloaded_model(
                X_val
            ).cpu()

        max_difference = torch.max(
            torch.abs(
                reference_logits - reloaded_logits
            )
        ).item()

        assert max_difference <= 1e-6

        assert candidate_path.stat().st_size < 25_000_000

        restored_val = evaluate(
            reloaded_model,
            val_loader,
            criterion,
        )

        assert abs(
            restored_val["pr_auc"] - best_val_pr_auc
        ) <= 1e-10

        after = {
            path: sha256(path)
            for path in protected_paths
        }

        assert before == after

        # Replace the old checkpoint only after validation.
        candidate_path.replace(MODEL_PATH)

    metrics = {
        "seed": SEED,
        "input_dim": input_dim,
        "expected_parameters": expected,
        "actual_parameters": actual,
        "training_rows": len(X_fit),
        "validation_rows": len(X_val),
        "positive_count": positive_count,
        "negative_count": negative_count,
        "positive_weight": pos_weight.item(),
        "best_epoch": best_epoch,
        "best_val_pr_auc": best_val_pr_auc,
        "epochs_completed": len(epoch_logs),
        "early_stopped": early_stopped,
        "lr_reductions": lr_reductions,
        "reload_max_difference": max_difference,
        "model_size_bytes": MODEL_PATH.stat().st_size,
        "model_sha256": sha256(MODEL_PATH),
        "pipeline_sha256": before[PIPELINE_PATH],
        "train_sha256": before[TRAIN_PATH],
        "test_accessed": False,
        "epoch_logs": epoch_logs,
    }

    write_report(metrics, epoch_logs)

    METRICS_PATH.write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    print("\nFINAL TRAINING RESULTS")
    print("Best epoch:", best_epoch)
    print("Best validation PR-AUC:", best_val_pr_auc)
    print("Epochs completed:", len(epoch_logs))
    print("Early stopping triggered:", early_stopped)
    print("Learning-rate reductions:", lr_reductions)
    print("Reload max logit difference:", max_difference)
    print("Model size:", MODEL_PATH.stat().st_size)
    print("Model SHA-256:", metrics["model_sha256"])

    print("\nCheckpoint reload: PASSED")
    print("Stage 2 artifacts unchanged: PASSED")
    print("Training dataset unchanged: PASSED")
    print("Test dataset accessed: NO")

    print("Report:", REPORT_PATH)
    print("Metrics:", METRICS_PATH)

    print("\nTASKS 17-20 TRAINING COMPLETE")


if __name__ == "__main__":
    main()
