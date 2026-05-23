"""
Shared utilities for training, evaluation, and result management.
"""

import json
import os
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import classification_report, confusion_matrix


# ── Label configuration (single source of truth) ──────────────────────────
LABEL_NAMES = {0: "Alzheimer's (A)", 1: "FTD (F)", 2: "Healthy (C)"}
N_CLASSES = 3


# ── Result directory management ───────────────────────────────────────────

def create_run_dir(results_root: str, model_arch: str, run_name: str | None = None) -> str:
    """Create and return a timestamped run directory under *results_root*.

    Structure: results/<run_name>/checkpoints/
                                 /plots/

    Args:
        results_root: Path to the top-level results/ directory.
        model_arch: Architecture key (e.g. "transformer_cnn").
        run_name: Optional custom name. If None, auto-generated.

    Returns:
        Absolute path to the created run directory.
    """
    if run_name is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_name = f"{model_arch}_{timestamp}"

    run_dir = os.path.join(results_root, run_name)
    os.makedirs(os.path.join(run_dir, "checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(run_dir, "plots"), exist_ok=True)
    return run_dir


# ── Early Stopping ────────────────────────────────────────────────────────

class EarlyStopping:
    """Stops training when validation loss stops improving.

    Args:
        patience: How many epochs to wait after last improvement.
        delta: Minimum change to qualify as an improvement.
        path: Path to save the best model checkpoint.
        verbose: Print a message on each improvement.
    """

    def __init__(self, patience=10, delta=0.0, path="best_model.pt", verbose=True):
        self.patience = patience
        self.delta = delta
        self.path = path
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf

    def __call__(self, val_loss, model, optimizer, epoch, train_loss, scheduler=None):
        """Check whether training should stop.

        Saves a full checkpoint (model + optimizer + metadata) when
        validation loss improves.
        """
        score = -val_loss

        if self.best_score is None:
            self.best_score = score
            self._save_checkpoint(val_loss, model, optimizer, epoch, train_loss, scheduler)
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                print(f"  EarlyStopping counter: {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self._save_checkpoint(val_loss, model, optimizer, epoch, train_loss, scheduler)
            self.counter = 0

    def _save_checkpoint(self, val_loss, model, optimizer, epoch, train_loss, scheduler=None):
        if self.verbose:
            print(f"  Validation loss decreased ({self.val_loss_min:.6f} → {val_loss:.6f}). Saving best model …")
        state = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": train_loss,
            "val_loss": val_loss,
        }
        if scheduler is not None:
            state["scheduler_state_dict"] = scheduler.state_dict()
        torch.save(state, self.path)
        self.val_loss_min = val_loss


# ── Training / evaluation loops ───────────────────────────────────────────

def augment_eeg(x, noise_factor=0.0, max_shift=0):
    # Augmentation disabled - was too aggressive for weak EEG signals
    # noise = torch.randn_like(x) * noise_factor
    # x_aug = x + noise
    # shift = torch.randint(-max_shift, max_shift, (1,)).item()
    # x_aug = torch.roll(x_aug, shifts=shift, dims=1)
    return x

def train_epoch(model, loader, criterion, optimizer, device, scheduler=None):
    """Run one training epoch. Returns (avg_loss, accuracy)."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for batch_idx, (batch_X, batch_y) in enumerate(loader):
        batch_X, batch_y = batch_X.to(device), batch_y.to(device)
        batch_X = augment_eeg(batch_X)

        optimizer.zero_grad()
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)

        loss.backward()

        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        total_loss += loss.item() * batch_X.size(0)
        _, predicted = outputs.max(1)
        total += batch_y.size(0)
        correct += predicted.eq(batch_y).sum().item()

    return total_loss / total, correct / total


def evaluate(model, loader, criterion, device, return_preds=False):
    """Evaluate the model. Returns (avg_loss, accuracy[, targets, preds])."""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    all_targets = []
    all_preds = []

    with torch.no_grad():
        for batch_X, batch_y in loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)

            total_loss += loss.item() * batch_X.size(0)
            _, predicted = outputs.max(1)

            total += batch_y.size(0)
            correct += predicted.eq(batch_y).sum().item()

            if return_preds:
                all_targets.extend(batch_y.cpu().numpy())
                all_preds.extend(predicted.cpu().numpy())

    avg_loss = total_loss / total
    acc = correct / total

    if return_preds:
        return avg_loss, acc, all_targets, all_preds
    return avg_loss, acc


# ── Plotting helpers ──────────────────────────────────────────────────────

def plot_losses(epochs_range, train_losses, val_losses, save_path):
    """Save a training/validation loss curve."""
    plt.figure(figsize=(10, 6))
    plt.plot(epochs_range, train_losses, label="Train Loss", linewidth=2)
    plt.plot(epochs_range, val_losses, label="Val Loss", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Saved loss plot → {save_path}")


def plot_accuracies(epochs_range, val_accs, test_accs, save_path):
    """Save a validation/test accuracy curve."""
    plt.figure(figsize=(10, 6))
    plt.plot(epochs_range, [a * 100 for a in val_accs], label="Val Accuracy", linewidth=2)
    plt.plot(epochs_range, [a * 100 for a in test_accs], label="Test Accuracy", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("Validation and Test Accuracy")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Saved accuracy plot → {save_path}")


def plot_confusion_matrix(y_true, y_pred, save_path, title="Confusion Matrix"):
    """Save a seaborn heatmap confusion matrix."""
    target_names = [LABEL_NAMES[i] for i in range(N_CLASSES)]
    cm = confusion_matrix(y_true, y_pred, labels=list(range(N_CLASSES)))

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=target_names, yticklabels=target_names)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Saved confusion matrix → {save_path}")


# ── Reports ───────────────────────────────────────────────────────────────

def save_classification_report(y_true, y_pred, save_path):
    """Generate and save a sklearn classification report to a text file."""
    target_names = [LABEL_NAMES[i] for i in range(N_CLASSES)]
    report = classification_report(
        y_true, y_pred,
        target_names=target_names,
        labels=list(range(N_CLASSES)),
        zero_division=0
    )
    with open(save_path, "w") as f:
        f.write(report)
    print(f"  Saved classification report → {save_path}")
    return report


def save_model_metadata(run_dir: str, **kwargs):
    """Save model architecture and training hyperparameters to JSON."""
    meta_path = os.path.join(run_dir, "model_metadata.json")
    # Convert non-serializable types
    serializable = {}
    for k, v in kwargs.items():
        if isinstance(v, (int, float, str, bool, list, dict, type(None))):
            serializable[k] = v
        else:
            serializable[k] = str(v)
    serializable["timestamp"] = datetime.now().isoformat()

    with open(meta_path, "w") as f:
        json.dump(serializable, f, indent=2)
    print(f"  Saved model metadata → {meta_path}")


def load_model_metadata(run_dir: str) -> dict:
    """Load model metadata from a run directory."""
    meta_path = os.path.join(run_dir, "model_metadata.json")
    with open(meta_path) as f:
        return json.load(f)
