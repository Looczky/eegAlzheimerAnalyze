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
import torch.functional as F
from sklearn.metrics import classification_report, confusion_matrix
import argparse
import math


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


class EarlyStoppingF1:
    """Stops training when validation Macro F1 stops improving.

    Args:
        patience: How many epochs to wait after last improvement.
        delta: Minimum change to qualify as an improvement (e.g., 0.001 for 0.1%).
        path: Path to save the best model checkpoint.
        verbose: Print a message on each improvement.
    """

    def __init__(self, patience=10, delta=0.001, path="best_model.pt", verbose=True):
        self.patience = patience
        self.delta = delta
        self.path = path
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_metric = -np.inf  # Initialize with negative infinity for maximization

    def __call__(self, val_f1, model, optimizer, epoch, train_loss, scheduler=None):
        """Check whether training should stop.

        Saves a full checkpoint when validation F1 improves.
        """
        score = val_f1

        if self.best_score is None:
            self.best_score = score
            self._save_checkpoint(val_f1, model, optimizer, epoch, train_loss, scheduler)
        elif score <= self.best_score + self.delta:
            # If score is not better than best_score + delta
            self.counter += 1
            if self.verbose:
                print(f"  EarlyStopping counter: {self.counter}/{self.patience} (Current F1: {score:.4f})")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            # If score improved significantly
            self.best_score = score
            self._save_checkpoint(val_f1, model, optimizer, epoch, train_loss, scheduler)
            self.counter = 0

    def _save_checkpoint(self, val_f1, model, optimizer, epoch, train_loss, scheduler=None):
        if self.verbose:
            print(f"  Validation Macro F1 improved ({self.best_metric:.6f} → {val_f1:.6f}). Saving best model …")
        state = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": train_loss,
            "val_f1": val_f1, # Saving F1 instead of loss
        }
        if scheduler is not None:
            state["scheduler_state_dict"] = scheduler.state_dict()
        torch.save(state, self.path)
        self.best_metric = val_f1

# ── Training / evaluation loops ───────────────────────────────────────────


class EEGAugment:
    def __init__(self):
        self._pipeline = []
        self._p = {}        # stores p per augmentation name
        self._cfg = {}      # stores extra params like std, max_shift

    def with_gaussian_noise(self, p=0.7, std=0.005):
        self._p['gaussian_noise']   = p
        self._cfg['noise_std']      = std
        self._pipeline.append('gaussian_noise')
        return self

    def with_channel_dropout(self, p=0.2, drop_prob=0.05):
        self._p['channel_dropout']  = p
        self._cfg['drop_prob']      = drop_prob
        self._pipeline.append('channel_dropout')
        return self

    def with_time_shift(self, p=0.5, max_shift_pct=0.1):  # 10% długości okna
        self._p['time_shift']          = p
        self._cfg['max_shift_pct']     = max_shift_pct
        self._pipeline.append('time_shift')
        return self

    def with_ft_surrogate(self, p=0.5):
        self._p['ft_surrogate']     = p
        self._pipeline.append('ft_surrogate')
        return self

    def with_time_reverse(self, p=0.3):
        self._p['time_reverse']     = p
        self._pipeline.append('time_reverse')
        return self

    def with_sign_flip(self, p=0.3):
        self._p['sign_flip']        = p
        self._pipeline.append('sign_flip')
        return self

    def with_channel_shuffle(self, p=0.3):
        self._p['channel_shuffle']  = p
        self._pipeline.append('channel_shuffle')
        return self

    def build(self):
        if not self._pipeline:
            raise ValueError("No augmentations added. Use .with_*() methods before .build()")
        return self

    # ── Augmentations — no p argument, uses stored value ──────────────────────

    @torch.no_grad()
    def gaussian_noise(self, x):
        p     = self._p.get('gaussian_noise', 1.0)
        apply = (torch.rand(x.shape[0], 1, 1, device=x.device) < p)
        channel_stds = x.std(dim=1, keepdim=True) 
        noise = torch.randn_like(x) * self._cfg['noise_std'] * channel_stds
        return x + (noise * apply.float())

    @torch.no_grad()
    def channel_dropout(self, x):
        p          = self._p.get('channel_dropout', 1.0)
        drop_prob  = self._cfg.get('drop_prob', 0.05)
        apply_drop = (torch.rand(x.shape[0], 1, 1, device=x.device) < p)
        chan_mask   = (torch.rand(x.shape[0], 1, x.shape[2], device=x.device) > drop_prob)
        final_mask  = torch.where(apply_drop, chan_mask.float(), torch.ones_like(chan_mask).float())
        return x * final_mask

    @torch.no_grad()
    def time_shift(self, x):
        p             = self._p.get('time_shift', 1.0)
        max_shift_pct = self._cfg.get('max_shift_pct', 0.1)
        B, S, C       = x.shape
        max_shift     = int(S * max_shift_pct)
        apply         = (torch.rand(B, device=x.device) < p)
        shifts        = torch.randint(-max_shift, max_shift + 1, (B,), device=x.device)

        out = x.clone()
        for i in range(B):
            if not apply[i]:
                continue
            s = shifts[i].item()
            if s == 0:
                continue
            if s > 0:                           # przesuń w prawo, zeruj początek
                out[i, s:, :]  = x[i, :-s, :]
                out[i, :s, :]  = 0.0
            else:                               # przesuń w lewo, zeruj koniec
                out[i, :s, :]  = x[i, -s:, :]
                out[i, s:, :]  = 0.0
        return out

    @torch.no_grad()
    def ft_surrogate(self, x):
        p          = self._p.get('ft_surrogate', 1.0)
        apply      = (torch.rand(x.shape[0], 1, 1, device=x.device) < p)
        f          = torch.fft.rfft(x, dim=1)
        amplitude  = f.abs()
        rand_phase = torch.rand_like(f.real) * 2 * math.pi
        f_surr     = torch.polar(amplitude, rand_phase)
        x_surr     = torch.fft.irfft(f_surr, n=x.shape[1], dim=1)
        return torch.where(apply.bool(), x_surr, x)

    @torch.no_grad()
    def time_reverse(self, x):
        p         = self._p.get('time_reverse', 1.0)
        apply     = (torch.rand(x.shape[0], 1, 1, device=x.device) < p)
        x_flipped = torch.flip(x, dims=[1])
        return torch.where(apply.bool(), x_flipped, x)

    @torch.no_grad()
    def sign_flip(self, x):
        p     = self._p.get('sign_flip', 1.0)
        apply = (torch.rand(x.shape[0], 1, 1, device=x.device) < p)
        return torch.where(apply.bool(), -x, x)

    @torch.no_grad()
    def channel_shuffle(self, x):
        p       = self._p.get('channel_shuffle', 1.0)
        B, S, C = x.shape
        apply   = (torch.rand(B, device=x.device) < p)
        for i in range(B):
            if apply[i]:
                perm = torch.randperm(C, device=x.device)
                x[i] = x[i, :, perm]
        return x

    # ── Pipeline ───────────────────────────────────────────────────────────────

    @torch.no_grad()
    def __call__(self, x):
        for name in self._pipeline:
            x = getattr(self, name)(x)
        return x
    

def train_epoch(model, loader, criterion, optimizer, device, epoch = 1, warmup_epochs=5):
    """Run one training epoch. Returns (avg_loss, accuracy)."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    augmentor = None
    if epoch > warmup_epochs:
        augmentor = (
            EEGAugment()
            .with_ft_surrogate(p=0.2)
            # .with_time_reverse(p=0.2)
            .with_sign_flip(p=0.2)
            # .with_time_shift(p=0.2)
            .with_channel_dropout(p=0.2, drop_prob=0.05)
            .with_channel_shuffle(p=0.2)
            .build()
        )

    for batch_idx, (batch_X, batch_y) in enumerate(loader):
        batch_X, batch_y = batch_X.to(device), batch_y.to(device)

        if augmentor is not None:
            batch_X = augmentor(batch_X).to(device)

        optimizer.zero_grad()
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)

        loss.backward()

        optimizer.step()

        total_loss += loss.item() * batch_X.size(0)
        _, predicted = outputs.max(1)
        total += batch_y.size(0)
        correct += predicted.eq(batch_y).sum().item()

    return total_loss / total, correct / total


def evaluate(model, loader, criterion, device, return_preds=False, return_probs=False):
    """Evaluate the model. Returns (avg_loss, accuracy[, targets, preds][, probs])."""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    all_targets = []
    all_preds = []
    all_probs = []

    with torch.no_grad():
        for batch_X, batch_y in loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)

            total_loss += loss.item() * batch_X.size(0)
            _, predicted = outputs.max(1)

            total += batch_y.size(0)
            correct += predicted.eq(batch_y).sum().item()

            if return_preds or return_probs:
                all_targets.extend(batch_y.cpu().numpy())
            if return_preds:
                all_preds.extend(predicted.cpu().numpy())
            if return_probs:
                probs = torch.softmax(outputs, dim=1)
                all_probs.extend(probs.cpu().numpy())

    avg_loss = total_loss / total
    acc = correct / total

    if return_preds and return_probs:
        return avg_loss, acc, all_targets, all_preds, all_probs
    if return_preds:
        return avg_loss, acc, all_targets, all_preds
    if return_probs:
        return avg_loss, acc, all_targets, all_probs
    return avg_loss, acc


# ── Plotting helpers ──────────────────────────────────────────────────────

def plot_losses(epochs_range, train_losses, save_path, val_losses=None):
    """Save a training loss curve (optionally with validation)."""
    plt.figure(figsize=(10, 6))
    plt.plot(epochs_range, train_losses, label="Train Loss", linewidth=2)
    if val_losses is not None:
        plt.plot(epochs_range, val_losses, label="Val Loss", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Saved loss plot → {save_path}")


def plot_accuracies(epochs_range, train_accs, test_accs, save_path):
    """Save a training/test accuracy curve."""
    plt.figure(figsize=(10, 6))
    plt.plot(epochs_range, [a * 100 for a in train_accs], label="Train Accuracy", linewidth=2)
    plt.plot(epochs_range, [a * 100 for a in test_accs], label="Test Accuracy", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("Training and Test Accuracy")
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

def unique_sorted_string(s):
    s = s.upper() 
    
    sorted_str = "".join(sorted(s))
    
    allowed = set("AFCP")  # A=Alzheimer, F=FTD, C=Healthy, P=Parkinson
    if not set(sorted_str).issubset(allowed):
        raise argparse.ArgumentTypeError(f"Characters must only be from {allowed}")
        
    return sorted_str
