"""
EEG Training Script with K-Fold Cross Validation (multiclass-ready).

Self-contained trainer that mirrors train_2.py's rich metric/plot machinery
(SWA, TTA, per-subject validation, normalised confusion matrices, summary bar
charts) while keeping train.py's own identity:
  * class-weighted FocalLoss (inverse-frequency alpha) for the imbalanced
    3-class A/C/F problem,
  * dynamic label map derived from --groups (alphabetical, matching the
    preprocessing in preprocess.py),
  * per-fold result subdirectories.

The number of output classes is derived from --groups and passed explicitly to
the model, so any architecture in the registry (including OT, whose default is
n_classes=2) works for 2- or 3-class runs.

Usage:
    python train.py --derived --groups ACF --model-arch OT --epochs 30 --n-folds 5
    python train.py --derived --groups AF  --model-arch transformer_cnn_cls --epochs 20
"""

import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from sklearn.manifold import TSNE
from sklearn.metrics import (
    balanced_accuracy_score, classification_report, cohen_kappa_score,
    confusion_matrix, f1_score, matthews_corrcoef, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.preprocessing import label_binarize
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.optim.swa_utils import AveragedModel, SWALR, update_bn
from torch.utils.data import DataLoader

from models import get_model, list_models
from models.base import EEGLazyDataset
from utils import EEGAugment, create_run_dir, unique_sorted_string

PROJECT_ROOT = Path(__file__).parent.parent

# Liczba augmentowanych widoków w TTA (Test-Time Augmentation). Przy ewaluacji
# uśredniamy softmax z przebiegu czystego + TTA_VIEWS przebiegów augmentowanych.
TTA_VIEWS = 4

# ── Class name mapping ────────────────────────────────────────────────────
# Maps single-character group codes to human-readable names used in plots.
GROUP_NAMES = {
    'A': 'Alzheimer',
    'C': 'Zdrowi',
    'F': 'FTD',
    'P': 'Parkinson',
}


# ── Label map ──────────────────────────────────────────────────────────────

def build_label_map(groups: str):
    """
    Returns two dicts:
      idx_to_char  – integer label → group character  (e.g. {0: 'A', 1: 'C'})
      idx_to_name  – integer label → display name     (e.g. {0: 'Alzheimer', 1: 'Zdrowi'})

    The mapping is alphabetical (matching unique_sorted_string) so it is always
    consistent with the preprocessing step:
        dynamic_mapping = {group_char: idx for idx, group_char in enumerate(sorted(set(groups)))}
    """
    idx_to_char = {idx: ch for idx, ch in enumerate(sorted(set(groups)))}
    idx_to_name = {idx: GROUP_NAMES.get(ch, ch) for idx, ch in idx_to_char.items()}
    return idx_to_char, idx_to_name


# ── Loss ───────────────────────────────────────────────────────────────────

class FocalLoss(nn.Module):
    """
    Multiclass Focal Loss. Down-weights easy examples and focuses gradients on
    hard-to-classify classes (like FTD). Optional per-class `alpha` weights.
    """
    def __init__(self, alpha=None, gamma=2.0, label_smoothing=0.0):
        super().__init__()
        self.gamma = gamma
        self.ce = nn.CrossEntropyLoss(reduction='none', label_smoothing=label_smoothing)
        self.register_buffer('alpha', alpha)

    def forward(self, inputs, targets):
        ce_loss = self.ce(inputs, targets)
        pt = torch.exp(-ce_loss)  # Modulating factor proxy
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss

        if self.alpha is not None:
            alpha_t = self.alpha[targets]
            focal_loss = alpha_t * focal_loss

        return focal_loss.mean()


# ── Subject-level Majority Vote ────────────────────────────────────────────

def subject_majority_vote(y_true, y_pred, y_prob, subject_ids):
    """Aggregates epoch-level predictions to subject-level via majority vote and probability averaging."""
    subjects = np.unique(subject_ids)
    subj_true, subj_pred, subj_prob = [], [], []
    for subj in subjects:
        mask = subject_ids == subj
        subj_true.append(y_true[mask][0])               # all epochs share the subject label
        subj_pred.append(stats.mode(y_pred[mask]).mode)
        subj_prob.append(np.mean(y_prob[mask], axis=0)) # soft vote via avg probs
    return np.array(subj_true), np.array(subj_pred), np.array(subj_prob)


# ── Metric Helpers ─────────────────────────────────────────────────────────

def compute_auc(y_true, y_prob, unique_classes):
    """Computes macro-averaged ROC-AUC. Handles binary and multiclass."""
    n_classes = len(unique_classes)
    try:
        if n_classes == 2:
            return roc_auc_score(y_true, y_prob[:, 1])
        else:
            y_bin = label_binarize(y_true, classes=unique_classes)
            return roc_auc_score(y_bin, y_prob, average='macro', multi_class='ovr')
    except ValueError:
        return float('nan')


def compute_all_metrics(y_true, y_pred, y_prob, unique_classes, level: str) -> dict:
    """Returns a flat dict of all scalar metrics for one evaluation level."""
    acc         = np.mean(np.array(y_true) == np.array(y_pred))
    f1_macro    = f1_score(y_true, y_pred, average='macro',    zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    prec        = precision_score(y_true, y_pred, average='macro', zero_division=0)
    rec         = recall_score(y_true, y_pred, average='macro',    zero_division=0)
    bal_acc     = balanced_accuracy_score(y_true, y_pred)
    kappa       = cohen_kappa_score(y_true, y_pred)
    mcc         = matthews_corrcoef(y_true, y_pred)
    auc         = compute_auc(np.array(y_true), np.array(y_prob), unique_classes)

    return {
        f'{level}_acc':          acc,
        f'{level}_f1_macro':     f1_macro,
        f'{level}_f1_weighted':  f1_weighted,
        f'{level}_precision':    prec,
        f'{level}_recall':       rec,
        f'{level}_balanced_acc': bal_acc,
        f'{level}_kappa':        kappa,
        f'{level}_mcc':          mcc,
        f'{level}_auc':          auc,
    }


# ── Plotting Helpers ───────────────────────────────────────────────────────

def plot_training_curves(plots_dir: str, history: dict):
    """Plots train loss and train accuracy curves for one fold."""
    epochs = history["epochs"]

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history["train_losses"], label="Train Loss", linewidth=2)
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("Training Loss")
    plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "loss.png"), dpi=150); plt.close()

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, [a * 100 for a in history["train_accs"]], label="Train Accuracy", linewidth=2)
    plt.xlabel("Epoch"); plt.ylabel("Accuracy (%)"); plt.title("Training Accuracy")
    plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "accuracy.png"), dpi=150); plt.close()


def plot_confusion_matrix(
    save_path: str,
    cm: np.ndarray,
    title: str,
    class_names: List[str],
    normalize: bool = False,
):
    """Saves a confusion matrix with human-readable class names (optionally row-normalised)."""
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1) if normalize else None

    fig, ax = plt.subplots(figsize=(max(4, len(class_names) * 1.8),
                                    max(4, len(class_names) * 1.8)))

    display_cm = cm_norm if normalize else cm
    im = ax.imshow(display_cm, interpolation='nearest', cmap=plt.cm.Blues,
                   vmin=0, vmax=(1.0 if normalize else None))
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    tick_marks = np.arange(len(class_names))
    ax.set_xticks(tick_marks); ax.set_yticks(tick_marks)
    ax.set_xticklabels(class_names, rotation=30, ha='right', fontsize=11)
    ax.set_yticklabels(class_names, fontsize=11)

    thresh = display_cm.max() / 2.0
    for i, j in np.ndindex(cm.shape):
        cell_text = f"{cm[i, j]}\n({cm_norm[i, j]:.1%})" if normalize else str(cm[i, j])
        ax.text(j, i, cell_text, ha='center', va='center', fontsize=10,
                color='white' if display_cm[i, j] > thresh else 'black')

    ax.set_ylabel('Klasa rzeczywista', fontsize=12)
    ax.set_xlabel('Klasa predyktowana', fontsize=12)
    ax.set_title(title, fontsize=13, pad=12)
    plt.tight_layout(); plt.savefig(save_path, dpi=130); plt.close()


def plot_latent_tsne(plots_dir: str, fold_id: int, features: np.ndarray,
                     labels: np.ndarray, idx_to_name: dict):
    """Computes and plots a t-SNE of the model's latent embeddings."""
    print(f"  Generating t-SNE for Fold {fold_id}  (n={len(features)})…")

    unique_labels = sorted(np.unique(labels))
    n_classes     = len(unique_labels)
    palette = plt.get_cmap('tab10')
    colors  = {lbl: palette(i / max(n_classes - 1, 1)) for i, lbl in enumerate(unique_labels)}

    perplexity = min(30, max(5, len(features) // 4))
    tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity, max_iter=1000)
    tsne_results = tsne.fit_transform(features)

    fig, ax = plt.subplots(figsize=(7, 6))
    for lbl in unique_labels:
        mask = labels == lbl
        ax.scatter(tsne_results[mask, 0], tsne_results[mask, 1],
                   c=[colors[lbl]], label=idx_to_name.get(lbl, str(lbl)),
                   alpha=0.75, edgecolors='none', s=20)

    ax.set_title(f"Przestrzeń reprezentacji ukrytych – Fold {fold_id}", fontsize=13)
    ax.set_xlabel("t-SNE Wymiar 1", fontsize=11)
    ax.set_ylabel("t-SNE Wymiar 2", fontsize=11)
    ax.grid(True, linestyle='--', alpha=0.3)
    ax.legend(title='Klasa', fontsize=10, title_fontsize=10,
              markerscale=1.5, framealpha=0.85)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "latent_tsne.png"), dpi=150); plt.close()


def plot_fold_summary(run_dir: str, all_fold_metrics: list, metric_keys: list):
    """Bar chart of mean ± std across folds for epoch- and subject-level metrics."""
    epoch_keys = [k for k in metric_keys if k.startswith('epoch_')]
    subj_keys  = [k for k in metric_keys if k.startswith('subj_')]

    def _bar_chart(keys, title, filename):
        if not keys:
            return
        means = [np.mean([m[k] for m in all_fold_metrics]) for k in keys]
        stds  = [np.std( [m[k] for m in all_fold_metrics]) for k in keys]
        labels = [k.split('_', 1)[1] for k in keys]

        x = np.arange(len(labels))
        fig, ax = plt.subplots(figsize=(max(8, len(labels) * 1.2), 5))
        bars = ax.bar(x, means, yerr=stds, capsize=4, color='steelblue',
                      alpha=0.8, error_kw={'linewidth': 1.5})
        ax.set_xticks(x); ax.set_xticklabels(labels, rotation=30, ha='right', fontsize=10)
        ax.set_ylim(0, 1.05); ax.set_ylabel('Wynik', fontsize=11); ax.set_title(title, fontsize=13)
        ax.grid(axis='y', linestyle='--', alpha=0.4)
        for bar, mean, std in zip(bars, means, stds):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + std + 0.01,
                    f"{mean:.3f}", ha='center', va='bottom', fontsize=8)
        plt.tight_layout(); plt.savefig(os.path.join(run_dir, filename), dpi=130); plt.close()

    _bar_chart(epoch_keys, "Metryki na poziomie epok (średnia ± odch.std. po foldach)",
               "summary_epoch_metrics.png")
    _bar_chart(subj_keys,  "Metryki na poziomie badanych (średnia ± odch.std. po foldach)",
               "summary_subject_metrics.png")


def save_classification_report(y_true, y_pred, save_path, class_names, unique_classes):
    """Saves a sklearn classification report with the correct class names."""
    report = classification_report(
        y_true, y_pred, labels=unique_classes,
        target_names=class_names, zero_division=0,
    )
    with open(save_path, "w") as f:
        f.write(report)


def save_run_metadata(run_dir: str, args, augmentor, tta_augmentor,
                      all_fold_metrics: list, idx_to_name: dict, data_source: str):
    metric_keys = list(all_fold_metrics[0].keys())
    cv_summary = {}
    for key in metric_keys:
        values = [m[key] for m in all_fold_metrics]
        cv_summary[key] = {"mean": float(np.mean(values)), "std": float(np.std(values))}

    def describe_aug(aug):
        if aug is None:
            return None
        return {
            name: {
                "p": aug._p.get(name),
                **{k: v for k, v in aug._cfg.items()
                   if k in {"noise_std", "drop_prob", "max_shift_pct"} and name in aug._pipeline}
            }
            for name in aug._pipeline
        }

    metadata = {
        "run_id":     os.path.basename(run_dir),
        "timestamp":  datetime.now().isoformat(timespec="seconds"),
        "groups":     args.groups,
        "label_map":  {str(k): v for k, v in idx_to_name.items()},
        "model_arch": args.model_arch,
        "num_folds":  args.n_folds,
        "data_source": data_source,
        "hyperparameters": {
            "epochs":          args.epochs,
            "batch_size":      args.batch_size,
            "lr":              args.lr,
            "weight_decay":    args.weight_decay,
            "d_model":         args.d_model,
            "n_heads":         args.n_heads,
            "label_smoothing": args.label_smoothing,
            "focal_gamma":     1.5,
            "class_weights":   not args.no_class_weights,
            "scheduler":       f"warmup({args.warmup_epochs}ep, start_factor=0.1) + CosineAnnealingLR(eta_min=1e-6) → SWALR",
            "swa": {
                "enabled":   True,
                "swa_start": max(int(args.epochs * 0.75), 1),
                "swa_lr":    1e-4,
            },
            "tta": {
                "enabled": not args.no_tta,
                "views":   TTA_VIEWS,
            },
        },
        "augmentation":     describe_aug(augmentor),
        "tta_augmentation": describe_aug(tta_augmentor) if not args.no_tta else None,
        "cv_results_per_fold": all_fold_metrics,
        "cv_summary": cv_summary,
    }

    with open(os.path.join(run_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    print(f"Metadane zapisane → {os.path.join(run_dir, 'metadata.json')}")


# ── Argument Parsing ───────────────────────────────────────────────────────

def parse_arguments():
    parser = argparse.ArgumentParser(description="Train EEG model with K-Fold CV (multiclass-ready)")
    parser.add_argument("-g", "--groups", type=unique_sorted_string, required=True,
                        help="Group codes, e.g. ACF / AF / CF (sorted alphabetically)")
    parser.add_argument("--model-arch", type=str, default="transformer_cnn_cls",
                        choices=list_models(), help="Architecture to use")
    parser.add_argument("--run-name", type=str, default=None,
                        help="Custom run directory name (auto if omitted)")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--derived", action="store_true",
                        help="Use preprocessed_data_derived_<groups>/")
    parser.add_argument("--n-folds", type=int, default=5,
                        help="Total number of folds for cross validation")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--n-heads", type=int, default=2)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--warmup-epochs", type=int, default=10,
                        help="LinearLR warmup length before cosine annealing")
    parser.add_argument("--no-aug", action="store_true",
                        help="Disable train-time data augmentation (clean baseline / ablation)")
    parser.add_argument("--no-tta", action="store_true",
                        help="Disable test-time augmentation (use only the clean forward pass)")
    parser.add_argument("--no-class-weights", action="store_true",
                        help="Disable inverse-frequency class weights in FocalLoss")
    return parser.parse_args()


# ── Data Loading ───────────────────────────────────────────────────────────

def setup_data(args, fold_idx, num_classes, idx_to_name):
    """Sets up datasets, class weights, and DataLoaders for a specific fold."""
    data_source = f"preprocessed_data_derived_{args.groups}" if args.derived else f"preprocessed_data_{args.groups}"
    prep_dir = os.path.join(PROJECT_ROOT, data_source, f"fold_{fold_idx}")

    paths = {
        "train": (os.path.join(prep_dir, "train_X.npy"), os.path.join(prep_dir, "train_y.npy")),
        "test":  (os.path.join(prep_dir, "test_X.npy"),  os.path.join(prep_dir, "test_y.npy")),
    }
    datasets = {k: EEGLazyDataset(*v) for k, v in paths.items()}

    print("\n--- Label Distributions ---")
    for name, ds in datasets.items():
        unique, counts = np.unique(ds.y, return_counts=True)
        dist = {idx_to_name.get(u, u): c for u, c in zip(unique, counts)}
        print(f"  {name.capitalize()}: {len(ds)} epochs -> {dist}")

    # Inverse-frequency class weights for FocalLoss
    train_labels = datasets["train"].y
    class_counts = np.bincount(train_labels, minlength=num_classes)
    class_weights = len(train_labels) / (num_classes * np.clip(class_counts, 1, None))
    class_weights = torch.tensor(class_weights, dtype=torch.float32)

    loaders = {
        "train": DataLoader(datasets["train"], batch_size=args.batch_size, shuffle=True, num_workers=2),
        "test":  DataLoader(datasets["test"],  batch_size=args.batch_size, shuffle=False),
    }

    n_channels = datasets["train"].X.shape[2]
    seq_len    = datasets["train"].X.shape[1]
    test_subjects = np.load(os.path.join(prep_dir, "test_subjects.npy"), allow_pickle=True)

    return loaders, class_weights, n_channels, seq_len, data_source, test_subjects


# ── Training / Evaluation ──────────────────────────────────────────────────

def run_training_loop(args, model, loaders, criterion, optimizer, scheduler,
                      swa_model, swa_scheduler, swa_start, augmentor, device,
                      ckpt_dir, plots_dir, fold_dir, history):
    """Trains the model for one fold with SWA, saves curves + per-fold metrics.csv."""
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0

        for x, y in loaders["train"]:
            x, y = x.to(device), y.to(device)
            if augmentor is not None:
                x = augmentor(x)

            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            train_loss    += loss.item() * x.size(0)
            preds          = logits.argmax(dim=1)
            train_correct += (preds == y).sum().item()
            train_total   += y.size(0)

        train_loss /= train_total
        train_acc   = train_correct / train_total

        # SWA: average weights over the last ~25% of epochs at a constant LR.
        if epoch - 1 >= swa_start:
            swa_model.update_parameters(model)
            swa_scheduler.step()
        else:
            scheduler.step()

        history["epochs"].append(epoch)
        history["train_losses"].append(train_loss)
        history["train_accs"].append(train_acc)

        swa_tag = "  [SWA]" if epoch - 1 >= swa_start else ""
        print(f"  Epoch {epoch:02d}/{args.epochs} | "
              f"Train Loss: {train_loss:.4f}  Acc: {train_acc:.4f}{swa_tag}")

    # ── Finalise SWA: recompute BatchNorm stats on averaged weights, then move
    #    the averaged model into `model` for evaluation and saving.
    update_bn(loaders["train"], swa_model, device=device)
    model.load_state_dict(swa_model.module.state_dict())

    best_model_path = os.path.join(ckpt_dir, "best_model.pt")
    torch.save({"model_state_dict": model.state_dict()}, best_model_path)

    plot_training_curves(plots_dir, history)
    pd.DataFrame({
        "Epoch": history["epochs"],
        "Train_Loss": history["train_losses"],
        "Train_Acc": [a * 100 for a in history["train_accs"]],
    }).to_csv(os.path.join(fold_dir, "metrics.csv"), index=False)

    return best_model_path


def evaluate_fold(args, model, loaders, device, best_model_path, tta_augmentor,
                  unique_classes, class_names, idx_to_name, test_subjects,
                  fold, fold_dir, plots_dir):
    """Loads the SWA checkpoint, evaluates with TTA, returns merged fold metrics + CMs."""
    print("  Loading SWA checkpoint…")
    ckpt = torch.load(best_model_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Hook to capture latent embeddings (clean pass only, so counts match samples).
    captured_embeddings = []
    capture_now = True

    def forward_hook_fn(module, inp, output):
        if not capture_now:
            return
        feat = inp[0].detach().cpu()
        if feat.dim() > 2:
            feat = feat.view(feat.size(0), -1)
        captured_embeddings.append(feat.numpy())

    linear_layers = [m for m in model.modules() if isinstance(m, nn.Linear)]
    hook_handle = linear_layers[-1].register_forward_hook(forward_hook_fn) if linear_layers else None
    if not hook_handle:
        print("  Warning: No nn.Linear found – embedding extraction skipped.")

    use_tta = not args.no_tta
    test_preds, test_targets, test_probs = [], [], []

    with torch.no_grad():
        for x, y in loaders["test"]:
            x, y = x.to(device), y.to(device)

            capture_now = True
            prob_sum = torch.softmax(model(x), dim=1)
            n_views = 1

            if use_tta:
                capture_now = False
                for _ in range(TTA_VIEWS):
                    prob_sum = prob_sum + torch.softmax(model(tta_augmentor(x)), dim=1)
                n_views += TTA_VIEWS

            probs = prob_sum / n_views
            preds = probs.argmax(dim=1)

            test_preds.extend(preds.cpu().numpy())
            test_targets.extend(y.cpu().numpy())
            test_probs.extend(probs.cpu().numpy())

    if hook_handle:
        hook_handle.remove()

    test_preds   = np.array(test_preds)
    test_targets = np.array(test_targets)
    test_probs   = np.array(test_probs)

    # ── Epoch-level ────────────────────────────────────────────────────────
    epoch_metrics = compute_all_metrics(test_targets, test_preds, test_probs, unique_classes, level='epoch')
    fold_cm = confusion_matrix(test_targets, test_preds, labels=unique_classes)

    # ── Subject-level ──────────────────────────────────────────────────────
    subj_true, subj_pred, subj_prob = subject_majority_vote(
        test_targets, test_preds, test_probs, test_subjects
    )
    subj_metrics = compute_all_metrics(subj_true, subj_pred, subj_prob, unique_classes, level='subj')
    subj_cm = confusion_matrix(subj_true, subj_pred, labels=unique_classes)

    print(f"  [Epoch]   Acc: {epoch_metrics['epoch_acc']:.4f}  "
          f"F1: {epoch_metrics['epoch_f1_macro']:.4f}  κ: {epoch_metrics['epoch_kappa']:.4f}  "
          f"MCC: {epoch_metrics['epoch_mcc']:.4f}  AUC: {epoch_metrics['epoch_auc']:.4f}  "
          f"BalAcc: {epoch_metrics['epoch_balanced_acc']:.4f}")
    print(f"  [Subject] Acc: {subj_metrics['subj_acc']:.4f}  "
          f"F1: {subj_metrics['subj_f1_macro']:.4f}  κ: {subj_metrics['subj_kappa']:.4f}  "
          f"MCC: {subj_metrics['subj_mcc']:.4f}  AUC: {subj_metrics['subj_auc']:.4f}  "
          f"BalAcc: {subj_metrics['subj_balanced_acc']:.4f}  (N={len(subj_true)} subjects)")

    print("\n  [Epoch-level Classification Report]")
    print(classification_report(test_targets, test_preds, labels=unique_classes,
                                target_names=class_names, zero_division=0))

    # ── Plots & reports ────────────────────────────────────────────────────
    plot_confusion_matrix(os.path.join(plots_dir, "confusion_matrix_epoch.png"), fold_cm,
                          title=f"Macierz pomyłek (epoki) – Fold {fold}",
                          class_names=class_names, normalize=True)
    plot_confusion_matrix(os.path.join(plots_dir, "confusion_matrix_subject.png"), subj_cm,
                          title=f"Macierz pomyłek (badani) – Fold {fold}",
                          class_names=class_names, normalize=True)
    save_classification_report(test_targets, test_preds,
                               os.path.join(fold_dir, "classification_report_epoch.txt"),
                               class_names, unique_classes)
    save_classification_report(subj_true, subj_pred,
                               os.path.join(fold_dir, "classification_report_subject.txt"),
                               class_names, unique_classes)

    if captured_embeddings:
        all_features = np.concatenate(captured_embeddings, axis=0)
        plot_latent_tsne(plots_dir, fold, all_features, test_targets, idx_to_name)

    fold_all = {**epoch_metrics, **subj_metrics}
    return fold_all, fold_cm, subj_cm


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    args = parse_arguments()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    idx_to_char, idx_to_name = build_label_map(args.groups)
    num_classes = len(idx_to_char)
    unique_classes = np.arange(num_classes)
    class_names = [idx_to_name[i] for i in unique_classes]

    results_root = os.path.join(PROJECT_ROOT, "results")
    base_run_dir = create_run_dir(results_root, args.model_arch, args.run_name)
    print(f"\nParent Run Directory: {base_run_dir}")
    print(f"Groups: {args.groups}  |  Classes: {num_classes}  |  Label map: {idx_to_name}")

    # Augmentor treningowy: pełny zestaw, wyłączany --no-aug.
    augmentor = None if args.no_aug else (
        EEGAugment()
        .with_ft_surrogate(p=0.2)
        .with_time_reverse(p=0.3)
        .with_time_shift(p=0.35, max_shift_pct=0.15)
        .with_channel_dropout(p=0.2, drop_prob=0.1)
        .with_gaussian_noise(p=0.25, std=0.02)
        .build()
    )
    # Augmentor TTA: wyłącznie transformacje zachowujące etykietę.
    tta_augmentor = (
        EEGAugment()
        .with_gaussian_noise(p=0.5, std=0.02)
        .with_time_shift(p=0.5, max_shift_pct=0.1)
        .build()
    )
    print(f"Train augmentation: {'OFF' if augmentor is None else 'ON (full)'}"
          f"  |  TTA: {'ON (mild)' if not args.no_tta else 'OFF'}"
          f"  |  Class weights: {'OFF' if args.no_class_weights else 'ON'}")

    all_fold_metrics = []
    global_cm      = np.zeros((num_classes, num_classes), dtype=int)
    global_subj_cm = np.zeros((num_classes, num_classes), dtype=int)

    for fold in range(args.n_folds):
        print("\n" + "=" * 80)
        print(f"  CROSS VALIDATION - FOLD {fold}/{args.n_folds - 1}")
        print("=" * 80)

        loaders, class_weights, n_channels, seq_len, data_source, test_subjects = setup_data(
            args, fold, num_classes, idx_to_name
        )

        model = get_model(args.model_arch, n_channels=n_channels, d_model=args.d_model,
                          n_heads=args.n_heads, n_classes=num_classes).to(device)

        if fold == 0:
            print(f"\nChannels: {n_channels} | Seq len: {seq_len}")
            print(f"Model: {args.model_arch} ({sum(p.numel() for p in model.parameters()):,} params)")

        alpha = None if args.no_class_weights else class_weights.to(device)
        criterion = FocalLoss(alpha=alpha, gamma=1.5, label_smoothing=args.label_smoothing).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

        # Scheduler: warmup → cosine (until SWA), then SWALR.
        swa_start    = max(int(args.epochs * 0.75), 1)
        warmup_iters = min(args.warmup_epochs, max(args.epochs - 1, 1))
        cosine_iters = max(swa_start - warmup_iters, 1)
        warmup = LinearLR(optimizer, start_factor=0.1, total_iters=warmup_iters)
        cosine = CosineAnnealingLR(optimizer, T_max=cosine_iters, eta_min=1e-6)
        scheduler = SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_iters])

        swa_model     = AveragedModel(model)
        swa_scheduler = SWALR(optimizer, swa_lr=1e-4, anneal_epochs=5, anneal_strategy='cos')

        fold_dir  = os.path.join(base_run_dir, f"fold_{fold}")
        ckpt_dir  = os.path.join(fold_dir, "checkpoints")
        plots_dir = os.path.join(fold_dir, "plots")
        os.makedirs(ckpt_dir, exist_ok=True)
        os.makedirs(plots_dir, exist_ok=True)
        history = {"epochs": [], "train_losses": [], "train_accs": []}

        best_model_path = run_training_loop(
            args, model, loaders, criterion, optimizer, scheduler,
            swa_model, swa_scheduler, swa_start, augmentor, device,
            ckpt_dir, plots_dir, fold_dir, history,
        )

        fold_metrics, fold_cm, subj_cm = evaluate_fold(
            args, model, loaders, device, best_model_path, tta_augmentor,
            unique_classes, class_names, idx_to_name, test_subjects,
            fold, fold_dir, plots_dir,
        )
        fold_metrics["fold"] = fold
        all_fold_metrics.append(fold_metrics)
        global_cm      += fold_cm
        global_subj_cm += subj_cm

    # ── Cross-Validation Summary ───────────────────────────────────────────
    metric_keys = [k for k in all_fold_metrics[0].keys() if k != "fold"]

    print("\n" + "=" * 80)
    print("  CROSS VALIDATION SUMMARY")
    print("=" * 80)
    for level_prefix, level_label in [('epoch', 'Epoch-level'), ('subj', 'Subject-level')]:
        print(f"\n  [{level_label}]")
        for key in [k for k in metric_keys if k.startswith(level_prefix + '_')]:
            values = [m[key] for m in all_fold_metrics]
            print(f"    {key.split('_', 1)[1]:<20s}  {np.mean(values):.4f} ± {np.std(values):.4f}")

    plot_confusion_matrix(os.path.join(base_run_dir, "global_epoch_cm.png"), global_cm,
                          title="Macierz pomyłek dla epok (całość)",
                          class_names=class_names, normalize=True)
    plot_confusion_matrix(os.path.join(base_run_dir, "global_subject_cm.png"), global_subj_cm,
                          title="Macierz pomyłek dla badanych (całość)",
                          class_names=class_names, normalize=True)
    plot_fold_summary(base_run_dir, all_fold_metrics, metric_keys)

    pd.DataFrame(all_fold_metrics).to_csv(os.path.join(base_run_dir, "cv_summary.csv"), index=False)
    save_run_metadata(base_run_dir, args, augmentor, tta_augmentor,
                      [{k: v for k, v in m.items() if k != "fold"} for m in all_fold_metrics],
                      idx_to_name, data_source)

    print(f"\nAll cross-validation results saved to: {base_run_dir}")


if __name__ == "__main__":
    main()
