import argparse
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pathlib import Path
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score

from models import get_model, list_models
from models.base import EEGLazyDataset
from utils import (
    LABEL_NAMES, N_CLASSES, EarlyStoppingF1, create_run_dir,
    evaluate, plot_accuracies, plot_confusion_matrix, plot_losses,
    save_classification_report, save_model_metadata, train_epoch,
)

class FocalLoss(nn.Module):
    """
    Multiclass Focal Loss implementation.
    Down-weights easy examples and focuses gradients on hard-to-classify classes (like FTD).
    """
    def __init__(self, alpha=None, gamma=2.0, label_smoothing=0.0):
        super().__init__()
        self.gamma = gamma
        # Use reduction='none' to scale elements individually before taking the mean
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


def train_single_fold(args, fold: int, device):
    """
    Train + evaluate one CV fold.
    Returns metrics for aggregation.
    """

    project_root = Path(__file__).parent.parent
    prep_dir = project_root / "preprocessed_data_derived" / f"fold_{fold}"

    # ✅ NEW: per-fold output dir
    run_dir = project_root / "results" / "cv" / f"fold_{fold}"
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_model_path = ckpt_dir / "best_model.pt"

    train_paths = (prep_dir / "train_X.npy", prep_dir / "train_y.npy")
    val_paths   = (prep_dir / "val_X.npy",   prep_dir / "val_y.npy")

    train_dataset = EEGLazyDataset(*train_paths)
    val_dataset   = EEGLazyDataset(*val_paths)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader   = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    n_channels = train_dataset.X.shape[2]

    model = get_model(
        args.model_arch,
        n_channels=n_channels,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_classes=N_CLASSES
    ).to(device)

    # class weights
    class_counts = np.bincount(train_dataset.y)
    class_weights = len(train_dataset.y) / (N_CLASSES * class_counts)
    class_weights = torch.tensor(class_weights, dtype=torch.float32).to(device)

    criterion = FocalLoss(
        alpha=class_weights,
        gamma=1.5,
        label_smoothing=args.label_smoothing
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=1e-6
    )

    # ✅ FIX: proper checkpoint path
    early_stopping = EarlyStoppingF1(
        patience=args.patience,
        path=str(best_model_path)
    )

    best_f1 = 0.0

    for epoch in range(args.epochs):

        train_epoch(model, train_loader, criterion, optimizer, device, scheduler=scheduler)

        v_loss, v_acc, y_true, y_pred = evaluate(
            model, val_loader, criterion, device, return_preds=True
        )

        val_f1 = f1_score(y_true, y_pred, average="macro")

        best_f1 = max(best_f1, val_f1)

        # IMPORTANT: pass train_loss = v_loss placeholder ok, but better fix later
        early_stopping(val_f1, model, optimizer, epoch, v_loss, scheduler)

        if early_stopping.early_stop:
            break

    return {
        "fold": fold,
        "best_val_f1": best_f1
    }

def run_cross_validation(args, device, n_folds=5):

    results = []

    for fold in range(n_folds):
        print("\n" + "=" * 70)
        print(f"FOLD {fold + 1}/{n_folds}")
        print("=" * 70)

        fold_result = train_single_fold(args, fold, device)
        results.append(fold_result)

        print(f"Fold {fold}: F1 = {fold_result['best_val_f1']:.4f}")

    f1_scores = np.array([r["best_val_f1"] for r in results])

    print("\n" + "=" * 70)
    print("CROSS-VALIDATION RESULTS")
    print("=" * 70)
    print(f"Mean F1: {f1_scores.mean():.4f}")
    print(f"Std  F1: {f1_scores.std():.4f}")

    # Optional: save summary
    summary_path = Path("results/cv_summary.csv")
    pd.DataFrame(results).to_csv(summary_path, index=False)

    print(f"\nSaved: {summary_path}")

    return results

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-arch", type=str, default="transformer_cnn_cls")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--n-heads", type=int, default=2)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--derived", action="store_true")

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    run_cross_validation(args, device, n_folds=5)


if __name__ == "__main__":
    main()