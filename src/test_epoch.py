"""
Test a trained EEG model from a specific run and epoch.

Loads model_metadata.json to auto-detect architecture, so you never
need to hardcode which model class to use.

Usage:
    python test_epoch.py --run transformer_cnn_20260521_125000 --epoch best
    python test_epoch.py --run transformer_cnn_20260521_125000 --epoch 10
"""

import argparse
import os

import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from torch.utils.data import DataLoader

from models import get_model
from models.base import EEGLazyDataset
from utils import (
    LABEL_NAMES, N_CLASSES, evaluate,
    plot_confusion_matrix, save_classification_report,
    load_model_metadata,
)

PROJECT_ROOT = Path(__file__).parent.parent


def main():
    parser = argparse.ArgumentParser(
        description="Test EEG model from a run directory.")
    parser.add_argument("--run", type=str, required=True,
                        help="Run directory name under results/")
    parser.add_argument("--epoch", type=str, required=True,
                        help="Epoch number (e.g. '10') or 'best'")
    parser.add_argument("--derived", action="store_true",
                        help="Use preprocessed_data_derived/")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Resolve run directory
    run_dir = os.path.join(PROJECT_ROOT, "results", args.run)
    if not os.path.isdir(run_dir):
        print(f"Error: Run directory not found: {run_dir}")
        return

    # Load metadata to get architecture + hyperparams
    meta = load_model_metadata(run_dir)
    model_arch = meta["model_arch"]
    d_model = meta.get("d_model", 32)
    n_heads = meta.get("n_heads", 2)
    print(f"Architecture: {model_arch} (d_model={d_model}, n_heads={n_heads})")

    # Resolve checkpoint path
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    if args.epoch.lower() == "best":
        ckpt_path = os.path.join(ckpt_dir, "best_model.pt")
        epoch_label = "best"
    else:
        ckpt_path = os.path.join(ckpt_dir, f"epoch_{int(args.epoch):03d}.pt")
        epoch_label = args.epoch

    if not os.path.exists(ckpt_path):
        print(f"Error: Checkpoint not found: {ckpt_path}")
        return

    # Load data
    fold = meta.get("fold", 0)
    if args.derived:
        prep_dir = os.path.join(PROJECT_ROOT, "preprocessed_data_derived", f"fold_{fold}")
    else:
        data_source = meta.get("data_source", "preprocessed_data")
        prep_dir = os.path.join(PROJECT_ROOT, data_source, f"fold_{fold}")

    test_X = os.path.join(prep_dir, "test_X.npy")
    test_y = os.path.join(prep_dir, "test_y.npy")
    if not os.path.exists(test_X):
        print(f"Error: Test data not found in {prep_dir}")
        return

    test_dataset = EEGLazyDataset(test_X, test_y)
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)

    n_channels = test_dataset.X.shape[2]
    print(f"Channels: {n_channels} | Seq len: {test_dataset.X.shape[1]}")

    # Build model from metadata
    model = get_model(model_arch, n_channels=n_channels,
                      d_model=d_model, n_heads=n_heads,
                      n_classes=N_CLASSES).to(device)

    # Load weights
    print(f"Loading: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model.load_state_dict(ckpt)

    # Evaluate
    criterion = nn.CrossEntropyLoss()
    test_loss, test_acc, y_true, y_pred = evaluate(
        model, test_loader, criterion, device, return_preds=True)

    print(f"\nTest Loss: {test_loss:.4f} | Acc: {test_acc*100:.2f}%")

    # Confusion matrix
    plots_dir = os.path.join(run_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    plot_confusion_matrix(
        y_true, y_pred,
        os.path.join(plots_dir, f"confusion_matrix_epoch_{epoch_label}.png"),
        title=f"{model_arch} — Epoch {epoch_label}",
    )

    # Classification report
    report = save_classification_report(
        y_true, y_pred,
        os.path.join(run_dir, f"classification_report_epoch_{epoch_label}.txt"),
    )
    print(f"\n{report}")


if __name__ == "__main__":
    main()
