"""
EEG Transformer Training Script.

Outputs go to results/<run_name>/ with checkpoints, plots, metrics, metadata.

Usage:
    python train.py --epochs 30
    python train.py --model-arch transformer --epochs 20 --run-name my_exp
    python train.py --resume results/.../checkpoints/epoch_010.pt --epochs 10
"""

from torch.utils.data import WeightedRandomSampler
import argparse
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pathlib import Path
from torch.utils.data import DataLoader

from models import get_model, list_models
from models.base import EEGLazyDataset
from utils import (
    LABEL_NAMES, N_CLASSES, EarlyStopping, create_run_dir,
    evaluate, plot_accuracies, plot_confusion_matrix, plot_losses,
    save_classification_report, save_model_metadata, train_epoch,
)

PROJECT_ROOT = Path(__file__).parent.parent


def main():
    parser = argparse.ArgumentParser(description="Train EEG Transformer")
    parser.add_argument("--model-arch", type=str, default="transformer_cnn_cls",
                        choices=list_models(), help="Architecture to use")
    parser.add_argument("--run-name", type=str, default=None,
                        help="Custom run directory name (auto if omitted)")
    parser.add_argument("--resume", type=str, default=None,
                        help="Checkpoint path to resume from")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--derived", action="store_true",
                        help="Use preprocessed_data_derived/")
    parser.add_argument("--fold", type=int, default=0,
                        help="Which fold to train on (e.g., 0, 1, 2...)")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--n-heads", type=int, default=2)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--patience", type=int, default=12,
                        help="Early stopping patience (0 = disabled)")
    args = parser.parse_args()

    # 1. Hardware
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 2. Data paths
    if args.derived:
        prep_dir = os.path.join(PROJECT_ROOT, "preprocessed_data_derived", f"fold_{args.fold}")
        data_source = "preprocessed_data_derived"
    else:
        prep_dir = os.path.join(PROJECT_ROOT, "preprocessed_data", f"fold_{args.fold}")
        data_source = "preprocessed_data"

    train_paths = (os.path.join(prep_dir, "train_X.npy"),
                   os.path.join(prep_dir, "train_y.npy"))
    val_paths = (os.path.join(prep_dir, "val_X.npy"),
                 os.path.join(prep_dir, "val_y.npy"))
    test_paths = (os.path.join(prep_dir, "test_X.npy"),
                  os.path.join(prep_dir, "test_y.npy"))

    # 3. Datasets
    train_dataset = EEGLazyDataset(*train_paths)
    val_dataset = EEGLazyDataset(*val_paths)
    test_dataset = EEGLazyDataset(*test_paths)

    print("\n--- Label Distributions ---")
    for name, ds in [("Train", train_dataset),
                     ("Val", val_dataset), ("Test", test_dataset)]:
        unique, counts = np.unique(ds.y, return_counts=True)
        dist = {LABEL_NAMES.get(u, u): c for u, c in zip(unique, counts)}
        print(f"  {name}: {len(ds)} epochs -> {dist}")

    # 4. Class weights
    train_labels = train_dataset.y  # Use numpy array directly from dataset

    # Liczymy ile jest próbki każdej klasy w treningu
    class_counts = np.bincount(train_labels)
    class_weights = len(train_labels) / (N_CLASSES * class_counts)  # Standard balanced weights
    class_weights = torch.tensor(class_weights, dtype=torch.float32)

    # Debug: print weights
    print(f"\nClass counts: {class_counts}")
    print(f"Class weights (for loss): {class_weights.numpy()}")

    # 5. DataLoaders with weighted sampling
    sample_weights = class_weights.numpy()[train_labels]
    weighted_sampler = WeightedRandomSampler(
        weights=sample_weights, num_samples=len(train_labels), replacement=True)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=False,
                               sampler=weighted_sampler, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                            shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size,
                             shuffle=False)

    # 6. Model
    n_channels = train_dataset.X.shape[2]
    seq_len = train_dataset.X.shape[1]
    print(f"\nChannels: {n_channels} | Seq len: {seq_len}")

    model = get_model(args.model_arch, n_channels=n_channels,
                      d_model=args.d_model, n_heads=args.n_heads,
                      n_classes=N_CLASSES).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {args.model_arch} ({n_params:,} params)")

    criterion = nn.CrossEntropyLoss(
                                    label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)

    scheduler_epochs = max(args.epochs, 2)
    pct_start = 0.1
    if pct_start * scheduler_epochs <= 1.0:
        pct_start = 1.1 / scheduler_epochs

    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,  # Scale with base lr
        epochs=scheduler_epochs,
        steps_per_epoch=len(train_loader),
        pct_start=pct_start
    )

    # 7. Run directory
    results_root = os.path.join(PROJECT_ROOT, "results")
    run_dir = create_run_dir(results_root, args.model_arch, args.run_name)
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    plots_dir = os.path.join(run_dir, "plots")
    print(f"Run dir: {run_dir}")

    # 8. Resume
    start_epoch = 1
    if args.resume and os.path.exists(args.resume):
        print(f"\nResuming from: {args.resume}")
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            model.load_state_dict(ckpt["model_state_dict"])
            if "optimizer_state_dict" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            if "scheduler_state_dict" in ckpt:
                scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            if "epoch" in ckpt:
                start_epoch = ckpt["epoch"] + 1
        else:
            model.load_state_dict(ckpt)

    # 9. Early stopping
    best_model_path = os.path.join(ckpt_dir, "best_model.pt")
    early_stopping = None
    if args.patience > 0:
        early_stopping = EarlyStopping(patience=args.patience,
                                       path=best_model_path, verbose=True)
        print(f"Early stopping: patience={args.patience}")

    # 10. Training loop
    end_epoch = start_epoch + args.epochs - 1
    best_val_acc, best_epoch = 0.0, start_epoch
    train_losses, val_losses, val_accs, test_accs = [], [], [], []

    print("\n" + "=" * 60)
    print("  TRAINING START")
    print("=" * 60)

    for epoch in range(start_epoch, end_epoch + 1):
        t_loss, t_acc = train_epoch(model, train_loader, criterion,
                                    optimizer, device, scheduler=scheduler)
        v_loss, v_acc = evaluate(model, val_loader, criterion, device)
        _, te_acc = evaluate(model, test_loader, criterion, device)

        train_losses.append(t_loss)
        val_losses.append(v_loss)
        val_accs.append(v_acc)
        test_accs.append(te_acc)

        print(f"Epoch {epoch:03d}/{end_epoch:03d} | "
              f"Train {t_loss:.4f} / {t_acc*100:.1f}% | "
              f"Val {v_loss:.4f} / {v_acc*100:.1f}% | "
              f"Test {te_acc*100:.1f}%")


        # Track best
        if v_acc > best_val_acc:
            best_val_acc, best_epoch = v_acc, epoch
            if early_stopping is None:
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "train_loss": t_loss, "val_loss": v_loss,
                }, best_model_path)
                print(f"  -> Best val acc: {v_acc*100:.2f}%")

        # Early stopping
        if early_stopping is not None:
            early_stopping(v_loss, model, optimizer, epoch, t_loss, scheduler)
            if early_stopping.early_stop:
                print(f"\nEarly stopping at epoch {epoch}")
                break

    print("=" * 60)

    # 11. Plots
    epochs_range = list(range(start_epoch, start_epoch + len(train_losses)))
    plot_losses(epochs_range, train_losses, val_losses,
                os.path.join(plots_dir, "loss.png"))
    plot_accuracies(epochs_range, val_accs, test_accs,
                    os.path.join(plots_dir, "accuracy.png"))

    # 12. Metrics CSV
    pd.DataFrame({
        "Epoch": epochs_range, "Train_Loss": train_losses,
        "Val_Loss": val_losses,
        "Val_Acc": [a * 100 for a in val_accs],
        "Test_Acc": [a * 100 for a in test_accs],
    }).to_csv(os.path.join(run_dir, "metrics.csv"), index=False)

    # 13. Final test evaluation (best model)
    print("\n--- Final Test (best model) ---")
    best_ckpt = torch.load(best_model_path, map_location=device,
                           weights_only=True)
    if isinstance(best_ckpt, dict) and "model_state_dict" in best_ckpt:
        model.load_state_dict(best_ckpt["model_state_dict"])
    else:
        model.load_state_dict(best_ckpt)

    test_loss, test_acc, y_true, y_pred = evaluate(
        model, test_loader, criterion, device, return_preds=True)
    print(f"Test Loss: {test_loss:.4f} | Acc: {test_acc*100:.2f}%")

    plot_confusion_matrix(y_true, y_pred,
                          os.path.join(plots_dir, "confusion_matrix.png"),
                          title=f"{args.model_arch} (best epoch {best_epoch})")

    report = save_classification_report(
        y_true, y_pred,
        os.path.join(run_dir, "classification_report.txt"))
    print(f"\n{report}")

    # 14. Model metadata
    save_model_metadata(
        run_dir, model_arch=args.model_arch,
        n_channels=n_channels, sequence_length=seq_len,
        d_model=args.d_model, n_heads=args.n_heads,
        n_classes=N_CLASSES, total_parameters=n_params,
        optimizer="AdamW", lr=args.lr,
        weight_decay=args.weight_decay,
        batch_size=args.batch_size,
        label_smoothing=args.label_smoothing,
        early_stopping_patience=args.patience,
        data_source=data_source,
        fold=args.fold,
        epochs_requested=args.epochs,
        epochs_trained=len(train_losses),
        best_epoch=best_epoch,
        best_val_acc=round(best_val_acc * 100, 2),
        test_acc=round(test_acc * 100, 2),
        test_loss=round(test_loss, 6),
        resumed_from=args.resume,
    )

    print(f"\nAll results saved to: {run_dir}")


if __name__ == "__main__":
    main()