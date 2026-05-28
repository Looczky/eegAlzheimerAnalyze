"""
EEG Transformer Training Script.

Outputs go to results/<run_name>/ with checkpoints, plots, metrics, metadata.

Usage:
    python train.py --epochs 30
    python train.py --model-arch transformer --epochs 20 --run-name my_exp
    python train.py --resume results/.../checkpoints/epoch_010.pt --epochs 10
"""

import argparse
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pathlib import Path
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score
from sklearn.manifold import TSNE  # <--- Added for latent space embedding visualization
import matplotlib.pyplot as plt

from models import get_model, list_models
from models.base import EEGLazyDataset
from utils import (
    LABEL_NAMES, N_CLASSES, EarlyStoppingF1, create_run_dir,
    evaluate, plot_accuracies, plot_confusion_matrix, plot_losses,
    save_classification_report, save_model_metadata, train_epoch,
)

PROJECT_ROOT = Path(__file__).parent.parent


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


def plot_latent_tsne(plots_dir: str, features: np.ndarray, labels: np.ndarray):
    """Computes and plots t-SNE representations of the transformer's latent embeddings."""
    print("Generating Latent Space t-SNE for the best model evaluation...")
    
    # Safeguard perplexity setting against small test batches
    perplexity = min(30, max(5, len(features) // 4))
    tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity, max_iter=1000)
    tsne_results = tsne.fit_transform(features)
    
    plt.figure(figsize=(8, 6))
    
    # Map classes dynamically using names provided from utils
    unique_labels = np.unique(labels)
    for label_val in unique_labels:
        mask = (labels == label_val)
        label_name = LABEL_NAMES.get(label_val, f"Class {label_val}")
        plt.scatter(
            tsne_results[mask, 0], 
            tsne_results[mask, 1], 
            label=label_name,
            alpha=0.75, 
            edgecolors='none', 
            s=25
        )
    
    plt.legend(loc='best')
    plt.title("Transformer Latent Representation Space (Best Checkpoint)")
    plt.xlabel("t-SNE Dimension 1")
    plt.ylabel("t-SNE Dimension 2")
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.tight_layout()
    
    output_path = os.path.join(plots_dir, "latent_tsne.png")
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Latent t-SNE plot saved successfully to: {output_path}")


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

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=2)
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

    # manual_weights = torch.tensor([1.0, 1.8, 1.0], dtype=torch.float32).to(device)
    criterion = FocalLoss(alpha=class_weights, gamma=1.5, 
                          label_smoothing=args.label_smoothing).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)

    # 7. Run directory
    results_root = os.path.join(PROJECT_ROOT, "results")

    if args.resume:
        run_dir = str(Path(args.resume).resolve().parents[1])
    else:
        run_dir = create_run_dir(results_root, args.model_arch, args.run_name)
    
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    plots_dir = os.path.join(run_dir, "plots")
    print(f"Run dir: {run_dir}")

    # 8. Resume
    start_epoch = 1

    total_epochs = start_epoch + args.epochs - 1
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(total_epochs,2), eta_min=1e-6)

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
        early_stopping = EarlyStoppingF1(patience=args.patience,
                                       path=best_model_path, verbose=True)
        print(f"Early stopping: patience={args.patience}")

    # 10. Training loop
    end_epoch = start_epoch + args.epochs - 1
    metrics_path = os.path.join(run_dir, "metrics.csv")

    # Default empty history
    train_losses, val_losses = [], []
    val_accs, test_accs = [], []
    epochs_range = []

    best_val_acc = 0.0
    best_epoch = start_epoch

    # Resume history if metrics.csv exists
    if args.resume and os.path.exists(metrics_path):
        old_metrics = pd.read_csv(metrics_path)

        epochs_range = old_metrics["Epoch"].tolist()
        train_losses = old_metrics["Train_Loss"].tolist()
        val_losses = old_metrics["Val_Loss"].tolist()
        val_accs = (old_metrics["Val_Acc"] / 100.0).tolist()
        test_accs = (old_metrics["Test_Acc"] / 100.0).tolist()

        # Recover best validation accuracy
        best_idx = old_metrics["Val_Acc"].idxmax()
        best_val_acc = old_metrics.loc[best_idx, "Val_Acc"] / 100.0
        best_epoch = int(old_metrics.loc[best_idx, "Epoch"])

        print(f"\nLoaded previous metrics ({len(old_metrics)} epochs)")
        print(f"Best previous val acc: {best_val_acc*100:.2f}% at epoch {best_epoch}")

    print("\n" + "=" * 60)
    print("  TRAINING START")
    print("=" * 60)

    for epoch in range(start_epoch, end_epoch + 1):
        t_loss, t_acc = train_epoch(model, train_loader, criterion,
                                    optimizer, device, scheduler=scheduler)
        
        v_loss, v_acc, val_y_true, val_y_pred = evaluate(model, val_loader, criterion, device, return_preds=True)
        _, te_acc, _, _ = evaluate(model, test_loader, criterion, device, return_preds=True)

        val_f1 = f1_score(val_y_true, val_y_pred, average='macro')

        epochs_range.append(epoch)
        train_losses.append(t_loss)
        val_losses.append(v_loss)
        val_accs.append(v_acc)
        test_accs.append(te_acc)

        print(f"Epoch {epoch:03d}/{end_epoch:03d} | "
              f"Train {t_loss:.4f} / {t_acc*100:.1f}% | "
              f"Val {v_loss:.4f} / {v_acc*100:.1f}% (F1: {val_f1:.4f}) | "
              f"Test {te_acc*100:.1f}%")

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

        if early_stopping is not None:
            early_stopping(val_f1, model, optimizer, epoch, t_loss, scheduler)
            if early_stopping.early_stop:
                print(f"\nEarly stopping at epoch {epoch}")
                break

    print("=" * 60)

    # 11. Plots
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

    # ---- HOOK SETUP TO TRAFFIC LATENT EMBEDDINGS ----
    captured_embeddings = []
    def forward_hook_fn(module, input, output):
        feat = input[0].detach().cpu()
        if feat.dim() > 2:
            feat = feat.view(feat.size(0), -1)
        captured_embeddings.append(feat.numpy())

    # Find linear classification target layer
    linear_layers = [m for m in model.modules() if isinstance(m, nn.Linear)]
    hook_handle = None
    if linear_layers:
        hook_handle = linear_layers[-1].register_forward_hook(forward_hook_fn)
    else:
        print("Warning: Could not automatically locate an nn.Linear layer. t-SNE extraction skipped.")

    # Run actual validation evaluation loop tracking hook updates
    test_loss, test_acc, y_true, y_pred = evaluate(
        model, test_loader, criterion, device, return_preds=True)
    print(f"Test Loss: {test_loss:.4f} | Acc: {test_acc*100:.2f}%")

    # Clean unregister of processing hook handles
    if hook_handle is not None:
        hook_handle.remove()

    # Generate and save t-SNE visualization mapping feature points
    if captured_embeddings:
        all_features = np.concatenate(captured_embeddings, axis=0)
        plot_latent_tsne(plots_dir, all_features, np.array(y_true))

    # 14. Extra Visualizations and Logging Reports
    plot_confusion_matrix(y_true, y_pred,
                          os.path.join(plots_dir, "confusion_matrix.png"),
                          title=f"{args.model_arch} (best epoch {best_epoch})")

    report = save_classification_report(
        y_true, y_pred,
        os.path.join(run_dir, "classification_report.txt"))
    print(f"\n{report}")

    # 15. Model metadata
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