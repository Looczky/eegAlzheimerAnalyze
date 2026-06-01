"""
EEG Transformer Training Script with K-Fold Cross Validation.

Outputs go to results/<run_name>/ with subdirectories for each fold's 
checkpoints, plots, metrics, and global CV metadata.

Usage:
    python train.py --epochs 30 --n-folds 5
    python train.py --model-arch transformer --epochs 20 --run-name my_exp
"""

import argparse
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.manifold import TSNE
from sklearn.metrics import (
    cohen_kappa_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader

from models import get_model, list_models
from models.base import EEGLazyDataset
from utils import (
    LABEL_NAMES, N_CLASSES, create_run_dir,
    evaluate, plot_accuracies, plot_confusion_matrix, plot_losses,
    save_classification_report, train_epoch,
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

def subject_majority_vote(y_true, y_pred, y_prob, subject_ids):
    """Aggregates epoch-level predictions to subject-level via majority vote and probability averaging."""
    from scipy import stats
    subjects = np.unique(subject_ids)
    
    subj_true, subj_pred, subj_prob = [], [], []
    for subj in subjects:
        mask = subject_ids == subj
        subj_true.append(y_true[mask][0])          # all epochs same label
        subj_pred.append(stats.mode(y_pred[mask]).mode)
        subj_prob.append(np.mean(y_prob[mask], axis=0))  # soft vote via avg probs
    
    return np.array(subj_true), np.array(subj_pred), np.array(subj_prob)

def plot_latent_tsne(plots_dir: str, features: np.ndarray, labels: np.ndarray):
    """Computes and plots t-SNE representations of the transformer's latent embeddings."""
    print("\nGenerating Latent Space t-SNE for the best model evaluation...")
    
    perplexity = min(30, max(5, len(features) // 4))
    tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity, max_iter=1000)
    tsne_results = tsne.fit_transform(features)
    
    plt.figure(figsize=(8, 6))
    unique_labels = np.unique(labels)
    for label_val in unique_labels:
        mask = (labels == label_val)
        label_name = LABEL_NAMES.get(label_val, f"Class {label_val}")
        plt.scatter(
            tsne_results[mask, 0], tsne_results[mask, 1], 
            label=label_name, alpha=0.75, edgecolors='none', s=25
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


def parse_arguments():
    """Parses command line arguments."""
    parser = argparse.ArgumentParser(description="Train EEG Transformer")
    parser.add_argument("--model-arch", type=str, default="transformer_cnn_cls",
                        choices=list_models(), help="Architecture to use")
    parser.add_argument("--run-name", type=str, default=None,
                        help="Custom run directory name (auto if omitted)")
    parser.add_argument("--resume", type=str, default=None,
                        help="Checkpoint path to resume from (advanced)")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--derived", action="store_true",
                        help="Use preprocessed_data_derived/")
    parser.add_argument("--n-folds", type=int, default=5,
                        help="Total number of folds for cross validation")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--n-heads", type=int, default=2)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    return parser.parse_args()


def setup_data(args, fold_idx):
    """Sets up data paths, datasets, class weights, and DataLoaders for a specific fold."""
    data_source = "preprocessed_data_derived_ACF" if args.derived else "preprocessed_data"
    prep_dir = os.path.join(PROJECT_ROOT, data_source, f"fold_{fold_idx}")

    paths = {
        "train": (os.path.join(prep_dir, "train_X.npy"), os.path.join(prep_dir, "train_y.npy")),
        "test": (os.path.join(prep_dir, "test_X.npy"), os.path.join(prep_dir, "test_y.npy"))
    }

    datasets = {k: EEGLazyDataset(*v) for k, v in paths.items()}

    print("\n--- Label Distributions ---")
    for name, ds in datasets.items():
        unique, counts = np.unique(ds.y, return_counts=True)
        dist = {LABEL_NAMES.get(u, u): c for u, c in zip(unique, counts)}
        print(f"  {name.capitalize()}: {len(ds)} epochs -> {dist}")

    # Class weights for FocalLoss
    train_labels = datasets["train"].y
    class_counts = np.bincount(train_labels)
    class_weights = len(train_labels) / (N_CLASSES * class_counts)
    # Manual adjustment
    # class_weights = [1.0,2.5,1.0]
    # raise ValueError()
    class_weights = torch.tensor(class_weights, dtype=torch.float32)

    # DataLoaders
    loaders = {
        "train": DataLoader(datasets["train"], batch_size=args.batch_size, shuffle=True, num_workers=2),
        "test": DataLoader(datasets["test"], batch_size=args.batch_size, shuffle=False)
    }

    n_channels = datasets["train"].X.shape[2]
    seq_len = datasets["train"].X.shape[1]

    subjects = {
        "test": np.load(os.path.join(prep_dir, "test_subjects.npy"), allow_pickle=True)
    }

    return loaders, class_weights, n_channels, seq_len, data_source, subjects


def setup_fold_environment(base_run_dir, fold_idx):
    """Creates directories and initializes history tracking dictionaries for a specific fold."""
    fold_dir = os.path.join(base_run_dir, f"fold_{fold_idx}")
    
    ckpt_dir = os.path.join(fold_dir, "checkpoints")
    plots_dir = os.path.join(fold_dir, "plots")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)
    
    print(f"Fold dir: {fold_dir}")

    # Standardize history dictionary for cleaner state management
    history = {
        "epochs": [], "train_losses": [], "train_accs": [],
        "test_accs": [], "test_aucs": [],
    }
    
    return fold_dir, ckpt_dir, plots_dir, history


def load_checkpoint_and_history(args, model, optimizer, scheduler, device, run_dir, history):
    """Loads previous weights and metric history if resuming a run."""
    start_epoch = 1

    if args.resume and os.path.exists(args.resume):
        print(f"\nResuming from checkpoint: {args.resume}")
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

        # Load historical metrics
        metrics_path = os.path.join(run_dir, "metrics.csv")
        if os.path.exists(metrics_path):
            old_metrics = pd.read_csv(metrics_path)
            history["epochs"] = old_metrics["Epoch"].tolist()
            history["train_losses"] = old_metrics["Train_Loss"].tolist()
            history["train_accs"] = (old_metrics["Train_Acc"] / 100.0).tolist()
            history["test_accs"] = (old_metrics["Test_Acc"] / 100.0).tolist()
            history["test_aucs"] = old_metrics["Test_AUC"].tolist() if "Test_AUC" in old_metrics else [0.0] * len(history["epochs"])

            print(f"Loaded previous metrics ({len(old_metrics)} epochs).")

    return start_epoch, history


def run_training_loop(args, model, loaders, criterion, optimizer, scheduler,
                      device, fold_dir, ckpt_dir, plots_dir, history, start_epoch):
    """Executes the core epoch loop including evaluation and saving."""
    last_model_path = os.path.join(ckpt_dir, "best_model.pt")
    end_epoch = start_epoch + args.epochs - 1

    for epoch in range(start_epoch, end_epoch + 1):
        # 1. Train
        t_loss, t_acc = train_epoch(model, loaders["train"], criterion, optimizer, device, epoch=epoch, warmup_epochs=10)
        scheduler.step()

        # 2. Evaluate Test Set
        _, te_acc, te_y_true, te_y_pred, te_probs = evaluate(
            model, loaders["test"], criterion, device, return_preds=True, return_probs=True
        )
        te_auc = roc_auc_score(te_y_true, te_probs, average='macro', multi_class='ovr')

        # 3. Update History
        history["epochs"].append(epoch)
        history["train_losses"].append(t_loss)
        history["train_accs"].append(t_acc)
        history["test_accs"].append(te_acc)
        history["test_aucs"].append(te_auc)

        # 4. Logging
        print(f"Epoch {epoch:03d}/{end_epoch:03d} | "
              f"Train Loss: {t_loss:.4f} ({t_acc*100:.1f}%) | "
              f"Test Acc: {te_acc*100:.1f}%")

        # 5. Save checkpoint after each epoch
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "train_loss": t_loss,
        }, last_model_path)

    # 6. Save final plots and CSV metrics for this fold
    plot_losses(history["epochs"], history["train_losses"], os.path.join(plots_dir, "loss.png"))
    plot_accuracies(history["epochs"], history["train_accs"], history["test_accs"], os.path.join(plots_dir, "accuracy.png"))

    pd.DataFrame({
        "Epoch": history["epochs"],
        "Train_Loss": history["train_losses"],
        "Train_Acc": [a * 100 for a in history["train_accs"]],
        "Test_Acc": [a * 100 for a in history["test_accs"]],
        "Test_AUC": history["test_aucs"],
    }).to_csv(os.path.join(fold_dir, "metrics.csv"), index=False)

    return last_model_path, end_epoch


def evaluate_final_model(args, model, loaders, criterion, device, best_model_path, 
                         best_epoch, fold_dir, plots_dir, test_subject_ids):  # ← new param
    """Loads the best model, evaluates it on the test set, creates plots, and returns fold metrics."""
    print("\n--- Final Evaluation (Best Model Checkpoint) ---")
    
    best_ckpt = torch.load(best_model_path, map_location=device, weights_only=True)
    if isinstance(best_ckpt, dict) and "model_state_dict" in best_ckpt:
        model.load_state_dict(best_ckpt["model_state_dict"])
    else:
        model.load_state_dict(best_ckpt)

    # 1. Setup hook for t-SNE latent space extraction
    captured_embeddings = []
    def forward_hook_fn(module, input, output):
        feat = input[0].detach().cpu()
        if feat.dim() > 2:
            feat = feat.view(feat.size(0), -1)
        captured_embeddings.append(feat.numpy())

    linear_layers = [m for m in model.modules() if isinstance(m, nn.Linear)]
    hook_handle = linear_layers[-1].register_forward_hook(forward_hook_fn) if linear_layers else None
    if not hook_handle:
        print("Warning: Could not locate nn.Linear layer. t-SNE extraction skipped.")

    # 2. Evaluate on Test Loader
    test_loss, test_acc, y_true, y_pred, y_prob = evaluate(
        model, loaders["test"], criterion, device, return_preds=True, return_probs=True
    )
    
    if hook_handle:
        hook_handle.remove()

    # 3. Epoch-level metrics
    test_f1    = f1_score(y_true, y_pred, average='macro')
    test_prec  = precision_score(y_true, y_pred, average='macro', zero_division=0)
    test_rec   = recall_score(y_true, y_pred, average='macro', zero_division=0)
    test_kappa = cohen_kappa_score(y_true, y_pred)
    test_auc   = roc_auc_score(y_true, y_prob, average='macro', multi_class='ovr')

    print(f"[Epoch-level]   Loss: {test_loss:.4f} | Acc: {test_acc*100:.2f}% | "
          f"F1: {test_f1:.4f} | Kappa: {test_kappa:.4f} | AUC: {test_auc:.4f}")

    # 4. Subject-level metrics
    subj_true, subj_pred, subj_prob = subject_majority_vote(
        np.array(y_true), np.array(y_pred), np.array(y_prob), test_subject_ids
    )
    subj_acc   = np.mean(subj_true == subj_pred)
    subj_f1    = f1_score(subj_true, subj_pred, average='macro')
    subj_prec  = precision_score(subj_true, subj_pred, average='macro', zero_division=0)
    subj_rec   = recall_score(subj_true, subj_pred, average='macro', zero_division=0)
    subj_kappa = cohen_kappa_score(subj_true, subj_pred)
    subj_auc   = roc_auc_score(subj_true, subj_prob, average='macro', multi_class='ovr')

    print(f"[Subject-level] N={len(subj_true)} subjects | Acc: {subj_acc*100:.2f}% | "
          f"F1: {subj_f1:.4f} | Kappa: {subj_kappa:.4f} | AUC: {subj_auc:.4f}")

    # 5. t-SNE Plot
    if captured_embeddings:
        all_features = np.concatenate(captured_embeddings, axis=0)
        plot_latent_tsne(plots_dir, all_features, np.array(y_true))

    # 6. Confusion matrices — both epoch and subject level
    plot_confusion_matrix(y_true, y_pred,
                          os.path.join(plots_dir, "confusion_matrix_epoch.png"),
                          title=f"{args.model_arch} epoch-level (best epoch {best_epoch})")
    plot_confusion_matrix(subj_true, subj_pred,
                          os.path.join(plots_dir, "confusion_matrix_subject.png"),
                          title=f"{args.model_arch} subject-level (best epoch {best_epoch})")

    save_classification_report(y_true, y_pred,
                               os.path.join(fold_dir, "classification_report_epoch.txt"))
    save_classification_report(subj_true, subj_pred,
                               os.path.join(fold_dir, "classification_report_subject.txt"))

    return {
        # Epoch-level
        "test_loss": test_loss,
        "test_acc": test_acc * 100,
        "test_f1": test_f1,
        "test_prec": test_prec,
        "test_rec": test_rec,
        "test_kappa": test_kappa,
        "test_auc": test_auc,
        # Subject-level
        "subj_acc": subj_acc * 100,
        "subj_f1": subj_f1,
        "subj_prec": subj_prec,
        "subj_rec": subj_rec,
        "subj_kappa": subj_kappa,
        "subj_auc": subj_auc,
    }


def main():
    args = parse_arguments()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Setup Base Run Environment 
    # Everything happens inside this parent directory
    results_root = os.path.join(PROJECT_ROOT, "results")
    if args.resume:
        # If resuming, assume args.resume points to the parent directory of the fold.
        # Note: robust CV resuming requires advanced logic; keeping simple fallback.
        base_run_dir = str(Path(args.resume).resolve().parents[2])
    else:
        base_run_dir = create_run_dir(results_root, args.model_arch, args.run_name)

    print(f"\nParent Run Directory: {base_run_dir}")
    
    cv_metrics = []
    
    # Iterate over all K folds
    for fold in range(args.n_folds):
        print("\n" + "=" * 80)
        print(f"  CROSS VALIDATION - FOLD {fold}/{args.n_folds - 1}")
        print("=" * 80)
        
        # 1. Setup Data for specific fold
        loaders, class_weights, n_channels, seq_len, data_source, subjects = setup_data(args, fold)

        # 2. Re-initialize Model, Loss, Optimizer per fold (prevents data leakage)
        model = get_model(args.model_arch, n_channels=n_channels, d_model=args.d_model, 
                          n_heads=args.n_heads, n_classes=N_CLASSES).to(device)
        
        if fold == 0:
            print(f"\nChannels: {n_channels} | Seq len: {seq_len}")
            print(f"Model: {args.model_arch} ({sum(p.numel() for p in model.parameters()):,} params)")

        criterion = FocalLoss(alpha=class_weights.to(device), gamma=1.5, label_smoothing=args.label_smoothing).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

        # 3. Setup Fold File System
        fold_dir, ckpt_dir, plots_dir, history = setup_fold_environment(base_run_dir, fold)

        warmup_epochs = 10
        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs
        )
        cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(args.epochs - warmup_epochs, 1), eta_min=1e-6
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[warmup_epochs]
        )

        start_epoch, history = load_checkpoint_and_history(
            args, model, optimizer, scheduler, device, fold_dir, history
        )

        # 4. Train Model for this fold
        best_model_path, best_epoch = run_training_loop(
            args, model, loaders, criterion, optimizer, scheduler, device,
            fold_dir, ckpt_dir, plots_dir, history, start_epoch
        )

        # 5. Evaluate and extract final metrics
        fold_results = evaluate_final_model(
            args, model, loaders, criterion, device, best_model_path, best_epoch, 
            fold_dir, plots_dir, test_subject_ids=subjects['test']
        )
        
        # Keep track of metrics for final aggregate
        fold_results["fold"] = fold
        fold_results["best_epoch"] = best_epoch
        cv_metrics.append(fold_results)

    # ---------------------------------------------------------
    # Cross-Validation Aggregation & Saving
    # ---------------------------------------------------------
    print("\n" + "=" * 80)
    print("  CROSS VALIDATION SUMMARY")
    print("=" * 80)
    
    cv_df = pd.DataFrame(cv_metrics)
    
    # Calculate Averages and Standard Deviations
    averages = cv_df.drop(columns=["fold", "best_epoch"]).mean().to_dict()
    stds = cv_df.drop(columns=["fold", "best_epoch"]).std().to_dict()

    print(f"Average Test Acc:  {averages['test_acc']:.2f}% (± {stds['test_acc']:.2f})  [epoch]")
    print(f"Average Test F1:   {averages['test_f1']:.4f} (± {stds['test_f1']:.4f})  [epoch]")
    print(f"Average Subj Acc:  {averages['subj_acc']:.2f}% (± {stds['subj_acc']:.2f})  [subject]")
    print(f"Average Subj F1:   {averages['subj_f1']:.4f} (± {stds['subj_f1']:.4f})  [subject]")
    print(f"Average Subj AUC:  {averages['subj_auc']:.4f} (± {stds['subj_auc']:.4f})  [subject]")

    # Combine into Final Metadata Dictionary
    final_metadata = {
        "model_architecture": args.model_arch,
        "hyperparameters": {
            "d_model": args.d_model,
            "n_heads": args.n_heads,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "epochs": args.epochs,
            "label_smoothing": args.label_smoothing
        },
        "cross_validation": {
            "n_folds": args.n_folds,
            "data_source": data_source,
            "results_per_fold": cv_metrics,
            "average_metrics": averages,
            "std_metrics": stds
        }
    }

    # Save Metadata to JSON and summary to CSV in the parent directory
    with open(os.path.join(base_run_dir, "cv_metadata.json"), "w") as f:
        json.dump(final_metadata, f, indent=4)
        
    cv_df.to_csv(os.path.join(base_run_dir, "cv_summary.csv"), index=False)
    
    print(f"\nAll cross-validation results and metadata saved securely to: {base_run_dir}")

if __name__ == "__main__":
    main()