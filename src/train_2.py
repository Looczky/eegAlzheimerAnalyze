import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import f1_score, confusion_matrix
from sklearn.manifold import TSNE  # <--- Added for latent space visualization
import matplotlib.pyplot as plt
from pathlib import Path
from typing import List

# Assuming these are imported from your local setup
from models import get_model
from utils import unique_sorted_string, EEGAugment, EarlyStoppingF1
from models.base import EEGLazyDataset

PROJECT_ROOT = Path(__file__).parent.parent

def parse_args():
    parser = argparse.ArgumentParser(description="Train 2D EEG Model across Folds")
    parser.add_argument('-g', '--groups', type=unique_sorted_string, required=True)
    parser.add_argument('-m', '--model_arch', type=str, required=True)
    parser.add_argument('-e', '--epochs', type=int, default=30)
    parser.add_argument('--run-id', type=str, required=True, help="Unique identifier for this experimental run")
    parser.add_argument('--num-folds', type=int, default=5, help="Total number of cross-validation folds")
    return parser.parse_args()

def load_data(groups: str, fold_id: int):
    data_path = PROJECT_ROOT / f'preprocessed_data_derived_{groups}'
    fold_dir = data_path / f"fold_{fold_id}"

    train_paths = (fold_dir / "train_X.npy", fold_dir / "train_y.npy")
    val_paths = (fold_dir / "val_X.npy", fold_dir / "val_y.npy")
    test_paths = (fold_dir / "test_X.npy", fold_dir / "test_y.npy")

    return (
        EEGLazyDataset(*train_paths),
        EEGLazyDataset(*val_paths),
        EEGLazyDataset(*test_paths)
    )

def get_data_loaders(train, val, test, batch_size: int) -> List[DataLoader]:
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader

def plot_and_save_metrics(run_dir: Path, fold_id: int, history: dict):
    """Plots training/validation metrics for a specific fold."""
    epochs = range(1, len(history['train_loss']) + 1)
    
    plt.figure(figsize=(12, 4))
    
    # Loss Plot
    plt.subplot(1, 3, 1)
    plt.plot(epochs, history['train_loss'], label='Train Loss')
    plt.plot(epochs, history['val_loss'], label='Val Loss')
    plt.title(f'Fold {fold_id} Loss')
    plt.xlabel('Epochs')
    plt.legend()
    
    # Accuracy Plot
    plt.subplot(1, 3, 2)
    plt.plot(epochs, history['train_acc'], label='Train Acc')
    plt.plot(epochs, history['val_acc'], label='Val Acc')
    plt.title(f'Fold {fold_id} Accuracy')
    plt.xlabel('Epochs')
    plt.legend()

    # F1 Plot
    plt.subplot(1, 3, 3)
    plt.plot(epochs, history['val_f1'], label='Val Macro F1', color='green')
    plt.title(f'Fold {fold_id} Macro F1')
    plt.xlabel('Epochs')
    plt.legend()

    plt.tight_layout()
    plt.savefig(run_dir / f"fold_{fold_id}_metrics.png")
    plt.close()

def plot_confusion_matrix(run_dir: Path, cm: np.ndarray, title: str, filename: str):
    """Saves a clean confusion matrix plot."""
    plt.figure(figsize=(5, 5))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title(title)
    plt.colorbar()
    
    classes = list(range(cm.shape[0]))
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes)
    plt.yticks(tick_marks, classes)
    
    thresh = cm.max() / 2.
    for i, j in np.ndindex(cm.shape):
        plt.text(j, i, format(cm[i, j], 'd'),
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black")

    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(run_dir / filename)
    plt.close()

def plot_latent_tsne(run_dir: Path, fold_id: int, features: np.ndarray, labels: np.ndarray):
    """Computes and plots t-SNE representations of the model's latent embeddings."""
    print(f"Generating Latent Space t-SNE for Fold {fold_id}...")
    
    # Perplexity safeguard in case the test set size is exceptionally small
    perplexity = min(30, max(5, len(features) // 4))
    tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity, max_iter=1000)
    tsne_results = tsne.fit_transform(features)
    
    plt.figure(figsize=(7, 6))
    scatter = plt.scatter(
        tsne_results[:, 0], 
        tsne_results[:, 1], 
        c=labels, 
        cmap='prism', 
        alpha=0.75, 
        edgecolors='none', 
        s=20
    )
    
    plt.colorbar(scatter, ticks=np.unique(labels), label='Class Label')
    plt.title(f"Model Latent Representation Space (Fold {fold_id})")
    plt.xlabel("t-SNE Dimension 1")
    plt.ylabel("t-SNE Dimension 2")
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.tight_layout()
    
    plt.savefig(run_dir / f"fold_{fold_id}_latent_tsne.png", dpi=150)
    plt.close()
    print(f"Latent t-SNE plot saved successfully to {run_dir}")

def main():
    args = parse_args()
    
    # Setup Output Directory Structure
    run_dir = PROJECT_ROOT / "results" / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    
    # Track performance metrics across all folds
    fold_test_accuracies = []
    fold_test_f1_scores = []
    
    # Determine number of classes dynamically based on your loaded setup downstream
    global_cm = None 

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    augmentor = (
        EEGAugment()
        .with_channel_dropout(p=0.1, drop_prob=0.05)
        .with_ft_surrogate(p=0.2)
        # .with_time_reverse(p=0.2)
        # .with_sign_flip(p=0.2)
        .with_channel_shuffle(p=0.3)
        .build()
    )

    print(f"Starting cross-validation execution. Results will save to: {run_dir}\n")

    for fold in range(args.num_folds):
        print(f"==================== FOLD {fold} ====================")
        
        train_data, val_data, test_data = load_data(groups=args.groups, fold_id=fold)
        train_loader, val_loader, test_loader = get_data_loaders(train_data, val_data, test_data, 64)

        # Re-initialize model architecture per fold
        model = get_model(name=args.model_arch).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-3)
        
        # Scheduler setup (updates learning rate dynamically every epoch)
        scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
        
        # Instantiate early stopping dedicated to this fold's path
        checkpoint_path = run_dir / f"best_model_fold_{fold}.pt"
        early_stopping = EarlyStoppingF1(patience=15, delta=0.01, path=str(checkpoint_path), verbose=True)

        # Class Weights Calculation
        train_labels = np.array([label for _, label in train_data])
        unique_classes = np.unique(train_labels)
        num_classes = len(unique_classes)
        
        # Initialize global confusion matrix shape dynamically on the first fold loop
        if global_cm is None or global_cm is None:
            global_cm = np.zeros((num_classes, num_classes), dtype=int)

        weights = compute_class_weight(class_weight='balanced', classes=unique_classes, y=train_labels)
        class_weights = torch.tensor(weights, dtype=torch.float).to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=1e-3)

        # Track history for plotting
        history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [], 'val_f1': []}

        for epoch in range(args.epochs):
            # -------------------------
            # TRAINING LOOP
            # -------------------------
            model.train()
            train_loss, train_correct, train_total = 0.0, 0, 0

            for x, y in train_loader:
                x, y = x.to(device), y.to(device)
                x = augmentor(x)

                optimizer.zero_grad()
                logits = model(x)
                loss = criterion(logits, y)
                loss.backward()
                optimizer.step()

                train_loss += loss.item() * x.size(0)
                preds = logits.argmax(dim=1)
                train_correct += (preds == y).sum().item()
                train_total += y.size(0)

            train_loss /= train_total
            train_acc = train_correct / train_total

            # -------------------------
            # VALIDATION LOOP
            # -------------------------
            model.eval()
            val_loss, val_correct, val_total = 0.0, 0, 0
            val_preds, val_targets = [], []

            with torch.no_grad():
                for x, y in val_loader:
                    x, y = x.to(device), y.to(device)
                    logits = model(x)
                    loss = criterion(logits, y)
                    
                    val_loss += loss.item() * x.size(0)
                    preds = logits.argmax(dim=1)
                    val_correct += (preds == y).sum().item()
                    val_total += y.size(0)
                    
                    val_preds.extend(preds.cpu().numpy())
                    val_targets.extend(y.cpu().numpy())

            val_loss /= val_total
            val_acc = val_correct / val_total
            val_f1 = f1_score(val_targets, val_preds, average='macro')

            # Advance the Learning Rate Scheduler
            scheduler.step()

            # Record History
            history['train_loss'].append(train_loss)
            history['train_acc'].append(train_acc)
            history['val_loss'].append(val_loss)
            history['val_acc'].append(val_acc)
            history['val_f1'].append(val_f1)

            print(
                f"Epoch {epoch+1:02d}/{args.epochs} | "
                f"Train Loss: {train_loss:.4f} - Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f} - Acc: {val_acc:.4f} - MacroF1: {val_f1:.4f}"
            )

            # Check Early Stopping
            early_stopping(val_f1, model, optimizer, epoch, train_loss, scheduler)
            if early_stopping.early_stop:
                print("Early stopping triggered execution cut-off.")
                break

        # Save optimization curve visualizations
        plot_and_save_metrics(run_dir, fold, history)

        # -------------------------
        # CRITICAL: RESTORE BEST MODEL FOR EVALUATION
        # -------------------------
        print(f"Loading optimal checkpoint from {checkpoint_path} for evaluation phase...")
        checkpoint = torch.load(checkpoint_path)
        model.load_state_dict(checkpoint['model_state_dict'])

        # -------------------------
        # FINAL TESTING & LATENT FEATURE CAPTURE LOOP (Per Fold)
        # -------------------------
        model.eval()
        test_correct, test_total = 0, 0
        test_preds, test_targets = [], []
        
        # Hook setup to trap deep embeddings
        captured_embeddings = []
        def forward_hook_fn(module, input, output):
            # input[0] is the tensor entering the linear classification layer
            feat = input[0].detach().cpu()
            # If the features are multi-dimensional (e.g. Conv outputs), flatten them
            if feat.dim() > 2:
                feat = feat.view(feat.size(0), -1)
            captured_embeddings.append(feat.numpy())

        # Locate the final linear layer inside the model
        linear_layers = [m for m in model.modules() if isinstance(m, nn.Linear)]
        hook_handle = None
        if linear_layers:
            hook_handle = linear_layers[-1].register_forward_hook(forward_hook_fn)
        else:
            print("Warning: Could not identify an nn.Linear layer. Embedding extraction skipped.")

        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                preds = logits.argmax(dim=1)
                
                test_correct += (preds == y).sum().item()
                test_total += y.size(0)
                test_preds.extend(preds.cpu().numpy())
                test_targets.extend(y.cpu().numpy())

        # Remove the hook cleanly to avoid stacking memory footprint in subsequent folds
        if hook_handle is not None:
            hook_handle.remove()

        test_acc = test_correct / test_total
        test_f1 = f1_score(test_targets, test_preds, average='macro')
        
        fold_test_accuracies.append(test_acc)
        fold_test_f1_scores.append(test_f1)

        # Compute fold specific confusion matrix and aggregate
        fold_cm = confusion_matrix(test_targets, test_preds, labels=unique_classes)
        global_cm += fold_cm

        print(f"Fold {fold} Assessment Complete -> Test Acc: {test_acc:.4f} | Test Macro F1: {test_f1:.4f}")

        # Trigger Latent Space t-SNE Plot generation if features were successfully trapped
        if captured_embeddings:
            all_features = np.concatenate(captured_embeddings, axis=0)
            all_targets = np.array(test_targets)
            plot_latent_tsne(run_dir, fold, all_features, all_targets)
        print("\n")

    # -------------------------
    # SCIENTIFIC AGGREGATION & REPORTING
    # -------------------------
    mean_acc, std_acc = np.mean(fold_test_accuracies), np.std(fold_test_accuracies)
    mean_f1, std_f1 = np.mean(fold_test_f1_scores), np.std(fold_test_f1_scores)

    print("==================================================")
    print("                FINAL SCIENTIFIC REPORT           ")
    print("==================================================")
    print(f"Overall Test Accuracy: {mean_acc:.4f} ± {std_acc:.4f}")
    print(f"Overall Macro F1-Score: {mean_f1:.4f} ± {std_f1:.4f}")
    print("==================================================")

    # Write summary document
    with open(run_dir / "scientific_summary.txt", "w") as f:
        f.write(f"Group: {args.groups}\nModel Architecture: {args.model_arch}\n")
        f.write(f"Test Accuracy: {mean_acc:.4f} ± {std_acc:.4f}\n")
        f.write(f"Macro F1-Score: {mean_f1:.4f} ± {std_f1:.4f}\n")

    # Plot and save aggregate cross-fold confusion matrix
    plot_confusion_matrix(run_dir, global_cm, title="Aggregated Confusion Matrix", filename="global_confusion_matrix.png")

if __name__ == "__main__":
    main()