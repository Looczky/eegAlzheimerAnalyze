import argparse
import json
from datetime import datetime
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.optim.swa_utils import AveragedModel, SWALR, update_bn
import torch.nn.functional as F
from sklearn.metrics import (
    f1_score, confusion_matrix, classification_report,
    roc_auc_score, cohen_kappa_score, matthews_corrcoef,
    balanced_accuracy_score, precision_score, recall_score,
)
from sklearn.manifold import TSNE
from sklearn.preprocessing import label_binarize
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from typing import List

from models import get_model
from utils import unique_sorted_string, EEGAugment
from models.base import EEGLazyDataset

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
}


# ── Argument Parsing ──────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Train 2D EEG Model across Folds")
    parser.add_argument('-g', '--groups', type=unique_sorted_string, required=True)
    parser.add_argument('-m', '--model_arch', type=str, required=True)
    parser.add_argument('-e', '--epochs', type=int, default=30)
    parser.add_argument('--run-id', type=str, required=True,
                        help="Unique identifier for this experimental run")
    parser.add_argument('--num-folds', type=int, default=5,
                        help="Total number of cross-validation folds")
    parser.add_argument('--no-aug', action='store_true',
                        help="Disable train-time data augmentation (clean baseline / ablation)")
    parser.add_argument('--no-tta', action='store_true',
                        help="Disable test-time augmentation (use only the clean forward pass)")
    parser.add_argument('--derived', action='store_true')
    return parser.parse_args()


def build_label_map(groups: str):
    """
    Returns two dicts:
      idx_to_char  – integer label → group character  (e.g. {0: 'A', 1: 'C'})
      idx_to_name  – integer label → display name     (e.g. {0: 'Alzheimer', 1: 'Healthy'})

    The mapping is alphabetical (matching unique_sorted_string) so it is always
    consistent with the preprocessing step:
        dynamic_mapping = {group_char: idx for idx, group_char in enumerate(groups)}
    """
    idx_to_char = {idx: ch for idx, ch in enumerate(sorted(set(groups)))}
    idx_to_name = {idx: GROUP_NAMES.get(ch, ch) for idx, ch in idx_to_char.items()}
    return idx_to_char, idx_to_name


# ── Data Loading ──────────────────────────────────────────────────────────

def load_data(groups: str, fold_id: int, derived: bool = False):
    if derived:
        data_path = PROJECT_ROOT / f'preprocessed_data_derived_{groups}'
    else:
        data_path = PROJECT_ROOT / f'preprocessed_data_{groups}'
    fold_dir  = data_path / f"fold_{fold_id}"

    train_paths = (fold_dir / "train_X.npy", fold_dir / "train_y.npy")
    test_paths  = (fold_dir / "test_X.npy",  fold_dir / "test_y.npy")

    test_subjects = np.load(fold_dir / "test_subjects.npy", allow_pickle=True)

    return (
        EEGLazyDataset(*train_paths),
        EEGLazyDataset(*test_paths),
        test_subjects,
    )


def get_data_loaders(train, test, batch_size: int) -> List[DataLoader]:
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True,  num_workers=2)
    test_loader  = DataLoader(test,  batch_size=batch_size, shuffle=False)
    return train_loader, test_loader


# ── Subject-level Majority Vote ───────────────────────────────────────────

def subject_majority_vote(y_true, y_pred, y_prob, subject_ids):
    """
    Aggregates epoch-level predictions to subject-level.
    Uses hard majority vote for class prediction and
    probability averaging for soft AUC-style scoring.
    """
    subjects = np.unique(subject_ids)
    subj_true, subj_pred, subj_prob = [], [], []

    for subj in subjects:
        mask = subject_ids == subj
        subj_true.append(y_true[mask][0])
        subj_pred.append(stats.mode(y_pred[mask]).mode)
        subj_prob.append(np.mean(y_prob[mask], axis=0))

    return np.array(subj_true), np.array(subj_pred), np.array(subj_prob)


# ── Metric Helpers ────────────────────────────────────────────────────────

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
    acc      = np.mean(np.array(y_true) == np.array(y_pred))
    f1_macro = f1_score(y_true, y_pred, average='macro',    zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    prec     = precision_score(y_true, y_pred, average='macro',    zero_division=0)
    rec      = recall_score(y_true, y_pred, average='macro',       zero_division=0)
    bal_acc  = balanced_accuracy_score(y_true, y_pred)
    kappa    = cohen_kappa_score(y_true, y_pred)
    mcc      = matthews_corrcoef(y_true, y_pred)
    auc      = compute_auc(np.array(y_true), np.array(y_prob), unique_classes)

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


# ── Plotting Helpers ──────────────────────────────────────────────────────

def plot_and_save_metrics(run_dir: Path, fold_id: int, history: dict):
    """Plots training metrics for a specific fold."""
    epochs = range(1, len(history['train_loss']) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].plot(epochs, history['train_loss'], label='Trening')
    axes[0].set_title(f'Fold {fold_id} – Strata')
    axes[0].set_xlabel('Epoka')
    axes[0].legend()

    axes[1].plot(epochs, history['train_acc'], label='Trening')
    axes[1].set_title(f'Fold {fold_id} – Dokładność')
    axes[1].set_xlabel('Epoka')
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(run_dir / f"fold_{fold_id}_metrics.png", dpi=120)
    plt.close()


def plot_confusion_matrix(
    run_dir: Path,
    cm: np.ndarray,
    title: str,
    filename: str,
    class_names: List[str],
    normalize: bool = False,
):
    """
    Saves a confusion matrix plot with human-readable class names on both axes.

    Parameters
    ----------
    class_names : list of str
        Ordered list matching the integer labels 0, 1, 2, …
        e.g. ['Alzheimer', 'Healthy'] or ['Alzheimer', 'FTD', 'Healthy']
    normalize : bool
        If True, show row-normalised percentages as well as raw counts.
    """
    if normalize:
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)
    else:
        cm_norm = None

    fig, ax = plt.subplots(figsize=(max(4, len(class_names) * 1.8),
                                    max(4, len(class_names) * 1.8)))

    display_cm = cm_norm if normalize else cm
    im = ax.imshow(display_cm, interpolation='nearest', cmap=plt.cm.Blues,
                   vmin=0, vmax=(1.0 if normalize else None))
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    tick_marks = np.arange(len(class_names))
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(class_names, rotation=30, ha='right', fontsize=11)
    ax.set_yticklabels(class_names, fontsize=11)

    thresh = display_cm.max() / 2.0
    for i, j in np.ndindex(cm.shape):
        if normalize:
            cell_text = f"{cm[i, j]}\n({cm_norm[i, j]:.1%})"
        else:
            cell_text = str(cm[i, j])
        ax.text(j, i, cell_text,
                ha='center', va='center', fontsize=10,
                color='white' if display_cm[i, j] > thresh else 'black')

    ax.set_ylabel('Klasa rzeczywista', fontsize=12)
    ax.set_xlabel('Klasa predyktowana', fontsize=12)
    ax.set_title(title, fontsize=13, pad=12)
    plt.tight_layout()
    plt.savefig(run_dir / filename, dpi=130)
    plt.close()


def plot_latent_tsne(
    run_dir: Path,
    fold_id: int,
    features: np.ndarray,
    labels: np.ndarray,
    idx_to_name: dict,
):
    """
    Computes and plots a t-SNE of the model's latent embeddings.

    Each class gets a distinct, opaque colour from a qualitative palette.
    A proper legend replaces the continuous (and misleading) colorbar.
    """
    print(f"  Generating t-SNE for Fold {fold_id}  (n={len(features)})…")

    unique_labels = sorted(np.unique(labels))
    n_classes     = len(unique_labels)

    # Use a qualitative palette that works for 2–10 classes
    palette = plt.get_cmap('tab10')
    colors  = {lbl: palette(i / max(n_classes - 1, 1)) for i, lbl in enumerate(unique_labels)}

    perplexity   = min(30, max(5, len(features) // 4))
    tsne         = TSNE(n_components=2, random_state=42,
                        perplexity=perplexity, max_iter=1000)
    tsne_results = tsne.fit_transform(features)

    fig, ax = plt.subplots(figsize=(7, 6))

    for lbl in unique_labels:
        mask = labels == lbl
        ax.scatter(
            tsne_results[mask, 0], tsne_results[mask, 1],
            c=[colors[lbl]], label=idx_to_name.get(lbl, str(lbl)),
            alpha=0.75, edgecolors='none', s=20,
        )

    ax.set_title(f"Przestrzeń reprezentacji ukrytych – Fold {fold_id}", fontsize=13)
    ax.set_xlabel("t-SNE Wymiar 1", fontsize=11)
    ax.set_ylabel("t-SNE Wymiar 2", fontsize=11)
    ax.grid(True, linestyle='--', alpha=0.3)
    ax.legend(title='Klasa', fontsize=10, title_fontsize=10,
              markerscale=1.5, framealpha=0.85)

    plt.tight_layout()
    plt.savefig(run_dir / f"fold_{fold_id}_latent_tsne.png", dpi=150)
    plt.close()
    print(f"  t-SNE saved → {run_dir / f'fold_{fold_id}_latent_tsne.png'}")


def plot_fold_summary(run_dir: Path, all_fold_metrics: list, metric_keys: list):
    """
    Bar chart of mean ± std across folds for every tracked metric.
    Epoch-level and subject-level metrics are shown side-by-side.
    """
    epoch_keys = [k for k in metric_keys if k.startswith('epoch_')]
    subj_keys  = [k for k in metric_keys if k.startswith('subj_')]

    def _bar_chart(keys, title, filename):
        means = [np.mean([m[k] for m in all_fold_metrics]) for k in keys]
        stds  = [np.std( [m[k] for m in all_fold_metrics]) for k in keys]
        labels = [k.split('_', 1)[1] for k in keys]   # strip 'epoch_' / 'subj_' prefix

        x   = np.arange(len(labels))
        fig, ax = plt.subplots(figsize=(max(8, len(labels) * 1.2), 5))
        bars = ax.bar(x, means, yerr=stds, capsize=4,
                      color='steelblue', alpha=0.8, error_kw={'linewidth': 1.5})
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha='right', fontsize=10)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel('Wynik', fontsize=11)
        ax.set_title(title, fontsize=13)
        ax.grid(axis='y', linestyle='--', alpha=0.4)
        for bar, mean, std in zip(bars, means, stds):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + std + 0.01,
                    f"{mean:.3f}", ha='center', va='bottom', fontsize=8)
        plt.tight_layout()
        plt.savefig(run_dir / filename, dpi=130)
        plt.close()

    _bar_chart(epoch_keys, "Metryki na poziomie epok (średnia ± odch.std. po foldach)",
               "summary_epoch_metrics.png")
    _bar_chart(subj_keys,  "Metryki na poziomie badanych (średnia ± odch.std. po foldach)",
               "summary_subject_metrics.png")


def save_run_metadata(run_dir: Path, args, augmentor, tta_augmentor, all_fold_metrics: list, idx_to_name: dict):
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

    augmentation     = describe_aug(augmentor)
    tta_augmentation = describe_aug(tta_augmentor) if not args.no_tta else None

    metadata = {
        "run_id":      args.run_id,
        "timestamp":   datetime.now().isoformat(timespec="seconds"),
        "groups":      args.groups,
        "label_map":   {str(k): v for k, v in idx_to_name.items()},
        "model_arch":  args.model_arch,
        "num_folds":   args.num_folds,
        "hyperparameters": {
            "epochs":          args.epochs,
            "batch_size":      128,
            "lr":              3e-4,
            "weight_decay":    1e-3,
            "label_smoothing": 0.05,
            "focal_gamma":     1.5,
            "class_weights":   False,
            "scheduler":       "warmup(5ep, start_factor=0.1) + CosineAnnealingLR(eta_min=1e-6) → SWALR",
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
        "augmentation":     augmentation,
        "tta_augmentation": tta_augmentation,
        "cv_results_per_fold": all_fold_metrics,
        "cv_summary": cv_summary,
    }

    out_path = run_dir / "metadata.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    print(f"Metadane zapisane → {out_path}")


class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=2.0, label_smoothing=1e-3):
        """
        Args:
            weight (Tensor, optional): Class weights to balance the dataset.
            gamma (float): Focusing parameter. Default is 2.0.
            label_smoothing (float): Smoothing factor. Default is 1e-3.
        """
        super().__init__()
        self.weight = weight
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits, targets):
        # 1. Compute standard Cross Entropy Loss, but don't average it yet (reduction='none')
        # This step handles both your class weights and label smoothing automatically.
        ce_loss = F.cross_entropy(
            logits, 
            targets, 
            weight=self.weight, 
            label_smoothing=self.label_smoothing, 
            reduction='none'
        )
        
        # 2. Get the model's predicted probability for the TRUE class (pt)
        probs = torch.softmax(logits, dim=1)
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        
        # 3. Apply the Focal Loss modulating factor: (1 - pt)^gamma
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        
        # 4. Return the mean loss across the batch
        return focal_loss.mean()

# ── Main ──────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    run_dir = PROJECT_ROOT / "results" / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    idx_to_char, idx_to_name = build_label_map(args.groups)

    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Augmentor treningowy: pełny, agresywny zestaw. Wyłączany flagą --no-aug
    # (czysty baseline do ablacji — sprawdza, czy augmentacja nie kasuje sygnału
    # różnicującego AD/FTD, który siedzi m.in. w fazie i dynamice czasowej).
    augmentor = None if args.no_aug else (
        EEGAugment()
        .with_ft_surrogate(p=0.55)
        .with_time_reverse(p=0.3)
        .with_time_shift(p=0.35, max_shift_pct=0.15)
        .with_channel_dropout(p=0.2, drop_prob=0.1)
        .with_gaussian_noise(p=0.25, std=0.02)
        .build()
    )

    # Augmentor TTA: WYŁĄCZNIE transformacje zachowujące etykietę (mały szum +
    # małe przesunięcie w czasie). Świadomie bez ft_surrogate i time_reverse —
    # one zmieniają semantykę okna, więc przy uśrednianiu softmaxu dokładałyby
    # szumu do predykcji zamiast go redukować (zwłaszcza na trudnych foldach).
    tta_augmentor = (
        EEGAugment()
        .with_gaussian_noise(p=0.5, std=0.02)
        .with_time_shift(p=0.5, max_shift_pct=0.1)
        .build()
    )
    use_tta = not args.no_tta

    print(f"Train augmentation: {'OFF' if augmentor is None else 'ON (full)'}"
          f"  |  TTA: {'ON (mild)' if use_tta else 'OFF'}")

    all_fold_metrics: list = []    # one dict per fold, merged epoch + subj metrics
    global_cm      = None
    global_subj_cm = None

    print(f"Label mapping: { {v: k for k, v in idx_to_name.items()} }")
    print(f"Starting {args.num_folds}-fold CV.  Results → {run_dir}\n")

    for fold in range(args.num_folds):
        print(f"==================== FOLD {fold} ====================")

        train_data, test_data, test_subjects = load_data(
            groups=args.groups, fold_id=fold, derived=args.derived
        )
        train_loader, test_loader = get_data_loaders(
            train_data, test_data, batch_size=128
        )

        model     = get_model(name=args.model_arch).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-3)

        # SWA: ostatnie ~25% epok uśredniamy wagi przy stałym LR. Daje płaskie
        # minimum → lepsza generalizacja cross-subject i mniejsza wariancja
        # między foldami. Kosinus dociska LR do startu SWA, potem SWALR.
        swa_start    = max(int(args.epochs * 0.75), 1)
        cosine_iters = max(swa_start - 5, 1)
        warmup       = LinearLR(optimizer, start_factor=0.1, total_iters=5)
        cosine       = CosineAnnealingLR(optimizer, T_max=cosine_iters, eta_min=1e-6)
        scheduler    = SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[5])

        swa_model     = AveragedModel(model)
        swa_scheduler = SWALR(optimizer, swa_lr=1e-4, anneal_epochs=5, anneal_strategy='cos')

        checkpoint_path = run_dir / f"best_model_fold_{fold}.pt"

        train_labels   = np.array([label for _, label in train_data])
        unique_classes = np.unique(train_labels)
        num_classes    = len(unique_classes)
        class_names    = [idx_to_name[i] for i in unique_classes]

        if global_cm is None:
            global_cm      = np.zeros((num_classes, num_classes), dtype=int)
            global_subj_cm = np.zeros((num_classes, num_classes), dtype=int)

        # Bez class_weights: niezbalansowanie jest łagodne (~1.3:1), a łączenie
        # wag klas z focal gamma rozhuśtywało próg decyzyjny między foldami.
        criterion = FocalLoss(label_smoothing=0.05, gamma=1.5)

        history = {
            'train_loss': [], 'train_acc': [],
        }

        # ── Training Loop ──────────────────────────────────────────────────
        for epoch in range(args.epochs):
            model.train()
            train_loss, train_correct, train_total = 0.0, 0, 0

            for x, y in train_loader:
                x, y = x.to(device), y.to(device)
                if augmentor is not None:
                    x = augmentor(x)

                optimizer.zero_grad()
                logits = model(x)
                loss   = criterion(logits, y)
                loss.backward()
                optimizer.step()

                train_loss    += loss.item() * x.size(0)
                preds          = logits.argmax(dim=1)
                train_correct += (preds == y).sum().item()
                train_total   += y.size(0)

            train_loss /= train_total
            train_acc   = train_correct / train_total

            if epoch >= swa_start:
                swa_model.update_parameters(model)
                swa_scheduler.step()
            else:
                scheduler.step()

            history['train_loss'].append(train_loss)
            history['train_acc'].append(train_acc)

            swa_tag = "  [SWA]" if epoch >= swa_start else ""
            print(
                f"  Epoch {epoch+1:02d}/{args.epochs} | "
                f"Train Loss: {train_loss:.4f}  Acc: {train_acc:.4f}{swa_tag}"
            )

        # ── Finalizacja SWA: przeliczenie statystyk BatchNorm na uśrednionych
        #    wagach (AveragedModel nie uśrednia buforów BN), potem przeniesienie
        #    uśrednionego modelu do `model` na potrzeby ewaluacji i zapisu.
        update_bn(train_loader, swa_model, device=device)
        model.load_state_dict(swa_model.module.state_dict())

        torch.save({'model_state_dict': model.state_dict()}, checkpoint_path)

        plot_and_save_metrics(run_dir, fold, history)

        # ── Load Best Checkpoint ────────────────────────────────────────────
        print(f"  Loading best checkpoint…")
        checkpoint = torch.load(checkpoint_path)
        model.load_state_dict(checkpoint['model_state_dict'])

        # ── Test Loop ──────────────────────────────────────────────────────
        model.eval()
        test_correct, test_total = 0, 0
        test_preds, test_targets, test_probs = [], [], []

        # Hook to capture latent embeddings for t-SNE.
        # Zbieramy latenty tylko z przebiegu czystego (nie z widoków TTA),
        # żeby liczba embeddingów zgadzała się z liczbą próbek testowych.
        captured_embeddings = []
        capture_embeddings_now = True

        def forward_hook_fn(module, input, output):
            if not capture_embeddings_now:
                return
            feat = input[0].detach().cpu()
            if feat.dim() > 2:
                feat = feat.view(feat.size(0), -1)
            captured_embeddings.append(feat.numpy())

        linear_layers = [m for m in model.modules() if isinstance(m, nn.Linear)]
        hook_handle   = linear_layers[-1].register_forward_hook(forward_hook_fn) if linear_layers else None
        if not hook_handle:
            print("  Warning: No nn.Linear found – embedding extraction skipped.")

        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)

                # Czysty przebieg zawsze liczony — i tylko z niego zbieramy latenty
                # do t-SNE (liczba embeddingów musi zgadzać się z liczbą próbek).
                capture_embeddings_now = True
                prob_sum = torch.softmax(model(x), dim=1)
                n_views  = 1

                # TTA: uśredniamy softmax z przebiegu czystego + łagodnych,
                # zachowujących etykietę widoków (mały szum + przesunięcie).
                if use_tta:
                    capture_embeddings_now = False
                    for _ in range(TTA_VIEWS):
                        prob_sum = prob_sum + torch.softmax(model(tta_augmentor(x)), dim=1)
                    n_views += TTA_VIEWS

                probs = prob_sum / n_views
                preds = probs.argmax(dim=1)

                test_correct += (preds == y).sum().item()
                test_total   += y.size(0)
                test_preds.extend(preds.cpu().numpy())
                test_targets.extend(y.cpu().numpy())
                test_probs.extend(probs.cpu().numpy())

        if hook_handle:
            hook_handle.remove()

        test_preds   = np.array(test_preds)
        test_targets = np.array(test_targets)
        test_probs   = np.array(test_probs)

        # ── Epoch-level Metrics ────────────────────────────────────────────
        epoch_metrics = compute_all_metrics(
            test_targets, test_preds, test_probs, unique_classes, level='epoch'
        )

        fold_cm    = confusion_matrix(test_targets, test_preds, labels=unique_classes)
        global_cm += fold_cm

        # ── Subject-level Metrics ──────────────────────────────────────────
        subj_true, subj_pred, subj_prob = subject_majority_vote(
            test_targets, test_preds, test_probs, test_subjects
        )
        subj_metrics = compute_all_metrics(
            subj_true, subj_pred, subj_prob, unique_classes, level='subj'
        )
        subj_cm         = confusion_matrix(subj_true, subj_pred, labels=unique_classes)
        global_subj_cm += subj_cm

        fold_all = {**epoch_metrics, **subj_metrics}
        all_fold_metrics.append(fold_all)

        print(f"\n  Fold {fold} Results:")
        print(f"    [Epoch]   Acc: {epoch_metrics['epoch_acc']:.4f}  "
              f"F1: {epoch_metrics['epoch_f1_macro']:.4f}  "
              f"κ: {epoch_metrics['epoch_kappa']:.4f}  "
              f"MCC: {epoch_metrics['epoch_mcc']:.4f}  "
              f"AUC: {epoch_metrics['epoch_auc']:.4f}  "
              f"BalAcc: {epoch_metrics['epoch_balanced_acc']:.4f}")
        print(f"    [Subject] Acc: {subj_metrics['subj_acc']:.4f}  "
              f"F1: {subj_metrics['subj_f1_macro']:.4f}  "
              f"κ: {subj_metrics['subj_kappa']:.4f}  "
              f"MCC: {subj_metrics['subj_mcc']:.4f}  "
              f"AUC: {subj_metrics['subj_auc']:.4f}  "
              f"BalAcc: {subj_metrics['subj_balanced_acc']:.4f}  "
              f"(N={len(subj_true)} subjects)")

        # Per-class classification report
        print("\n  [Epoch-level Classification Report]")
        print(classification_report(
            test_targets, test_preds,
            labels=unique_classes,
            target_names=class_names,
            zero_division=0,
        ))

        # Confusion matrices (with class names + normalisation)
        plot_confusion_matrix(
            run_dir, fold_cm,
            title=f"Macierz pomyłek (epoki) – Fold {fold}",
            filename=f"fold_{fold}_epoch_cm.png",
            class_names=class_names,
            normalize=True,
        )
        plot_confusion_matrix(
            run_dir, subj_cm,
            title=f"Macierz pomyłek (badani) – Fold {fold}",
            filename=f"fold_{fold}_subject_cm.png",
            class_names=class_names,
            normalize=True,
        )

        # t-SNE
        if captured_embeddings:
            all_features = np.concatenate(captured_embeddings, axis=0)
            plot_latent_tsne(run_dir, fold, all_features, test_targets, idx_to_name)

        print()

    # ── Cross-Validation Summary ───────────────────────────────────────────
    metric_keys = list(all_fold_metrics[0].keys())

    print("=" * 60)
    print("          FINAL CROSS-VALIDATION REPORT")
    print("=" * 60)

    results_lines = [
        f"Group: {args.groups}    Model: {args.model_arch}\n",
        f"Label mapping: { {idx_to_name[k]: k for k in idx_to_name} }\n\n",
    ]

    for level_prefix, level_label in [('epoch', 'Epoch-level'), ('subj', 'Subject-level')]:
        print(f"\n  [{level_label}]")
        results_lines.append(f"[{level_label}]\n")
        for key in [k for k in metric_keys if k.startswith(level_prefix + '_')]:
            values = [m[key] for m in all_fold_metrics]
            mean, std = np.mean(values), np.std(values)
            short = key.split('_', 1)[1]
            line  = f"  {short:<20s}  {mean:.4f} ± {std:.4f}"
            print(line)
            results_lines.append(line + '\n')
        results_lines.append('\n')

    print("=" * 60)

    # Aggregate confusion matrices
    plot_confusion_matrix(
        run_dir, global_cm,
        title="Macierz pomyłek dla epok (całość)",
        filename="global_epoch_cm.png",
        class_names=class_names,
        normalize=True,
    )
    plot_confusion_matrix(
        run_dir, global_subj_cm,
        title="Macierz pomyłek dla badanych (całość)",
        filename="global_subject_cm.png",
        class_names=class_names,
        normalize=True,
    )

    # Summary bar charts
    plot_fold_summary(run_dir, all_fold_metrics, metric_keys)

    # Save text summary
    with open(run_dir / "scientific_summary.txt", "w") as f:
        f.writelines(results_lines)

    save_run_metadata(run_dir, args, augmentor, tta_augmentor, all_fold_metrics, idx_to_name)

    print(f"\nWszystkie wyniki zapisane do: {run_dir}")


if __name__ == "__main__":
    main()