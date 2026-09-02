"""
Trener dla zbioru study/ (data/study/) — klasyfikacja 5 zadań mentalnych
(music / math / rest / fluency / imagery), Emotiv EPOC, 14 kanałów @128 Hz.

Schemat walidacji: PER-SUBJECT Leave-One-Session-Out.
Dla każdej osoby trenujemy osobny model; w każdym foldzie odkładamy jedną jej
sesję jako zbiór testowy (5 bloków, po jednym na klasę), pozostałe sesje = trening.
Liczba foldów osoby = liczba jej sesji.

Dane wejściowe (data/study/subjNN.npz): ciągłe bloki `b{i}` (14, T) w woltach +
maski `m{i}` (T,) ważnych próbek. Okienkujemy je w locie (10 s / overlap 5 s),
z-score per-kanał po osi czasu (jak preprocess.py), pomijając okna z artefaktami.

Maszyneria treningowa odwzorowuje train.py (FocalLoss + wagi klas, warmup→cosine
→SWA, opcjonalne TTA, t-SNE, komplet wykresów). Augmentacja i TTA są domyślnie
wyłączone (flagi --aug / --tta).

Reużywa funkcji z train.py i utils.py (bez modyfikacji pipeline'ów dla starych zbiorów).

Przykłady:
    cd src
    python train_study.py --model-arch enhanced
    python train_study.py --model-arch aft --epochs 60 --aug --tta
    python train_study.py --model-arch enhanced --subjects subj01 --epochs 2   # smoke test
"""

import argparse
import glob
import json
import os
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.optim.swa_utils import AveragedModel, SWALR, update_bn
from torch.utils.data import DataLoader, TensorDataset

from models import get_model, list_models
from utils import EEGAugment, create_run_dir
# Reużycie sprawdzonych helperów z train.py (import wykonuje tylko definicje;
# main() jest pod if __name__ == "__main__").
from train import (
    FocalLoss,
    subject_majority_vote,
    compute_all_metrics,
    plot_training_curves,
    plot_confusion_matrix,
    plot_latent_tsne,
    save_classification_report,
)

PROJECT_ROOT = Path(__file__).parent.parent

# Liczba augmentowanych widoków w TTA (uśrednianie softmax: czysty + TTA_VIEWS).
TTA_VIEWS = 4


# ── Wczytywanie + okienkowanie w locie ─────────────────────────────────────

def load_subject_windows(npz_path, win_sec, hop_sec, min_valid_frac, normalize="zscore"):
    """Buduje okna z ciągłych bloków jednej osoby.

    normalize:
        "zscore" — centrowanie + skala do jednostkowej wariancji per-kanał (dla sieci/band-power),
        "center" — tylko odjęcie średniej per-kanał (zachowuje amplitudę → dla kowariancji/Riemann).

    Zwraca:
        X            (n, seq_len, n_channels) float32  — znormalizowane wg `normalize`
        y            (n,)  int64                        — etykieta klasy okna
        sessions     (n,)  str                          — id sesji okna
        block_ids    (n,)  int64                        — globalny indeks bloku okna
        class_names  list[str]
        subj_id      str
        sfreq        float
    """
    d = np.load(npz_path, allow_pickle=True)
    sfreq = float(d["sfreq"])
    win = int(round(win_sec * sfreq))
    hop = max(1, int(round(hop_sec * sfreq)))

    labels = d["labels"]
    sessions_meta = [str(s) for s in d["sessions"]]
    class_names = [str(c) for c in d["classes"]]
    subj_id = str(d["subj"])

    X, y, sess, block_ids = [], [], [], []
    for i in range(len(labels)):
        b = d[f"b{i}"]          # (C, T) w woltach
        m = d[f"m{i}"]          # (T,)  maska ważnych próbek
        T = b.shape[1]
        for s in range(0, T - win + 1, hop):
            if m[s:s + win].mean() < min_valid_frac:
                continue                          # pomiń okna z artefaktami
            seg = b[:, s:s + win].T.astype(np.float32)   # (win, C)
            seg = seg - seg.mean(axis=0, keepdims=True)   # centrowanie per-kanał po czasie
            if normalize == "zscore":
                seg = seg / (seg.std(axis=0, keepdims=True) + 1e-8)
            X.append(seg)
            y.append(int(labels[i]))
            sess.append(sessions_meta[i])
            block_ids.append(i)

    if not X:
        raise RuntimeError(
            f"Brak poprawnych okien dla {npz_path} (win={win_sec}s, "
            f"min_valid_frac={min_valid_frac}). Zmniejsz --min-valid-frac lub --win-sec."
        )

    return (
        np.stack(X).astype(np.float32),
        np.asarray(y, dtype=np.int64),
        np.asarray(sess),
        np.asarray(block_ids, dtype=np.int64),
        class_names,
        subj_id,
        sfreq,
    )


# ── Augmentory ─────────────────────────────────────────────────────────────

def build_augmentors(use_aug, use_tta):
    """Augmentor treningowy (pełny) i TTA (łagodny, zachowujący etykietę)."""
    augmentor = None
    if use_aug:
        augmentor = (
            EEGAugment()
            .with_ft_surrogate(p=0.2)
            .with_time_reverse(p=0.3)
            .with_time_shift(p=0.35, max_shift_pct=0.15)
            .with_channel_dropout(p=0.2, drop_prob=0.1)
            .with_gaussian_noise(p=0.25, std=0.02)
            .build()
        )
    tta_augmentor = None
    if use_tta:
        tta_augmentor = (
            EEGAugment()
            .with_gaussian_noise(p=0.5, std=0.02)
            .with_time_shift(p=0.5, max_shift_pct=0.1)
            .build()
        )
    return augmentor, tta_augmentor


# ── Lokalny bar-chart podsumowania (prefiks epoch_/block_) ─────────────────

def plot_level_summary(out_dir, fold_metrics, prefix, title, filename):
    """Średnia ± odch.std. po foldach dla metryk o danym prefiksie."""
    keys = [k for k in fold_metrics[0] if k.startswith(prefix + "_")]
    if not keys:
        return
    means = [np.mean([m[k] for m in fold_metrics]) for k in keys]
    stds = [np.std([m[k] for m in fold_metrics]) for k in keys]
    labels = [k.split("_", 1)[1] for k in keys]

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 1.2), 5))
    bars = ax.bar(x, means, yerr=stds, capsize=4, color="steelblue", alpha=0.8,
                  error_kw={"linewidth": 1.5})
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Wynik", fontsize=11)
    ax.set_title(title, fontsize=13)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, mean, std in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + std + 0.01,
                f"{mean:.3f}", ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, filename), dpi=130)
    plt.close()


# ── Trening jednego foldu (SWA) ─────────────────────────────────────────────

def train_one_fold(args, model, train_loader, criterion, optimizer, scheduler,
                   swa_model, swa_scheduler, swa_start, augmentor, device,
                   plots_dir, fold_dir):
    history = {"epochs": [], "train_losses": [], "train_accs": []}

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss, correct, total = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            if augmentor is not None:
                x = augmentor(x)

            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * x.size(0)
            correct += (logits.argmax(dim=1) == y).sum().item()
            total += y.size(0)

        train_loss /= total
        train_acc = correct / total

        # SWA na ostatnich ~25% epok przy stałym LR (SWALR), wcześniej warmup→cosine.
        if epoch - 1 >= swa_start:
            swa_model.update_parameters(model)
            swa_scheduler.step()
        else:
            scheduler.step()

        history["epochs"].append(epoch)
        history["train_losses"].append(train_loss)
        history["train_accs"].append(train_acc)

        swa_tag = "  [SWA]" if epoch - 1 >= swa_start else ""
        print(f"    Epoch {epoch:02d}/{args.epochs} | "
              f"Loss {train_loss:.4f}  Acc {train_acc:.4f}{swa_tag}")

    # Finalizacja SWA: przelicz statystyki BatchNorm na uśrednionych wagach i
    # przenieś uśredniony model do `model`. Gdy SWA nie zdążyło się uruchomić
    # (za mało epok), zostaje wytrenowany model.
    if int(swa_model.n_averaged) > 0:
        update_bn(train_loader, swa_model, device=device)
        model.load_state_dict(swa_model.module.state_dict())

    plot_training_curves(plots_dir, history)
    pd.DataFrame({
        "Epoch": history["epochs"],
        "Train_Loss": history["train_losses"],
        "Train_Acc": [a * 100 for a in history["train_accs"]],
    }).to_csv(os.path.join(fold_dir, "metrics.csv"), index=False)

    return model


# ── Ewaluacja jednego foldu ─────────────────────────────────────────────────

def evaluate_fold(args, model, test_loader, device, tta_augmentor,
                  unique_classes, class_names, idx_to_name, test_block_ids,
                  fold, fold_dir, plots_dir):
    model.eval()

    # Hook na ostatniej nn.Linear → embeddingi do t-SNE (tylko czysty przebieg).
    captured = []
    capture_now = True

    def hook(module, inp, output):
        if not capture_now:
            return
        feat = inp[0].detach().cpu()
        if feat.dim() > 2:
            feat = feat.view(feat.size(0), -1)
        captured.append(feat.numpy())

    linears = [m for m in model.modules() if isinstance(m, nn.Linear)]
    handle = linears[-1].register_forward_hook(hook) if linears else None

    use_tta = tta_augmentor is not None
    preds, targets, probs = [], [], []
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)

            capture_now = True
            prob_sum = torch.softmax(model(x), dim=1)
            n_views = 1
            if use_tta:
                capture_now = False
                for _ in range(TTA_VIEWS):
                    prob_sum = prob_sum + torch.softmax(model(tta_augmentor(x)), dim=1)
                n_views += TTA_VIEWS

            p = prob_sum / n_views
            preds.extend(p.argmax(dim=1).cpu().numpy())
            targets.extend(y.cpu().numpy())
            probs.extend(p.cpu().numpy())

    if handle:
        handle.remove()

    preds = np.array(preds)
    targets = np.array(targets)
    probs = np.array(probs)

    # Poziom okien (epoch-level)
    epoch_metrics = compute_all_metrics(targets, preds, probs, unique_classes, level="epoch")
    epoch_cm = confusion_matrix(targets, preds, labels=unique_classes)

    # Poziom bloków (trial-level): agregacja okien w obrębie bloku (majority vote
    # + uśrednienie prawdopodobieństw). Reużywamy subject_majority_vote z block_ids.
    blk_true, blk_pred, blk_prob = subject_majority_vote(targets, preds, probs, test_block_ids)
    block_metrics = compute_all_metrics(blk_true, blk_pred, blk_prob, unique_classes, level="block")
    block_cm = confusion_matrix(blk_true, blk_pred, labels=unique_classes)

    print(f"    [Okna]  Acc {epoch_metrics['epoch_acc']:.4f}  "
          f"F1 {epoch_metrics['epoch_f1_macro']:.4f}  "
          f"κ {epoch_metrics['epoch_kappa']:.4f}  "
          f"BalAcc {epoch_metrics['epoch_balanced_acc']:.4f}")
    print(f"    [Bloki] Acc {block_metrics['block_acc']:.4f}  "
          f"F1 {block_metrics['block_f1_macro']:.4f}  (N={len(blk_true)} bloków)")

    plot_confusion_matrix(os.path.join(plots_dir, "confusion_matrix_epoch.png"), epoch_cm,
                          title=f"Macierz pomyłek (okna) – Fold {fold}",
                          class_names=class_names, normalize=True)
    plot_confusion_matrix(os.path.join(plots_dir, "confusion_matrix_block.png"), block_cm,
                          title=f"Macierz pomyłek (bloki) – Fold {fold}",
                          class_names=class_names, normalize=True)
    save_classification_report(targets, preds,
                               os.path.join(fold_dir, "classification_report_epoch.txt"),
                               class_names, unique_classes)
    save_classification_report(blk_true, blk_pred,
                               os.path.join(fold_dir, "classification_report_block.txt"),
                               class_names, unique_classes)

    if captured:
        feats = np.concatenate(captured, axis=0)
        try:
            plot_latent_tsne(plots_dir, fold, feats, targets, idx_to_name)
        except Exception as e:
            print(f"    (t-SNE pominięte: {e})")

    fold_all = {**epoch_metrics, **block_metrics}
    return fold_all, epoch_cm, block_cm


# ── Definicja foldów (LOSO po sesjach lub sanity check within-session) ─────

def make_splits(args, sessions, y):
    """Zwraca listę (fold_id, tag, train_idx, test_idx).

    - loso-session: jeden fold na sesję (test = ta sesja, train = pozostałe).
      Walidacja docelowa — brak wycieku między sesjami.
    - within-session: losowy podział stratyfikowany wszystkich okien (StratifiedKFold).
      Sanity check / sufit: okna z tej samej sesji mogą trafić do train i test, więc
      wynik jest OPTYMISTYCZNY. Mówi, czy zadanie jest w ogóle separowalne z tych cech.
    """
    idx = np.arange(len(y))
    if args.cv == "within-session":
        skf = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=42)
        return [(i, f"fold{i}", tr, te)
                for i, (tr, te) in enumerate(skf.split(np.zeros(len(y)), y))]
    # loso-session (domyślne)
    splits = []
    for i, held in enumerate(sorted(np.unique(sessions).tolist())):
        splits.append((i, held, idx[sessions != held], idx[sessions == held]))
    return splits


# ── Pełny przebieg dla jednej osoby (LOSO po sesjach) ──────────────────────

def run_subject(args, npz_path, device, augmentor, tta_augmentor, run_dir):
    X, y, sessions, block_ids, class_names, subj_id, sfreq = load_subject_windows(
        npz_path, args.win_sec, args.hop_sec, args.min_valid_frac
    )
    n_classes = len(class_names)
    unique_classes = np.arange(n_classes)
    idx_to_name = {i: class_names[i] for i in range(n_classes)}
    n_channels = X.shape[2]
    seq_len = X.shape[1]

    subj_dir = os.path.join(run_dir, subj_id)
    os.makedirs(subj_dir, exist_ok=True)

    unique_sessions = sorted(np.unique(sessions).tolist())
    splits = make_splits(args, sessions, y)
    dist = {idx_to_name[u]: int(c) for u, c in zip(*np.unique(y, return_counts=True))}
    print("\n" + "#" * 80)
    print(f"# {subj_id}: {len(X)} okien | {len(unique_sessions)} sesji | "
          f"{n_channels} kan. | seq_len={seq_len} | sfreq={sfreq:g} | "
          f"CV={args.cv} ({len(splits)} foldów)")
    print(f"# Rozkład klas (okna): {dist}")
    print("#" * 80)

    all_fold_metrics = []
    global_cm = np.zeros((n_classes, n_classes), dtype=int)
    global_block_cm = np.zeros((n_classes, n_classes), dtype=int)

    for fold, tag, train_idx, test_idx in splits:
        n_test_blocks = len(np.unique(block_ids[test_idx]))
        print(f"\n  === {subj_id} | Fold {fold}/{len(splits) - 1}  "
              f"(test = {tag}: {len(test_idx)} okien / {n_test_blocks} bloków, "
              f"train: {len(train_idx)} okien) ===")

        Xtr = torch.from_numpy(X[train_idx])
        ytr = torch.from_numpy(y[train_idx])
        Xte = torch.from_numpy(X[test_idx])
        yte = torch.from_numpy(y[test_idx])

        # drop_last chroni BatchNorm/update_bn przed batchem rozmiaru 1.
        train_loader = DataLoader(
            TensorDataset(Xtr, ytr), batch_size=args.batch_size,
            shuffle=True, drop_last=len(Xtr) > args.batch_size,
        )
        test_loader = DataLoader(TensorDataset(Xte, yte), batch_size=args.batch_size, shuffle=False)

        extra = {"input_pool_k": args.input_pool} if args.model_arch in ("enhanced", "aft") else {}
        model = get_model(args.model_arch, n_channels=n_channels, d_model=args.d_model,
                          n_heads=args.n_heads, n_classes=n_classes, **extra).to(device)
        if fold == 0:
            print(f"  Model: {args.model_arch} "
                  f"({sum(p.numel() for p in model.parameters()):,} params)")

        # Wagi klas: inverse-frequency (klasy ~zbalansowane → ~jednostajne).
        counts = np.bincount(y[train_idx], minlength=n_classes)
        cw = len(train_idx) / (n_classes * np.clip(counts, 1, None))
        alpha = None if args.no_class_weights else torch.tensor(cw, dtype=torch.float32, device=device)
        criterion = FocalLoss(alpha=alpha, gamma=1.5, label_smoothing=args.label_smoothing).to(device)

        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        swa_start = max(int(args.epochs * 0.75), 1)
        warmup_iters = min(args.warmup_epochs, max(args.epochs - 1, 1))
        cosine_iters = max(swa_start - warmup_iters, 1)
        warmup = LinearLR(optimizer, start_factor=0.1, total_iters=warmup_iters)
        cosine = CosineAnnealingLR(optimizer, T_max=cosine_iters, eta_min=1e-6)
        scheduler = SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_iters])
        swa_model = AveragedModel(model)
        swa_scheduler = SWALR(optimizer, swa_lr=1e-4, anneal_epochs=5, anneal_strategy="cos")

        fold_dir = os.path.join(subj_dir, f"fold_{fold}")
        plots_dir = os.path.join(fold_dir, "plots")
        ckpt_dir = os.path.join(fold_dir, "checkpoints")
        os.makedirs(plots_dir, exist_ok=True)
        os.makedirs(ckpt_dir, exist_ok=True)

        model = train_one_fold(args, model, train_loader, criterion, optimizer, scheduler,
                               swa_model, swa_scheduler, swa_start, augmentor, device,
                               plots_dir, fold_dir)
        torch.save({"model_state_dict": model.state_dict()},
                   os.path.join(ckpt_dir, "swa_model.pt"))

        fold_metrics, epoch_cm, block_cm = evaluate_fold(
            args, model, test_loader, device, tta_augmentor,
            unique_classes, class_names, idx_to_name, block_ids[test_idx],
            fold, fold_dir, plots_dir,
        )
        fold_metrics["fold"] = fold
        fold_metrics["split_tag"] = tag
        all_fold_metrics.append(fold_metrics)
        global_cm += epoch_cm
        global_block_cm += block_cm

    # ── Podsumowanie osoby ──────────────────────────────────────────────────
    metric_dicts = [{k: v for k, v in m.items() if k not in ("fold", "split_tag")}
                    for m in all_fold_metrics]

    plot_confusion_matrix(os.path.join(subj_dir, "global_epoch_cm.png"), global_cm,
                          title=f"{subj_id} – macierz pomyłek (okna, całość)",
                          class_names=class_names, normalize=True)
    plot_confusion_matrix(os.path.join(subj_dir, "global_block_cm.png"), global_block_cm,
                          title=f"{subj_id} – macierz pomyłek (bloki, całość)",
                          class_names=class_names, normalize=True)
    plot_level_summary(subj_dir, metric_dicts, "epoch",
                       f"{subj_id} – metryki okien (średnia ± std po foldach)",
                       "summary_epoch_metrics.png")
    plot_level_summary(subj_dir, metric_dicts, "block",
                       f"{subj_id} – metryki bloków (średnia ± std po foldach)",
                       "summary_block_metrics.png")
    pd.DataFrame(all_fold_metrics).to_csv(os.path.join(subj_dir, "cv_summary.csv"), index=False)

    summary = {}
    for key in metric_dicts[0]:
        vals = [m[key] for m in metric_dicts]
        summary[key] = (float(np.mean(vals)), float(np.std(vals)))

    print(f"\n  --- {subj_id}: podsumowanie ({len(all_fold_metrics)} foldów) ---")
    for key in ("epoch_acc", "epoch_f1_macro", "epoch_balanced_acc", "block_acc", "block_f1_macro"):
        if key in summary:
            print(f"    {key:<22s} {summary[key][0]:.4f} ± {summary[key][1]:.4f}")

    return {
        "subj_id": subj_id,
        "n_sessions": len(unique_sessions),
        "n_windows": int(len(X)),
        "fold_metrics": metric_dicts,
        "summary": summary,
        "global_cm": global_cm,
        "global_block_cm": global_block_cm,
        "class_names": class_names,
    }


# ── Argumenty ────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Trening study/ (5 zadań mentalnych) — per-subject LOSO po sesjach")
    p.add_argument("--model-arch", type=str, default="enhanced", choices=list_models(),
                   help="Architektura (enhanced lub aft)")
    p.add_argument("--data-dir", type=str, default="data/study",
                   help="Katalog z plikami subj*.npz (względem korzenia repo lub absolutny)")
    p.add_argument("--subjects", type=str, nargs="*", default=None,
                   help="Filtr osób, np. subj00 subj01 (domyślnie wszystkie)")
    p.add_argument("--cv", type=str, default="loso-session",
                   choices=["loso-session", "within-session"],
                   help="loso-session: leave-one-session-out (docelowe). "
                        "within-session: losowy podział stratyfikowany okien (sanity check / sufit)")
    p.add_argument("--n-folds", type=int, default=5,
                   help="Liczba foldów dla --cv within-session (ignorowane przy loso-session)")
    p.add_argument("--win-sec", type=float, default=10.0, help="Długość okna [s]")
    p.add_argument("--hop-sec", type=float, default=5.0, help="Krok okna [s] (overlap = win - hop)")
    p.add_argument("--min-valid-frac", type=float, default=1.0,
                   help="Min. frakcja ważnych próbek w oknie (1.0 = okno w pełni czyste)")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--n-heads", type=int, default=2)
    p.add_argument("--input-pool", type=int, default=1,
                   help="Decymacja surowego sygnału przed konwolucją (enhanced/aft). "
                        "Dane study to 128 Hz → 1 (bez decymacji); 4 było dla 500 Hz i wycinało beta/gamma")
    p.add_argument("--label-smoothing", type=float, default=0.05)
    p.add_argument("--warmup-epochs", type=int, default=10)
    p.add_argument("--aug", action="store_true", help="Włącz augmentację treningową")
    p.add_argument("--tta", action="store_true", help="Włącz Test-Time Augmentation")
    p.add_argument("--no-class-weights", action="store_true",
                   help="Wyłącz wagi klas (inverse-frequency) w FocalLoss")
    p.add_argument("--run-name", type=str, default=None, help="Nazwa katalogu wyników (auto jeśli brak)")
    return p.parse_args()


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Urządzenie: {device}")

    augmentor, tta_augmentor = build_augmentors(args.aug, args.tta)
    print(f"Augmentacja treningowa: {'ON' if augmentor else 'OFF'}  |  "
          f"TTA: {'ON' if tta_augmentor else 'OFF'}  |  "
          f"Wagi klas: {'OFF' if args.no_class_weights else 'ON'}")

    data_dir = Path(args.data_dir) if os.path.isabs(args.data_dir) else (PROJECT_ROOT / args.data_dir)
    npz_files = sorted(glob.glob(str(data_dir / "subj*.npz")))
    if args.subjects:
        wanted = set(args.subjects)
        npz_files = [f for f in npz_files if Path(f).stem in wanted]
    if not npz_files:
        raise SystemExit(f"Brak plików subj*.npz w {data_dir} (filtr={args.subjects}).")

    run_dir = create_run_dir(str(PROJECT_ROOT / "results"), f"study_{args.model_arch}", args.run_name)
    print(f"Katalog wyników: {run_dir}")
    print(f"Okno: {args.win_sec}s / krok {args.hop_sec}s | min_valid_frac={args.min_valid_frac}")
    print(f"Osoby: {[Path(f).stem for f in npz_files]}")

    all_subjects = [
        run_subject(args, npz_path, device, augmentor, tta_augmentor, run_dir)
        for npz_path in npz_files
    ]

    # ── Zbiorcze podsumowanie po osobach ───────────────────────────────────
    metric_keys = list(all_subjects[0]["summary"].keys())
    rows = []
    for s in all_subjects:
        row = {"subj_id": s["subj_id"], "n_sessions": s["n_sessions"], "n_windows": s["n_windows"]}
        row.update({k: s["summary"][k][0] for k in metric_keys})
        rows.append(row)
    mean_row = {"subj_id": "MEAN", "n_sessions": "", "n_windows": ""}
    mean_row.update({k: float(np.mean([s["summary"][k][0] for s in all_subjects])) for k in metric_keys})
    rows.append(mean_row)
    overall_df = pd.DataFrame(rows)
    overall_df.to_csv(os.path.join(run_dir, "overall_summary.csv"), index=False)

    class_names = all_subjects[0]["class_names"]
    pooled_cm = sum(s["global_cm"] for s in all_subjects)
    pooled_block_cm = sum(s["global_block_cm"] for s in all_subjects)
    plot_confusion_matrix(os.path.join(run_dir, "overall_epoch_cm.png"), pooled_cm,
                          title="Wszystkie osoby – macierz pomyłek (okna)",
                          class_names=class_names, normalize=True)
    plot_confusion_matrix(os.path.join(run_dir, "overall_block_cm.png"), pooled_block_cm,
                          title="Wszystkie osoby – macierz pomyłek (bloki)",
                          class_names=class_names, normalize=True)

    metadata = {
        "run_id": os.path.basename(run_dir),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "task": "study mental-task 5-class — per-subject",
        "cv": args.cv,
        "model_arch": args.model_arch,
        "classes": class_names,
        "window": {"win_sec": args.win_sec, "hop_sec": args.hop_sec,
                   "min_valid_frac": args.min_valid_frac},
        "augmentation": bool(args.aug),
        "tta": bool(args.tta),
        "hyperparameters": {
            "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
            "weight_decay": args.weight_decay, "d_model": args.d_model, "n_heads": args.n_heads,
            "input_pool_k": args.input_pool,
            "label_smoothing": args.label_smoothing, "focal_gamma": 1.5,
            "class_weights": not args.no_class_weights, "warmup_epochs": args.warmup_epochs,
            "swa": {"enabled": True, "swa_start_frac": 0.75, "swa_lr": 1e-4},
            "tta_views": TTA_VIEWS,
        },
        "subjects": [
            {
                "subj_id": s["subj_id"], "n_sessions": s["n_sessions"], "n_windows": s["n_windows"],
                "summary": {k: {"mean": v[0], "std": v[1]} for k, v in s["summary"].items()},
                "fold_metrics": s["fold_metrics"],
            }
            for s in all_subjects
        ],
        "overall_mean": {k: mean_row[k] for k in metric_keys},
    }
    with open(os.path.join(run_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False,
                  default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))

    print("\n" + "=" * 80)
    print("  PODSUMOWANIE ZBIORCZE (po osobach)")
    print("=" * 80)
    print(overall_df.to_string(index=False))
    print(f"\nGotowe. Wszystkie wyniki zapisane do: {run_dir}")


if __name__ == "__main__":
    main()
