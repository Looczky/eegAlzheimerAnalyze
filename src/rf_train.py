"""
Probe separowalności klas (np. Alzheimer vs FTD) — NIE dotyka modelu OT.

Cel: odpowiedzieć na pytanie, czy sygnał w ogóle jest separowalny, niezależnie
od sieci. Trenuje Random Forest cross-subject na tych samych foldach co model
głęboki, w dwóch przestrzeniach cech:
  * raw      – spłaszczony surowy EEG (jak poprzednio),
  * spectral – moce pasmowe (delta/theta/alfa/beta, względne) + TAR per kanał.

Raportuje metryki ODPORNE na niezbalansowanie (balanced acc, macro-F1, AUC),
na poziomie epok i badanych, jako mean ± std po foldach, z baseline'em
większościowym do porównania.

Dane są przetwarzane w KAWAŁKACH (chunkach) prosto z memmapy — surowy EEG nigdy
nie jest ładowany do RAM w całości (inaczej OOM). Do pamięci trafiają tylko małe
wektory cech.

Użycie:
    python src/rf_train.py -g AF                  # oba zestawy cech, 5 foldów
    python src/rf_train.py -g AF --features spectral
"""

import argparse
import numpy as np

from pathlib import Path
from scipy.signal import welch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    balanced_accuracy_score, f1_score, roc_auc_score, classification_report
)

from models.base import EEGLazyDataset
from utils import unique_sorted_string

PROJECT_ROOT = Path(__file__).parent.parent
WINDOW_SEC = 10.0   # długość okna z preprocess (make_fixed_length_epochs duration=10.0)
CHUNK = 256         # ile epok na raz wczytujemy z memmapy

# Pasma EEG (Hz). Dolna granica 1 Hz wynika z filtra 1–40 Hz w preprocess.
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30)}

# NumPy 2.x: np.trapz → np.trapezoid
_trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))


def parse_args():
    parser = argparse.ArgumentParser(description="Separability probe (Random Forest) on EEG")
    parser.add_argument('-g', '--groups', type=unique_sorted_string, required=True)
    parser.add_argument('--num-folds', type=int, default=5)
    parser.add_argument('--features', choices=['raw', 'spectral', 'both'], default='both')
    return parser.parse_args()


# ── Ekstrakcja cech (chunkowana, prosto z memmapy) ──────────────────────────

def spectral_chunk(xb, fs):
    """Względne moce pasmowe + TAR per kanał dla kawałka (n, czas, kanały) → (n, 5*kanały)."""
    nperseg = min(256, xb.shape[1])
    f, Pxx = welch(xb, fs=fs, axis=1, nperseg=nperseg)   # (n, F, C)

    powers = {}
    for name, (lo, hi) in BANDS.items():
        mask = (f >= lo) & (f < hi)
        powers[name] = _trapz(Pxx[:, mask, :], f[mask], axis=1)  # (n, C)

    total = sum(powers.values()) + 1e-12
    rel = {k: v / total for k, v in powers.items()}
    tar = powers["theta"] / (powers["alpha"] + 1e-12)

    return np.concatenate(
        [rel["delta"], rel["theta"], rel["alpha"], rel["beta"], tar], axis=1
    ).astype(np.float32)


def extract_features(x_path, y_path, kind):
    """Czyta X jako memmapę i liczy cechy w kawałkach. Zwraca (features, y, fs)."""
    X = np.load(x_path, mmap_mode='r')          # (N, czas, kanały) — nie ładuje do RAM
    y = np.load(y_path)
    fs = X.shape[1] / WINDOW_SEC

    feats = []
    for i in range(0, X.shape[0], CHUNK):
        xb = np.asarray(X[i:i + CHUNK], dtype=np.float32)   # tylko jeden kawałek w RAM
        if kind == "raw":
            feats.append(xb.reshape(xb.shape[0], -1).copy())
        else:
            feats.append(spectral_chunk(xb, fs))
        del xb

    return np.concatenate(feats, axis=0), y, fs


def load_fold_features(groups, fold_id, kind):
    """Cechy treningowe (train+val połączone) i testowe + etykiety i badani z testu."""
    fold_dir = PROJECT_ROOT / f'preprocessed_data_derived_{groups}' / f"fold_{fold_id}"

    Ftr, ytr, _ = extract_features(fold_dir / "train_X.npy", fold_dir / "train_y.npy", kind)
    val_x = fold_dir / "val_X.npy"
    if val_x.exists():
        Fv, yv, _ = extract_features(val_x, fold_dir / "val_y.npy", kind)
        Ftr, ytr = np.concatenate([Ftr, Fv]), np.concatenate([ytr, yv])

    Fte, yte, _ = extract_features(fold_dir / "test_X.npy", fold_dir / "test_y.npy", kind)
    subs = np.load(fold_dir / "test_subjects.npy", allow_pickle=True)
    return Ftr, ytr, Fte, yte, subs


# ── Agregacja i metryki ─────────────────────────────────────────────────────

def aggregate_subjects(y_true, y_pred, y_prob, subjects):
    """Epoki → badani: większościowy głos na etykietę, średnia proba na AUC."""
    s_true, s_pred, s_prob = [], [], []
    for s in np.unique(subjects):
        m = subjects == s
        s_true.append(y_true[m][0])
        s_pred.append(np.bincount(y_pred[m]).argmax())
        s_prob.append(y_prob[m].mean(axis=0))
    return np.array(s_true), np.array(s_pred), np.vstack(s_prob)


def auc_score(y_true, y_prob):
    if len(np.unique(y_true)) < 2:
        return np.nan
    if y_prob.shape[1] == 2:
        return roc_auc_score(y_true, y_prob[:, 1])
    return roc_auc_score(y_true, y_prob, multi_class='ovr', average='macro')


def metrics(y_true, y_pred, y_prob):
    return {
        "bal_acc":  balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average='macro'),
        "auc":      auc_score(y_true, y_prob),
    }


def majority_baseline(y):
    return np.bincount(y).max() / len(y)


# ── Probe ─────────────────────────────────────────────────────────────────

def run_probe(args, feature_name):
    print(f"\n{'='*60}\n  PROBE: cechy = {feature_name}\n{'='*60}")
    # raw ma dziesiątki tysięcy cech → ograniczamy równoległość, żeby nie zjeść RAM
    n_jobs = 2 if feature_name == "raw" else -1
    epoch_m, subj_m, baselines = [], [], []
    last_report = None

    for fold in range(args.num_folds):
        Ftr, ytr, Fte, yte, subs = load_fold_features(args.groups, fold, feature_name)

        clf = RandomForestClassifier(
            n_estimators=300, max_depth=None, random_state=42,
            n_jobs=n_jobs, class_weight='balanced',
        )
        clf.fit(Ftr, ytr)
        del Ftr

        prob = clf.predict_proba(Fte)
        pred = clf.classes_[prob.argmax(axis=1)]

        em = metrics(yte, pred, prob)
        st, sp, spb = aggregate_subjects(yte, pred, prob, subs)
        sm = metrics(st, sp, spb)
        epoch_m.append(em); subj_m.append(sm)
        baselines.append(majority_baseline(yte))
        last_report = classification_report(yte, pred, zero_division=0)

        print(f"  Fold {fold}: [epoch] balAcc={em['bal_acc']:.3f} f1={em['macro_f1']:.3f} "
              f"auc={em['auc']:.3f} | [subj] balAcc={sm['bal_acc']:.3f} auc={sm['auc']:.3f} "
              f"(N={len(st)})")

    def summarize(rows, level):
        print(f"\n  [{level}]  (mean ± std po {args.num_folds} foldach)")
        for key in ("bal_acc", "macro_f1", "auc"):
            vals = np.array([r[key] for r in rows], dtype=float)
            print(f"    {key:10s} {np.nanmean(vals):.4f} ± {np.nanstd(vals):.4f}")

    summarize(epoch_m, "Epoch-level")
    summarize(subj_m, "Subject-level")
    print(f"\n  Baseline większościowy (accuracy): {np.mean(baselines):.4f}  "
          f"(balanced acc baseline'u = 0.5)")
    print(f"\n  Raport per-klasa (ostatni fold):\n{last_report}")
    return {"epoch": epoch_m, "subject": subj_m}


def main():
    args = parse_args()
    feature_sets = ["raw", "spectral"] if args.features == "both" else [args.features]

    results = {fn: run_probe(args, fn) for fn in feature_sets}

    if len(feature_sets) > 1:
        print(f"\n{'='*60}\n  PODSUMOWANIE: AUC subject-level (mean ± std)\n{'='*60}")
        for fn in feature_sets:
            vals = np.array([r["auc"] for r in results[fn]["subject"]], dtype=float)
            print(f"  {fn:10s} {np.nanmean(vals):.4f} ± {np.nanstd(vals):.4f}")
        print("\n  Jeśli 'spectral' wyraźnie > 'raw' i > 0.5 → sygnał istnieje,")
        print("  a model OT go nie łapie. Jeśli oba ≈ 0.5 → klasy nieseparowalne.")


if __name__ == "__main__":
    main()
