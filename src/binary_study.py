"""
Sweep binarny dla data/study/ na najlepszej metodzie cross-session
(tangent space + Euclidean Alignment, LDA, per-subject Leave-One-Session-Out).

Motywacja: 5-klasowo LOSO daje block AUC ~0.70 (sygnał jest), ale acc ~0.29.
Binarna (losowo 50%) zamienia ten AUC na użyteczną dokładność i pokazuje, KTÓRE
zadania są rozróżnialne między sesjami.

Zadania binarne:
  * wszystkie 10 par jeden-na-jeden (music/math/rest/fluency/imagery),
  * "rest vs aktywne" (rest kontra 4 pozostałe zadania razem).

Cechy tangent+EA są niezależne od podziału train/test (EA wybiela każdą sesję jej
własną średnią kowariancją — unsupervised), więc liczymy je RAZ na osobę, a każde
zadanie binarne to tylko wybór wierszy + LOSO + LDA.

Użycie:
    cd src
    python binary_study.py
    python binary_study.py --win-sec 4 --hop-sec 2 --min-valid-frac 0.9
"""

import argparse
import glob
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

from train_study import load_subject_windows
from train import subject_majority_vote
from align_study import bandpass, covariances, tangent_band, full_proba, mean_dict, BANDS


def bin_metrics(y_true, y_pred, proba):
    try:
        auc = roc_auc_score(y_true, proba[:, 1])
    except ValueError:
        auc = np.nan
    return {
        "acc": float(np.mean(y_true == y_pred)),
        "bacc": balanced_accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "auc": auc,
    }


def ea_features(X, sessions, sfreq):
    """Cechy tangent+EA (filter-bank), liczone raz na osobę (niezależne od splitu)."""
    return np.concatenate(
        [tangent_band(covariances(bandpass(X, lo, hi, sfreq)), sessions, None, "EA")
         for (lo, hi) in BANDS],
        axis=1,
    )


def loso_binary(F, y_bin, sessions, block_ids):
    """LOSO-session na cechach F dla etykiet binarnych. Zwraca (win, blk) mean po foldach."""
    wins, blks = [], []
    for held in sorted(np.unique(sessions).tolist()):
        tr = np.where(sessions != held)[0]
        te = np.where(sessions == held)[0]
        if len(np.unique(y_bin[tr])) < 2:
            continue
        clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        clf.fit(F[tr], y_bin[tr])
        proba = full_proba(clf, F[te], 2)
        pred = proba.argmax(1)
        wins.append(bin_metrics(y_bin[te], pred, proba))
        bt, bp, bpr = subject_majority_vote(y_bin[te], pred, proba, block_ids[te])
        blks.append(bin_metrics(bt, bp, bpr))
    return mean_dict(wins), mean_dict(blks)


def parse_args():
    p = argparse.ArgumentParser(description="Binary cross-session sweep (tangent+EA, LDA) on data/study/")
    p.add_argument("--data-dir", type=str, default="data/study")
    p.add_argument("--win-sec", type=float, default=10.0)
    p.add_argument("--hop-sec", type=float, default=5.0)
    p.add_argument("--min-valid-frac", type=float, default=1.0)
    return p.parse_args()


def main():
    args = parse_args()
    data_dir = Path(args.data_dir) if Path(args.data_dir).is_absolute() else (PROJECT_ROOT / args.data_dir)
    npz_files = sorted(glob.glob(str(data_dir / "subj*.npz")))
    if not npz_files:
        raise SystemExit(f"Brak subj*.npz w {data_dir}")

    # Wczytaj raz cechy + meta na osobę
    subjects = []
    class_names = None
    for f in npz_files:
        X, y, sessions, block_ids, cn, subj_id, sfreq = load_subject_windows(
            f, args.win_sec, args.hop_sec, args.min_valid_frac, normalize="center")
        class_names = cn
        F = ea_features(X, sessions, sfreq)
        subjects.append((subj_id, F, y, sessions, block_ids))

    # Lista zadań binarnych: pary + rest-vs-aktywne
    rest_idx = class_names.index("rest")
    tasks = []
    for a, b in combinations(range(len(class_names)), 2):
        tasks.append((f"{class_names[a]} vs {class_names[b]}",
                      lambda y, a=a, b=b: (np.isin(y, [a, b]), (y == b).astype(int))))
    tasks.append(("rest vs aktywne",
                  lambda y: (np.ones(len(y), bool), (y != rest_idx).astype(int))))

    print(f"Okno: {args.win_sec}s / krok {args.hop_sec}s | min_valid_frac={args.min_valid_frac}")
    print(f"Metoda: tangent+EA + LDA, per-subject LOSO-session | losowo = 0.500\n")

    rows = []
    for name, fn in tasks:
        win_list, blk_list = [], []
        for subj_id, F, y, sessions, block_ids in subjects:
            mask, y_bin = fn(y)
            w, b = loso_binary(F[mask], y_bin[mask], sessions[mask], block_ids[mask])
            win_list.append(w); blk_list.append(b)
        rows.append((name, mean_dict(win_list), mean_dict(blk_list)))

    rows.sort(key=lambda r: r[2]["auc"], reverse=True)   # sortuj po block AUC

    header = f"{'zadanie binarne':<22} {'okna bacc':>10} {'okna auc':>9} | {'bloki bacc':>11} {'bloki auc':>10}"
    print(header)
    print("-" * len(header))
    for name, w, b in rows:
        print(f"{name:<22} {w['bacc']:>10.3f} {w['auc']:>9.3f} | {b['bacc']:>11.3f} {b['auc']:>10.3f}")

    print("\n  (5-klasowo dla odniesienia: tangent+EA bloki acc 0.287 / AUC 0.696; losowo binarne = 0.500)")


PROJECT_ROOT = Path(__file__).parent.parent

if __name__ == "__main__":
    main()
