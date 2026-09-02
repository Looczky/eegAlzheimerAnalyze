"""
Sonda separowalności dla data/study/ — Random Forest na cechach band-power.

Cel: rozstrzygnąć, czy słaby wynik transformerów (sufit within-session ~0.26)
bierze się z (a) niemożności nauczenia cech spektralnych z małych danych przez
uczony front-end CNN, czy (b) z tego, że sygnał jest po prostu słaby.

Metoda: te same okna co transformery (load_subject_windows), te same cechy
spektralne co istniejąca sonda RF (rf_train.spectral_chunk: względne moce
δ/θ/α/β + TAR per kanał, Welch), Random Forest. Dwa schematy walidacji per osoba:
  * loso-session     — leave-one-session-out (cel, brak wycieku między sesjami),
  * within-session   — losowy podział stratyfikowany okien (sufit / sanity check).

Raportuje (mean ± std po foldach, per osoba i ogółem): acc, balanced-acc, macro-F1,
AUC na poziomie okien i bloków + baseline większościowy.

Użycie:
    cd src
    python probe_study.py                       # 10 s okno, oba schematy
    python probe_study.py --win-sec 4 --hop-sec 2 --min-valid-frac 0.9
"""

import argparse
import glob
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import label_binarize

from train_study import load_subject_windows
from rf_train import spectral_chunk, BANDS
from train import subject_majority_vote

PROJECT_ROOT = Path(__file__).parent.parent


def metrics(y_true, y_pred, proba, n_classes):
    acc = float(np.mean(y_true == y_pred))
    bacc = balanced_accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    try:
        yb = label_binarize(y_true, classes=np.arange(n_classes))
        auc = roc_auc_score(yb, proba, average="macro", multi_class="ovr")
    except ValueError:
        auc = np.nan
    return {"acc": acc, "bacc": bacc, "f1": f1, "auc": auc}


def get_splits(cv, sessions, y, n_folds):
    idx = np.arange(len(y))
    if cv == "within-session":
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
        return [(f"fold{i}", tr, te) for i, (tr, te) in enumerate(skf.split(idx, y))]
    return [(h, idx[sessions != h], idx[sessions == h])
            for h in sorted(np.unique(sessions).tolist())]


def eval_fold(Xf, y, block_ids, train_idx, test_idx, n_classes):
    clf = RandomForestClassifier(n_estimators=400, random_state=42,
                                 class_weight="balanced", n_jobs=-1)
    clf.fit(Xf[train_idx], y[train_idx])

    # Wyrównaj kolumny predict_proba do pełnego zestawu klas (RF zna tylko klasy z train).
    proba = np.zeros((len(test_idx), n_classes), dtype=float)
    raw = clf.predict_proba(Xf[test_idx])
    for j, c in enumerate(clf.classes_):
        proba[:, c] = raw[:, j]
    pred = proba.argmax(1)
    yte = y[test_idx]

    win = metrics(yte, pred, proba, n_classes)
    bt, bp, bpr = subject_majority_vote(yte, pred, proba, block_ids[test_idx])
    blk = metrics(bt, bp, bpr, n_classes)

    maj_class = int(np.bincount(y[train_idx], minlength=n_classes).argmax())
    maj_bacc = balanced_accuracy_score(yte, np.full_like(yte, maj_class))
    return win, blk, maj_bacc


def agg(dicts, key):
    vals = [d[key] for d in dicts]
    return float(np.nanmean(vals)), float(np.nanstd(vals))


def run_scheme(cv, npz_files, args):
    print("\n" + "=" * 78)
    print(f"  SCHEMAT: {cv}   |   cechy: band-power ({'+'.join(BANDS)}+TAR per kanał)")
    print("=" * 78)
    header = f"{'osoba':<8} {'okna: acc':>10} {'bacc':>7} {'f1':>7} {'auc':>7} | " \
             f"{'bloki: acc':>11} {'bacc':>7} {'f1':>7} {'auc':>7} | {'maj.bacc':>8}"
    print(header)

    subj_means = []
    for f in npz_files:
        X, y, sessions, block_ids, class_names, subj_id, sfreq = load_subject_windows(
            f, args.win_sec, args.hop_sec, args.min_valid_frac)
        n_classes = len(class_names)
        Xf = spectral_chunk(X, sfreq)                       # (n, 5*kanały)

        splits = get_splits(cv, sessions, y, args.n_folds)
        wins, blks, majs = [], [], []
        for tag, tr, te in splits:
            w, b, m = eval_fold(Xf, y, block_ids, tr, te, n_classes)
            wins.append(w); blks.append(b); majs.append(m)

        wm = {k: agg(wins, k)[0] for k in wins[0]}
        bm = {k: agg(blks, k)[0] for k in blks[0]}
        maj = float(np.mean(majs))
        subj_means.append((wm, bm, maj))
        print(f"{subj_id:<8} {wm['acc']:>10.3f} {wm['bacc']:>7.3f} {wm['f1']:>7.3f} "
              f"{wm['auc']:>7.3f} | {bm['acc']:>11.3f} {bm['bacc']:>7.3f} {bm['f1']:>7.3f} "
              f"{bm['auc']:>7.3f} | {maj:>8.3f}  ({len(splits)} foldów)")

    # Średnia po osobach
    def mean_over(sel, key):
        return float(np.nanmean([s[sel][key] for s in subj_means]))
    wmean = {k: mean_over(0, k) for k in subj_means[0][0]}
    bmean = {k: mean_over(1, k) for k in subj_means[0][1]}
    majmean = float(np.mean([s[2] for s in subj_means]))
    print("-" * len(header))
    print(f"{'MEAN':<8} {wmean['acc']:>10.3f} {wmean['bacc']:>7.3f} {wmean['f1']:>7.3f} "
          f"{wmean['auc']:>7.3f} | {bmean['acc']:>11.3f} {bmean['bacc']:>7.3f} {bmean['f1']:>7.3f} "
          f"{bmean['auc']:>7.3f} | {majmean:>8.3f}")
    return wmean, bmean


def parse_args():
    p = argparse.ArgumentParser(description="Band-power + Random Forest separability probe on data/study/")
    p.add_argument("--data-dir", type=str, default="data/study")
    p.add_argument("--win-sec", type=float, default=10.0)
    p.add_argument("--hop-sec", type=float, default=5.0)
    p.add_argument("--min-valid-frac", type=float, default=1.0)
    p.add_argument("--n-folds", type=int, default=5, help="Foldy dla within-session")
    return p.parse_args()


def main():
    args = parse_args()
    data_dir = Path(args.data_dir) if Path(args.data_dir).is_absolute() else (PROJECT_ROOT / args.data_dir)
    npz_files = sorted(glob.glob(str(data_dir / "subj*.npz")))
    if not npz_files:
        raise SystemExit(f"Brak subj*.npz w {data_dir}")

    print(f"Okno: {args.win_sec}s / krok {args.hop_sec}s | min_valid_frac={args.min_valid_frac}")
    print(f"Osoby: {[Path(f).stem for f in npz_files]}")
    print(f"Poziom losowy (5 klas): acc/bacc ≈ 0.200")

    results = {}
    for cv in ["loso-session", "within-session"]:
        results[cv] = run_scheme(cv, npz_files, args)

    print("\n" + "#" * 78)
    print("  PORÓWNANIE (band-power+RF vs transformery, średnia po osobach)")
    print("#" * 78)
    print(f"  {'metryka (okna)':<22} {'LOSO':>8} {'within':>8}")
    for k, name in [("acc", "acc"), ("bacc", "balanced-acc"), ("f1", "macro-F1"), ("auc", "AUC")]:
        print(f"  {name:<22} {results['loso-session'][0][k]:>8.3f} {results['within-session'][0][k]:>8.3f}")
    print("\n  Dla odniesienia (transformery, okna, mean po osobach):")
    print(f"    enhanced  LOSO acc≈0.236 / within acc≈0.259")
    print(f"    aft       LOSO acc≈0.192 / within acc≈0.265")


if __name__ == "__main__":
    main()
