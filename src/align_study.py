"""
Atak na cross-session shift dla data/study/ — Riemannian tangent space
z Euclidean Alignment (recentrowanie kowariancji per sesja).

Tło: band-power+RF i transformery dają ~0.70 acc within-session, ale ~losowo (0.18)
w LOSO-session. Wąskim gardłem celu jest przesunięcie między sesjami, nie model.
Standardowe lekarstwo: wyrównać rozkłady kowariancji między sesjami.

Metoda (per osoba, schemat per-subject Leave-One-Session-Out):
  1. okna (centrowane, bez z-score — zachowana amplituda) → filter-bank: pasma δ/θ/α/β,
  2. per okno per pasmo: spatial covariance (kanały×kanały) + shrinkage,
  3. dwie referencje (ablacja):
       * none — tangent space wokół średniej kowariancji TRENINGU (brak adaptacji),
       * EA   — Euclidean Alignment: każda sesja wybielana własną średnią kowariancją
                R̄_s^{-1/2} (UNSUPERVISED, liczone też dla sesji testowej), potem tangent w I,
  4. wektory tangent (konkatenacja pasm) → LDA (shrinkage='auto'),
  5. metryki okna + bloki (majority vote), mean ± std po foldach, per osoba i ogółem.

Użycie:
    cd src
    python align_study.py                       # 10 s okno, pasma δ/θ/α/β
    python align_study.py --win-sec 4 --hop-sec 2 --min-valid-frac 0.9
"""

import argparse
import glob
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.signal import butter, filtfilt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import label_binarize

from train_study import load_subject_windows
from train import subject_majority_vote

PROJECT_ROOT = Path(__file__).parent.parent
BANDS = [(1, 4), (4, 8), (8, 13), (13, 30)]   # delta, theta, alpha, beta
SHRINKAGE = 0.1                                # regularyzacja kowariancji (stabilność eigh)


# ── Operacje na macierzach SPD ──────────────────────────────────────────────

def bandpass(X, lo, hi, fs, order=4):
    """X: (n, time, ch) → pasmowo-przepustowy wzdłuż czasu."""
    ny = 0.5 * fs
    b, a = butter(order, [lo / ny, min(hi / ny, 0.99)], btype="band")
    return filtfilt(b, a, X, axis=1)


def covariances(Xb):
    """(n, time, ch) → (n, ch, ch) kowariancje z shrinkage."""
    n, T, C = Xb.shape
    out = np.empty((n, C, C))
    eye = np.eye(C)
    for i in range(n):
        x = Xb[i]
        cov = (x.T @ x) / (T - 1)
        out[i] = (1 - SHRINKAGE) * cov + SHRINKAGE * (np.trace(cov) / C) * eye
    return out


def invsqrt(M):
    w, V = eigh(M)
    w = np.clip(w, 1e-12, None)
    return (V * (1.0 / np.sqrt(w))) @ V.T


def tangent_vec(C):
    """logm(SPD) → wektoryzacja górnego trójkąta (√2 poza diagonalą)."""
    w, V = eigh(C)
    w = np.clip(w, 1e-12, None)
    L = (V * np.log(w)) @ V.T
    n = L.shape[0]
    iu = np.triu_indices(n, 1)
    return np.concatenate([np.diag(L), np.sqrt(2.0) * L[iu]])


def tangent_band(bc, sessions, train_idx, method):
    """Wektory tangent dla jednego pasma (wszystkie okna)."""
    n = bc.shape[0]
    feats = [None] * n
    if method == "none":
        ref_inv = invsqrt(bc[train_idx].mean(0))          # referencja = średnia treningu
        for i in range(n):
            feats[i] = tangent_vec(ref_inv @ bc[i] @ ref_inv)
    else:  # EA — wybielanie per sesja własną średnią
        for s in np.unique(sessions):
            sidx = np.where(sessions == s)[0]
            W = invsqrt(bc[sidx].mean(0))
            for i in sidx:
                feats[i] = tangent_vec(W @ bc[i] @ W)
    return np.array(feats)


# ── Metryki ──────────────────────────────────────────────────────────────────

def metrics(y_true, y_pred, proba, n_classes):
    try:
        yb = label_binarize(y_true, classes=np.arange(n_classes))
        auc = roc_auc_score(yb, proba, average="macro", multi_class="ovr")
    except ValueError:
        auc = np.nan
    return {
        "acc": float(np.mean(y_true == y_pred)),
        "bacc": balanced_accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "auc": auc,
    }


def full_proba(clf, Xte, n_classes):
    proba = np.zeros((len(Xte), n_classes))
    raw = clf.predict_proba(Xte)
    for j, c in enumerate(clf.classes_):
        proba[:, c] = raw[:, j]
    return proba


def mean_dict(dicts):
    return {k: float(np.nanmean([d[k] for d in dicts])) for k in dicts[0]}


# ── Przebieg per osoba (LOSO-session, ablacja none vs EA) ───────────────────

def run_subject(npz, args):
    X, y, sessions, block_ids, class_names, subj_id, sfreq = load_subject_windows(
        npz, args.win_sec, args.hop_sec, args.min_valid_frac, normalize="center")
    n_classes = len(class_names)

    band_covs = [covariances(bandpass(X, lo, hi, sfreq)) for (lo, hi) in BANDS]
    uniq_sess = sorted(np.unique(sessions).tolist())

    res = {m: {"win": [], "blk": []} for m in ("none", "EA")}
    for held in uniq_sess:
        tr = np.where(sessions != held)[0]
        te = np.where(sessions == held)[0]
        for method in ("none", "EA"):
            F = np.concatenate([tangent_band(bc, sessions, tr, method) for bc in band_covs], axis=1)
            clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
            clf.fit(F[tr], y[tr])
            proba = full_proba(clf, F[te], n_classes)
            pred = proba.argmax(1)
            res[method]["win"].append(metrics(y[te], pred, proba, n_classes))
            bt, bp, bpr = subject_majority_vote(y[te], pred, proba, block_ids[te])
            res[method]["blk"].append(metrics(bt, bp, bpr, n_classes))

    return subj_id, len(uniq_sess), {m: {lvl: mean_dict(res[m][lvl]) for lvl in res[m]} for m in res}


def parse_args():
    p = argparse.ArgumentParser(description="Euclidean Alignment + Riemannian tangent space (cross-session) on data/study/")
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

    print(f"Okno: {args.win_sec}s / krok {args.hop_sec}s | min_valid_frac={args.min_valid_frac}")
    print(f"Pasma: {BANDS} | cechy: tangent space (filter-bank kowariancji)")
    print(f"Schemat: per-subject Leave-One-Session-Out | poziom losowy (5 klas) ≈ 0.200\n")

    header = (f"{'osoba':<8} {'metoda':<6} {'okna: acc':>10} {'bacc':>7} {'f1':>7} {'auc':>7} | "
              f"{'bloki: acc':>11} {'bacc':>7} {'f1':>7} {'auc':>7}")
    print(header)
    print("-" * len(header))

    by_method = {"none": [], "EA": []}
    for f in npz_files:
        subj_id, n_sess, r = run_subject(f, args)
        for method in ("none", "EA"):
            w, b = r[method]["win"], r[method]["blk"]
            by_method[method].append(r[method])
            print(f"{subj_id:<8} {method:<6} {w['acc']:>10.3f} {w['bacc']:>7.3f} {w['f1']:>7.3f} "
                  f"{w['auc']:>7.3f} | {b['acc']:>11.3f} {b['bacc']:>7.3f} {b['f1']:>7.3f} {b['auc']:>7.3f}")
        print("-" * len(header))

    print("\n" + "#" * len(header))
    print("  ŚREDNIA PO OSOBACH (LOSO-session)")
    print("#" * len(header))
    for method in ("none", "EA"):
        w = mean_dict([r["win"] for r in by_method[method]])
        b = mean_dict([r["blk"] for r in by_method[method]])
        print(f"{'MEAN':<8} {method:<6} {w['acc']:>10.3f} {w['bacc']:>7.3f} {w['f1']:>7.3f} "
              f"{w['auc']:>7.3f} | {b['acc']:>11.3f} {b['bacc']:>7.3f} {b['f1']:>7.3f} {b['auc']:>7.3f}")
    print("\n  Odniesienie LOSO (okna, mean po osobach):")
    print("    band-power+RF   acc≈0.183 / AUC≈0.510")
    print("    enhanced/aft    acc≈0.236 / 0.192")


if __name__ == "__main__":
    main()
