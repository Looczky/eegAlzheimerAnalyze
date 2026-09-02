"""
Diagnostyka separowalności klas NA POZIOMIE BADANEGO (nie epoki).

Sens: zbiorcze wykresy (średnia klasy po wszystkich epokach) potrafią pokazać
fałszywą separację — różnicę robi kilku badanych, a rozrzut MIĘDZY osobami jest
ogromny. Uczciwy test cross-subject to:
  * punkt = badany, kolor = klasa  (czy chmury klas się nakładają?),
  * t-SNE pokolorowany wg klasy ORAZ wg badanego (czy klastry to klasy, czy osoby?),
  * PSD per klasa z rozrzutem międzyosobniczym (czy wstęgi się nakładają?).

Wszystko liczone w kawałkach prosto z memmapy (bez ładowania całego EEG do RAM).
NIE dotyka modelu OT — czysta diagnostyka. Wykresy zapisywane do results/.

Użycie:
    python src/check_classification_types.py -g AF
"""

import argparse
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

from utils import unique_sorted_string

PROJECT_ROOT = Path(__file__).parent.parent
WINDOW_SEC = 10.0   # okno z preprocess (make_fixed_length_epochs duration=10.0)
CHUNK = 256

# char grupy → nazwa; indeks etykiety = pozycja alfabetyczna grupy (jak w preprocess).
GROUP_NAMES = {'A': 'Alzheimer', 'C': 'Zdrowi', 'F': 'FTD'}
NAME_COLORS = {'Alzheimer': "#d62728", 'FTD': "#1f77b4", 'Zdrowi': "#2ca02c"}

BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30)}

# Kanoniczna kolejność 19 kanałów 10-20 dla tego datasetu (ds004504).
# UWAGA: zakłada tę kolejność w danych; jeśli inna, kontrast czołowo-tylny będzie błędny.
CH_ORDER = ['Fp1', 'Fp2', 'F7', 'F3', 'Fz', 'F4', 'F8', 'T3', 'C3', 'Cz',
            'C4', 'T4', 'T5', 'P3', 'Pz', 'P4', 'T6', 'O1', 'O2']
FRONTAL_IDX   = [0, 1, 2, 3, 4, 5, 6]      # Fp1 Fp2 F7 F3 Fz F4 F8
POSTERIOR_IDX = [12, 13, 14, 15, 16, 17, 18]  # T5 P3 Pz P4 T6 O1 O2

_trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))


def parse_args():
    p = argparse.ArgumentParser(description="Per-subject class separability diagnostics")
    p.add_argument('-g', '--groups', default='AF', type=unique_sorted_string)
    p.add_argument('-f', '--fold', type=int, default=0)
    p.add_argument('--tsne-epochs', type=int, default=1500,
                   help="ile epok podpróbkować do t-SNE pokolorowanego wg badanego")
    return p.parse_args()


# ── Wczytywanie (memmap, bez ładowania całości) ─────────────────────────────

def open_split(fold_dir, split):
    X = np.load(fold_dir / f"{split}_X.npy", mmap_mode='r')   # (N, T, C)
    y = np.load(fold_dir / f"{split}_y.npy")
    subs = np.load(fold_dir / f"{split}_subjects.npy", allow_pickle=True)
    return X, y, subs


def chunk_spectra(xb, fs):
    """xb: (n, T, C) → (band_powers dict per kanał, psd (n,F), freqs)."""
    F = np.abs(np.fft.rfft(xb, axis=1)) ** 2          # (n, Fr, C)
    freqs = np.fft.rfftfreq(xb.shape[1], 1.0 / fs)
    powers = {}
    for name, (lo, hi) in BANDS.items():
        m = (freqs >= lo) & (freqs < hi)
        powers[name] = F[:, m, :].mean(axis=1)        # (n, C)
    psd = F.mean(axis=2)                              # (n, Fr) — średnia po kanałach
    return powers, psd, freqs


# ── Główna agregacja ────────────────────────────────────────────────────────

def main():
    args = parse_args()
    fold_dir = PROJECT_ROOT / f"preprocessed_data_derived_{args.groups}" / f"fold_{args.fold}"
    out_dir = PROJECT_ROOT / "analyze-data" / f"separability_{args.groups}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # indeks etykiety → nazwa (pozycja alfabetyczna grupy, zgodnie z preprocess)
    idx_to_name = {i: GROUP_NAMES.get(ch, ch) for i, ch in enumerate(sorted(set(args.groups)))}
    col = lambda c: NAME_COLORS.get(idx_to_name[c], "#777777")

    # train + test fold 0 razem → każdy badany dokładnie raz (rozłączne podzbiory).
    splits = [open_split(fold_dir, s) for s in ("train", "test")]
    n_channels = splits[0][0].shape[2]
    fs = splits[0][0].shape[1] / WINDOW_SEC
    print(f"Grupy={args.groups}  fold={args.fold}  kanały={n_channels}  fs={fs:.0f} Hz")
    use_topo = (n_channels == 19)
    if not use_topo:
        print(f"  UWAGA: {n_channels} kanałów ≠ 19 — pomijam kontrast czołowo-tylny.")

    # akumulatory per badany
    agg = {}   # subj -> dict(sumy)
    freqs_ref = None
    tsne_feats, tsne_subj, tsne_cls = [], [], []   # podpróbka epok do t-SNE wg badanego
    rng = np.random.default_rng(42)

    for X, y, subs in splits:
        N = X.shape[0]
        for i in range(0, N, CHUNK):
            xb = np.asarray(X[i:i + CHUNK], dtype=np.float32)
            powers, psd, freqs = chunk_spectra(xb, fs)
            if freqs_ref is None:
                freqs_ref = freqs
            sb = subs[i:i + CHUNK]
            yb = y[i:i + CHUNK]

            for j in range(xb.shape[0]):
                s = sb[j]
                if s not in agg:
                    agg[s] = {"label": int(yb[j]), "n": 0,
                              **{b: np.zeros(n_channels) for b in BANDS},
                              "psd": np.zeros_like(psd[j])}
                a = agg[s]
                a["n"] += 1
                for b in BANDS:
                    a[b] += powers[b][j]
                a["psd"] += psd[j]

            # podpróbka epok do t-SNE (relatywne moce pasmowe per kanał)
            rel = _relative_bandpower(powers)          # (n, 4*C)
            keep = rng.random(xb.shape[0]) < (args.tsne_epochs / max(N * len(splits), 1))
            tsne_feats.append(rel[keep]); tsne_subj.append(sb[keep]); tsne_cls.append(yb[keep])
            del xb

    # finalizacja: per-subject średnie
    subjects = list(agg.keys())
    labels   = np.array([agg[s]["label"] for s in subjects])
    feat_rows, tar, fp_ratio, psd_rows = [], [], [], []
    for s in subjects:
        a = agg[s]; n = a["n"]
        means = {b: a[b] / n for b in BANDS}
        total = sum(means.values()) + 1e-12
        rel = np.concatenate([means[b] / total for b in BANDS])   # 4*C
        feat_rows.append(rel)
        tar.append(np.mean(means["theta"] / (means["alpha"] + 1e-12)))
        if use_topo:
            fp_ratio.append(means["theta"][FRONTAL_IDX].mean()
                            / (means["theta"][POSTERIOR_IDX].mean() + 1e-12))
        psd_rows.append(a["psd"] / n)

    feat_rows = np.array(feat_rows)
    tar = np.array(tar)
    fp_ratio = np.array(fp_ratio) if use_topo else None
    psd_rows = np.array(psd_rows)
    present = [c for c in idx_to_name if c in set(labels)]
    print(f"Badanych: {len(subjects)}  rozkład klas: "
          f"{ {idx_to_name[c]: int((labels==c).sum()) for c in present} }")

    # ── liczby: rozkład cech per klasa po badanych ─────────────────────────
    print("\nCechy per klasa (mean ± std PO BADANYCH):")
    for c in present:
        m = labels == c
        line = f"  {idx_to_name[c]:10s} TAR={tar[m].mean():.3f}±{tar[m].std():.3f}"
        if use_topo:
            line += f"  theta_przód/tył={fp_ratio[m].mean():.3f}±{fp_ratio[m].std():.3f}"
        print(line)

    # ── PLOT 1: scatter per badany (interpretowalne cechy) ─────────────────
    plt.figure(figsize=(6, 5))
    if use_topo:
        for c in present:
            m = labels == c
            plt.scatter(tar[m], fp_ratio[m], c=col(c), label=idx_to_name[c],
                        s=60, edgecolor='k', linewidth=0.4, alpha=0.85)
        plt.xlabel("TAR (theta/alfa, średnia po kanałach)")
        plt.ylabel("theta czołowa / theta potyliczna")
    else:
        for c in present:
            m = labels == c
            plt.scatter(tar[m], rng.normal(c, 0.05, m.sum()), c=col(c),
                        label=idx_to_name[c], s=60, edgecolor='k', linewidth=0.4, alpha=0.85)
        plt.xlabel("TAR (theta/alfa)"); plt.ylabel("klasa (jitter)")
    plt.title("Cechy spektralne — 1 punkt = 1 badany")
    plt.legend(); plt.tight_layout()
    plt.savefig(out_dir / "per_subject_features.svg", format="svg"); plt.close()

    # ── PLOT 2: t-SNE per badany, kolor = klasa ────────────────────────────
    if len(subjects) > 5:
        Z = TSNE(n_components=2, perplexity=min(15, len(subjects) - 1),
                 random_state=42, init='pca').fit_transform(
                     StandardScaler().fit_transform(feat_rows))
        plt.figure(figsize=(6, 5))
        for c in present:
            m = labels == c
            plt.scatter(Z[m, 0], Z[m, 1], c=col(c), label=idx_to_name[c],
                        s=60, edgecolor='k', linewidth=0.4)
        plt.title("t-SNE cech per BADANY (kolor = klasa)")
        plt.legend(); plt.tight_layout()
        plt.savefig(out_dir / "tsne_subject_by_class.svg", format="svg"); plt.close()

    # ── PLOT 3: t-SNE epok, kolor = badany (pokazuje klastry osób) ──────────
    Ef = np.concatenate(tsne_feats); Es = np.concatenate(tsne_subj); Ec = np.concatenate(tsne_cls)
    if len(Ef) > 10:
        Ze = TSNE(n_components=2, perplexity=30, random_state=42, init='pca').fit_transform(
            StandardScaler().fit_transform(Ef))
        uniq = list(dict.fromkeys(Es))
        s2i = {s: i for i, s in enumerate(uniq)}
        fig, ax = plt.subplots(1, 2, figsize=(12, 5))
        ax[0].scatter(Ze[:, 0], Ze[:, 1], c=[s2i[s] for s in Es], cmap="tab20", s=6)
        ax[0].set_title(f"t-SNE epok — kolor = BADANY ({len(uniq)} osób)")
        for c in present:
            m = Ec == c
            ax[1].scatter(Ze[m, 0], Ze[m, 1], c=col(c), label=idx_to_name[c], s=6)
        ax[1].set_title("t-SNE epok — kolor = klasa"); ax[1].legend()
        plt.tight_layout()
        plt.savefig(out_dir / "tsne_epoch_subject_vs_class.svg", format="svg"); plt.close()

    # ── PLOT 4: PSD per klasa z rozrzutem międzyosobniczym ─────────────────
    fig, axes = plt.subplots(1, len(present), figsize=(5 * len(present), 4), squeeze=False)
    fmask = (freqs_ref >= 1) & (freqs_ref <= 40)
    for ax, c in zip(axes[0], present):
        m = labels == c
        for row in psd_rows[m]:
            ax.plot(freqs_ref[fmask], row[fmask], color=col(c), alpha=0.18, lw=0.7)
        ax.plot(freqs_ref[fmask], psd_rows[m].mean(0)[fmask], color='k', lw=2, label="średnia")
        ax.set_title(idx_to_name[c]); ax.set_xlabel("Hz"); ax.set_ylabel("Moc")
        ax.legend()
    plt.suptitle("PSD per klasa (cienkie = badani, gruba = średnia)")
    plt.tight_layout()
    plt.savefig(out_dir / "psd_per_class_spread.svg", format="svg"); plt.close()

    print(f"\nWykresy zapisane → {out_dir}")


def _relative_bandpower(powers):
    """(dict band→(n,C)) → (n, 4*C) względne moce pasmowe."""
    total = sum(powers.values()) + 1e-12
    return np.concatenate([powers[b] / total for b in BANDS], axis=1)


if __name__ == "__main__":
    main()
