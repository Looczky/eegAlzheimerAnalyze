"""
Charakterystyka SYGNAŁU USUNIĘTEGO przez ICA (mruganie) — względne moce pasm per osoba.

Dla każdej sesji: filter 1-40 + notch 50 + avg-ref -> ICA (jak w klasyfikacji) -> sygnał
usunięty = (przed ICA) - (po ICA). Liczymy jego widmo (Welch) na 10 kanałach używanych przez
model i względne moce pasm (Delta/Theta/Alpha/Beta/Gamma). Uśredniamy po sesjach osoby.

Sens: jeśli usunięty sygnał to czyste mruganie -> dominuje Delta(/Theta). Jeśli ma istotne
Alpha/Beta -> ICA zabiera też sygnał mózgowy (wyjaśnia negatywny wpływ na klasyfikację).

Wynik (results/bci_cortex_removed_bands/):
    removed_bands.png   — profile pasm per osoba + średnia (jeden wykres)
    removed_bands.csv   — względne moce pasm per osoba

Usage:
    python src/check_removed_signal_bands.py
"""

import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import welch

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from infer_bci_cortex import CANON19, RENAME_TO_ALZ, remove_ocular_ica  # noqa: E402

warnings.filterwarnings("ignore")

HP, LP = 4.0, 45.0     # pipeline 4-45 Hz (delta odcięta przed ICA)
BANDS = [("Theta", 4, 8), ("Alpha", 8, 13), ("Beta", 13, 30), ("Gamma", 30, 40)]
TOTAL = (4, 40)        # względna moc liczona w paśmie 4-40 (bez delty)
NPERSEG = 256          # przy 128 Hz -> rozdzielczość 0.5 Hz


def canon(ch):
    return RENAME_TO_ALZ.get(ch, ch)


def session_removed_psd(csv_path, wcz):
    """Zwraca (freqs, psd) usuniętego sygnału na 10 kanałach modelu, albo None gdy nic nie usunięto."""
    raw = wcz.load_raw(str(csv_path))
    raw.filter(HP, LP, verbose=False)
    raw.notch_filter(50, verbose=False)
    raw.set_eeg_reference("average", verbose=False)
    sfreq = raw.info["sfreq"]

    before = raw.get_data()                       # (14, T), kolejność = raw.ch_names
    ch_names = list(raw.ch_names)
    n_removed = remove_ocular_ica(raw)            # modyfikuje raw -> 'po ICA'
    if n_removed == 0:
        return None
    removed = before - raw.get_data()             # (14, T) — to, co ICA wycięła

    idx10 = [i for i, ch in enumerate(ch_names) if canon(ch) in CANON19]
    removed10 = removed[idx10]                     # (10, T)
    f, pxx = welch(removed10, fs=sfreq, nperseg=min(NPERSEG, removed10.shape[1]))
    return f, pxx.mean(axis=0)                      # uśrednij po 10 kanałach


def rel_bands(f, psd):
    """Względne moce pasm (band / total 4-40 Hz, bez delty)."""
    total = np.trapezoid(psd[(f >= TOTAL[0]) & (f <= TOTAL[1])],
                         f[(f >= TOTAL[0]) & (f <= TOTAL[1])])
    out = {}
    for name, lo, hi in BANDS:
        m = (f >= lo) & (f < hi)
        out[name] = float(np.trapezoid(psd[m], f[m]) / total) if total > 0 else np.nan
    return out


def main():
    bci_root = Path("/home/luki/Documents/projects/BCI_cortex")
    sys.path.insert(0, str(bci_root / "analiza"))
    import wczytywanie as wcz

    files = wcz.find_sessions(str(bci_root / "data"))
    by_subj = {}
    for csv_path in files:
        subj, sess = wcz.session_label(csv_path)
        res = session_removed_psd(csv_path, wcz)
        if res is None:
            print(f"  {subj}/{sess}: 0 komponentów — pomijam"); continue
        f, psd = res
        by_subj.setdefault(subj, []).append((f, psd))
        print(f"  {subj}/{sess}: ok")

    # Uśrednij PSD po sesjach osoby, policz względne pasma.
    rows = []
    subj_profiles = {}
    for subj, lst in sorted(by_subj.items()):
        f = lst[0][0]
        psd_mean = np.mean([p for _, p in lst], axis=0)
        rb = rel_bands(f, psd_mean)
        subj_profiles[subj] = rb
        rows.append({"subject": subj, "n_sessions": len(lst),
                     **{k: round(v, 4) for k, v in rb.items()}})

    df = pd.DataFrame(rows)
    out_dir = PROJECT_ROOT / "results" / "bci_cortex_removed_bands"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "removed_bands_4-45.csv", index=False)

    band_names = [b[0] for b in BANDS]
    avg = {b: np.nanmean([subj_profiles[s][b] for s in subj_profiles]) for b in band_names}

    # ── Wykres: profil pasm per osoba + średnia ──
    fig, ax = plt.subplots(figsize=(9, 5.5))
    x = np.arange(len(band_names))
    for subj in subj_profiles:
        ax.plot(x, [subj_profiles[subj][b] for b in band_names], "o-",
                lw=1.0, alpha=0.55, label=subj)
    ax.plot(x, [avg[b] for b in band_names], "ks--", lw=2.6, ms=8, label="ŚREDNIA")
    for i, b in enumerate(band_names):
        ax.text(i, avg[b], f" {avg[b]*100:.0f}%", fontsize=9, fontweight="bold", va="bottom")
    ax.set_xticks(x); ax.set_xticklabels(band_names)
    ax.set_ylabel("względna moc usuniętego sygnału (4-40 Hz, bez delty)")
    ax.set_title("Sygnał usunięty przez ICA na pipeline 4-45 Hz (delta odcięta) — względne moce pasm\n"
                 "(im więcej Alpha/Beta, tym więcej sygnału mózgowego ICA zabiera niepotrzebnie)")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "removed_bands_4-45.png", dpi=130)
    plt.close()

    print("\n=== Względne moce pasm USUNIĘTEGO sygnału ===")
    print(df.to_string(index=False))
    print("\nŚREDNIA: " + " | ".join(f"{b} {avg[b]*100:.1f}%" for b in band_names))
    print(f"\nZapisano: {out_dir}")


if __name__ == "__main__":
    main()
