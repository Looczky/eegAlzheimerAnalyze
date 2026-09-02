"""
Test pomysłu z NARASTAJĄCYM buforem: jak długi musi być sygnał, żeby ICA stała się wiarygodna.

Dla każdej z N sesji BCI_cortex rośnie bufor od krótkiego do całej sesji; przy każdej długości
dopasowujemy ICA i mierzymy:
  * n_iter_  — liczba iteracji (zbieżność: < max_iter=1000 = OK, == 1000 = brak zbieżności),
  * czas dopasowania ICA [s] — pokazuje, że pełny refit na rosnącym buforze ma rosnący koszt,
  * liczbę wykrytych komponentów mrugania (próg korelacji 0.6, proxy AF3/AF4).

Rysunek: MEDIANA po sesjach (n_iter i czas) względem długości bufora; odniesienie do reguły
~20·kanały² próbek (dla 14 kan. ≈ 31 s przy 128 Hz).

Usage:
    python src/test_ica_growing_buffer.py --sessions 10
"""

import argparse
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from benchmark_predict_time import EOG_PROXY, ICA_N_COMPONENTS  # noqa: E402

warnings.filterwarnings("ignore")

# Długości bufora [s] — zagęszczone w krytycznym zakresie 5–60 s, rzadsze dalej.
BUFFER_LENS = [5, 10, 15, 20, 25, 30, 40, 50, 60, 90, 120, 180, 240, 300, 400, 9999]


def fit_ica(raw_buf):
    """Dopasowuje ICA do bufora; zwraca (n_iter, converged, czas_s, n_blink)."""
    n_comp = min(ICA_N_COMPONENTS, len(raw_buf.ch_names) - 2)
    ica = mne.preprocessing.ICA(n_components=n_comp, method="fastica",
                                max_iter="auto", random_state=42, verbose=False)
    s = time.perf_counter()
    ica.fit(raw_buf, verbose=False)
    dt = time.perf_counter() - s
    bad = set()
    for ch in [c for c in EOG_PROXY if c in raw_buf.ch_names]:
        idx, _ = ica.find_bads_eog(raw_buf, ch_name=ch, measure="correlation",
                                   threshold=0.6, verbose=False)
        bad.update(idx)
    return ica.n_iter_, int(ica.n_iter_ < ica.max_iter), dt, len(bad)


def main():
    ap = argparse.ArgumentParser(description="ICA na narastającym buforze (BCI_cortex).")
    ap.add_argument("--bci-root", default="/home/luki/Documents/projects/BCI_cortex")
    ap.add_argument("--sessions", type=int, default=10)
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.bci_root) / "analiza"))
    import wczytywanie as wcz

    files = wcz.find_sessions(str(Path(args.bci_root) / "data"))[: args.sessions]
    rule_s = 20 * 14 ** 2 / 128.0   # reguła 20·k² próbek -> sekundy przy 128 Hz
    print(f"Sesje: {len(files)} | reguła 20·14²/128 ≈ {rule_s:.0f} s\n")

    recs = []
    for si, csv in enumerate(files):
        subj, session = wcz.session_label(csv)
        raw = wcz.load_raw(str(csv))
        raw.filter(1., 40., verbose=False)
        raw.notch_filter(50, verbose=False)
        raw.set_eeg_reference("average", verbose=False)   # avg-ref PRZED ICA (kluczowe)
        dur = raw.times[-1]
        for L in BUFFER_LENS:
            Lc = min(L, dur)
            if Lc < 3:                       # za krótko na cokolwiek
                continue
            buf = raw.copy().crop(0, Lc)
            n_iter, conv, dt, n_blink = fit_ica(buf)
            recs.append(dict(session=f"{subj}/{session}", buffer_s=round(Lc, 1),
                             buffer_req=round(Lc, 1) if L != 9999 else round(dur, 1),
                             L_nominal=L, n_iter=n_iter, converged=conv,
                             ica_time_s=round(dt, 3), n_blink=n_blink))
            if L >= dur:                     # osiągnięto całą sesję
                break
        print(f"  [{si+1}/{len(files)}] {subj}/{session} (dł. {dur:.0f} s) — gotowe")

    df = pd.DataFrame(recs)
    out_dir = PROJECT_ROOT / "results" / "bci_cortex_ica_growth"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "ica_growth.csv", index=False)

    # Agregacja: mediana po sesjach dla każdej NOMINALNEJ długości bufora.
    g = df.groupby("L_nominal")
    agg = g.agg(buffer_s=("buffer_s", "median"),
                n_iter_med=("n_iter", "median"),
                conv_frac=("converged", "mean"),
                time_med=("ica_time_s", "median"),
                blink_med=("n_blink", "median"),
                n=("session", "count")).reset_index().sort_values("buffer_s")
    agg = agg[agg["n"] >= 2]                  # tylko długości obecne w ≥2 sesjach

    print("\n=== MEDIANA po sesjach ===")
    print(f"{'bufor[s]':>9} {'n_iter':>8} {'%zbież':>7} {'czas[s]':>8} {'#mrug':>6} {'n':>3}")
    for r in agg.itertuples(index=False):
        print(f"{r.buffer_s:9.0f} {r.n_iter_med:8.0f} {100*r.conv_frac:6.0f}% "
              f"{r.time_med:8.3f} {r.blink_med:6.0f} {r.n:3d}")

    # ── Wykres: mediana n_iter i czas ICA vs długość bufora ──
    x = agg["buffer_s"].to_numpy()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))

    ax1.plot(x, agg["n_iter_med"], "o-", color="#225", label="mediana n_iter")
    ax1.axhline(1000, color="red", ls="--", lw=1, label="max_iter=1000 (brak zbieżności)")
    ax1.axvline(rule_s, color="green", ls=":", lw=1.5, label=f"reguła 20·k² ≈ {rule_s:.0f} s")
    ax1b = ax1.twinx()
    ax1b.plot(x, 100 * agg["conv_frac"], "s--", color="#C84", alpha=0.7, label="% sesji zbieżnych")
    ax1b.set_ylabel("% sesji zbieżnych", color="#C84"); ax1b.set_ylim(-5, 105)
    ax1.set_xscale("log"); ax1.set_xlabel("długość bufora [s] (log)")
    ax1.set_ylabel("mediana n_iter"); ax1.set_title("Zbieżność ICA vs ilość danych")
    h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax1b.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=8, loc="center right")

    ax2.plot(x, agg["time_med"], "o-", color="#852")
    ax2.axvline(rule_s, color="green", ls=":", lw=1.5)
    ax2.set_xscale("log"); ax2.set_yscale("log")
    ax2.set_xlabel("długość bufora [s] (log)"); ax2.set_ylabel("mediana czasu ICA [s] (log)")
    ax2.set_title("Koszt pełnego refitu ICA rośnie z buforem")

    fig.suptitle(f"ICA na narastającym buforze — mediana po {len(files)} sesjach BCI_cortex", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_dir / "ica_growth.png", dpi=130)
    plt.close()
    print(f"\nZapisano: {out_dir}")


if __name__ == "__main__":
    main()
