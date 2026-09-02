"""
Diagnostyka wykrywania mrugań przez ICA na oknach BCI_cortex.

Sprawdza, czy `find_bads_eog` (proxy EOG = czołowe AF3/AF4) słusznie wskazuje komponenty
mrugania, czyli:
  * jak często w ogóle coś wykrywa (detection rate) i ile komponentów,
  * czy usunięcie redukuje sygnał w kanałach CZOŁOWYCH (tam mruganie dominuje),
  * czy NIE niszczy kanałów POTYLICZNYCH (O1/O2 — mrugania tam nie ma → specyficzność),
  * rysunek kontrolny: przebieg AF3 przed/po + źródło i topografia odrzuconego komponentu
    (mrugnięcie = topografia czołowa, ostre wychylenia ~0.2–0.4 s).

Usage:
    python src/check_blink_ica.py --n 60
"""

import argparse
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from benchmark_predict_time import iter_segments, EOG_PROXY, ICA_N_COMPONENTS  # noqa: E402

warnings.filterwarnings("ignore")

FRONTAL = ["AF3", "AF4"]          # tam mruganie ma maksimum
POSTERIOR = ["O1", "O2"]          # tam mrugania nie ma → kontrola specyficzności


def ptp_var(raw, picks):
    """Zwraca (mean peak-to-peak, mean variance) po wskazanych kanałach."""
    d = raw.get_data(picks=picks)
    return float(np.ptp(d, axis=1).mean()), float(d.var(axis=1).mean())


def run_one(seg):
    """filter -> ICA -> find_bads_eog. Zwraca słownik metryk + obiekty do rysunku."""
    seg.filter(1., 40., verbose=False)
    seg.notch_filter(50, verbose=False)

    before = seg.copy()                                  # po filtracji, przed ICA
    n_comp = min(ICA_N_COMPONENTS, len(seg.ch_names) - 2)
    ica = mne.preprocessing.ICA(n_components=n_comp, method="fastica",
                                max_iter="auto", random_state=42, verbose=False)
    ica.fit(seg, verbose=False)

    bad, max_score = set(), 0.0
    for ch in [c for c in EOG_PROXY if c in seg.ch_names]:
        # Próg bezwzględny korelacji (|r|>=0.6) — z-score@3.0 pomijał ~80% mrugań.
        idx, scores = ica.find_bads_eog(seg, ch_name=ch, measure="correlation",
                                        threshold=0.6, verbose=False)
        bad.update(idx)
        if len(scores):
            max_score = max(max_score, float(np.max(np.abs(scores))))
    ica.exclude = sorted(bad)

    after = before.copy()
    ica.apply(after, verbose=False)

    f_ptp_b, f_var_b = ptp_var(before, FRONTAL)
    f_ptp_a, f_var_a = ptp_var(after, FRONTAL)
    p_ptp_b, p_var_b = ptp_var(before, POSTERIOR)
    p_ptp_a, p_var_a = ptp_var(after, POSTERIOR)

    return dict(
        n_excluded=len(ica.exclude), max_score=max_score,
        converged=int(ica.n_iter_ < ica.max_iter),
        front_var_red=100 * (1 - f_var_a / f_var_b) if f_var_b else 0.0,
        front_ptp_red=100 * (1 - f_ptp_a / f_ptp_b) if f_ptp_b else 0.0,
        post_var_red=100 * (1 - p_var_a / p_var_b) if p_var_b else 0.0,
    ), before, after, ica


def save_figure(before, after, ica, out_path, title):
    """Rysunek: AF3 przed/po + przebieg odrzuconego źródła + topografia komponentu."""
    exc = ica.exclude[0]
    src = ica.get_sources(before).get_data()[exc]
    t = before.times
    af3_b = before.get_data(picks=["AF3"])[0] * 1e6
    af3_a = after.get_data(picks=["AF3"])[0] * 1e6

    fig = plt.figure(figsize=(12, 4))
    ax1 = fig.add_subplot(1, 3, 1)
    ax1.plot(t, af3_b, lw=0.8, label="przed ICA", color="#888")
    ax1.plot(t, af3_a, lw=0.8, label="po ICA", color="#C44")
    ax1.set_title("AF3 [µV]"); ax1.set_xlabel("czas [s]"); ax1.legend(fontsize=8)

    ax2 = fig.add_subplot(1, 3, 2)
    ax2.plot(t, src, lw=0.8, color="#225")
    ax2.set_title(f"odrzucone źródło IC{exc}"); ax2.set_xlabel("czas [s]")

    ax3 = fig.add_subplot(1, 3, 3)
    ica.plot_components(picks=[exc], axes=ax3, show=False, colorbar=False, title="")
    ax3.set_title(f"topografia IC{exc}")

    fig.suptitle(title, fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path, dpi=130)
    plt.close()


def main():
    ap = argparse.ArgumentParser(description="Diagnostyka wykrywania mrugań ICA (BCI_cortex).")
    ap.add_argument("--bci-root", default="/home/luki/Documents/projects/BCI_cortex")
    ap.add_argument("--n", type=int, default=60)
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.bci_root) / "analiza"))
    import wczytywanie as wcz

    gen = iter_segments(wcz.find_sessions(str(Path(args.bci_root) / "data")), wcz)
    out_dir = PROJECT_ROOT / "results" / "bci_cortex_blink_ica"
    out_dir.mkdir(parents=True, exist_ok=True)

    recs = []
    best = None         # okno z najsilniejszą redukcją czołową (do rysunku)
    none_example = None  # okno bez wykrycia (kontrprzykład)
    for i in range(args.n):
        try:
            subj, ses, task, t0, seg = next(gen)
        except StopIteration:
            break
        m, before, after, ica = run_one(seg)
        m.update(idx=i, subject=subj, session=ses, task=task)
        recs.append(m)
        if m["n_excluded"] >= 1 and (best is None or m["front_var_red"] > best[0]["front_var_red"]):
            best = (m, before, after, ica)
        if m["n_excluded"] == 0 and none_example is None:
            none_example = (subj, ses, task)

    import pandas as pd
    df = pd.DataFrame(recs)
    df.to_csv(out_dir / "blink_ica_diagnostics.csv", index=False)

    det = df["n_excluded"] >= 1
    print(f"\n{'='*64}\nDIAGNOSTYKA WYKRYWANIA MRUGAŃ — N={len(df)} okien (10 s)")
    print(f"Wykryto ≥1 komponent mrugania: {det.sum()}/{len(df)} okien ({100*det.mean():.0f}%)")
    print(f"Śr. liczba odrzuconych komponentów: {df['n_excluded'].mean():.2f}")
    print(f"ICA zbiegło: {df['converged'].sum()}/{len(df)} okien")
    d = df[det]
    if len(d):
        print(f"\nNa oknach z wykrytym mruganiem (N={len(d)}):")
        print(f"  redukcja wariancji CZOŁOWEJ (AF3/AF4): mediana {d['front_var_red'].median():.1f}% "
              f"(im wyżej tym lepiej — tam mruganie)")
        print(f"  redukcja peak-to-peak CZOŁOWEJ:        mediana {d['front_ptp_red'].median():.1f}%")
        print(f"  zmiana wariancji POTYLICZNEJ (O1/O2):  mediana {d['post_var_red'].median():.1f}% "
              f"(powinno być ~0 — tam mrugania nie ma)")
        print(f"  maks. |score| korelacji z EOG-proxy:   mediana {d['max_score'].median():.2f}")
    if none_example:
        print(f"\nPrzykład okna BEZ wykrycia: {none_example}")

    if best is not None:
        m = best[0]
        save_figure(*best[1:], out_dir / "blink_example.png",
                    f"{m['subject']}/{m['session']} ({m['task']}) — "
                    f"redukcja war. czołowej {m['front_var_red']:.0f}%, potyl. {m['post_var_red']:.0f}%")
        print(f"\nRysunek kontrolny (najsilniejsze mruganie): {out_dir/'blink_example.png'}")
    print(f"Zapisano: {out_dir}")


if __name__ == "__main__":
    main()
