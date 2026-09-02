"""Boxplot TAR (Theta/Alpha Ratio) per grupa — ds004504 + dołączony BCI_Cortex (EMOTIV).

Rozszerza wykres z check_classification_types.create_TAR_boxplot_per_group o czwartą grupę:
zdrowych ochotników z projektu BCI_cortex (EMOTIV EPOC X, 14 kan., 128 Hz).

Żeby porównanie było uczciwe, TAR liczony jest dla WSZYSTKICH grup na tych samych
10 kanałach wspólnych dla obu montaży (F3/F4/F7/F8/T7/T8/P7/P8/O1/O2; w ds004504 to
stare nazwy T3/T4/T5/T6). Pasma: theta 4–8 Hz, alfa 8–13 Hz; PSD metodą Welcha
(fmin=1, fmax=40, okno 4 s), uśredniona po kanałach — identycznie jak w oryginale.

CAVEAT METODOLOGICZNY: ds004504 to spoczynek z ZAMKNIĘTYMI oczami (silna alfa), a
BCI_Cortex to zadania poznawcze z OTWARTYMI oczami (alfa słabsza) -> TAR BCI jest
systemowo zawyżony przez protokół, nie przez patologię. To wskaźnik metody/akwizycji,
nie biomarker kliniczny.

TAR BCI: liczony per zadanie (music/math/rest/fluency/imagery) na oczyszczonych sesjach
(analiza.czyszczenie.clean) i uśredniany per osoba po wszystkich zadaniach i sesjach.

Użycie (z katalogu głównego projektu):
    python src/data_analyze/tar_with_bci.py
    python src/data_analyze/tar_with_bci.py --bci-root /sciezka/do/BCI_cortex
"""
import argparse
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mne  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from mne_bids import BIDSPath  # noqa: E402
from scipy.signal import hilbert  # noqa: E402

warnings.filterwarnings("ignore")
mne.set_log_level("ERROR")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ALZ_DERIV = PROJECT_ROOT / "data" / "ds004504" / "derivatives"
RESULTS_DIR = PROJECT_ROOT / "analyze-data"

# Etykiety grup (wszystkie "zdrowe" rozróżniamy źródłem/kalibracją).
LBL_HEALTHY1 = "Zdrowi (bad. nr 1)"                 # ds004504, oczy zamknięte
LBL_BCI_NOCAL = "Zdrowi (zeb. ręcznie, bez kal.)"   # BCI_Cortex, surowe widmo
LBL_BCI_CAL = "Zdrowi (zeb. ręcznie, z kal.)"       # BCI_Cortex, widmo przesunięte -1.5 Hz

FSHIFT_HZ = -1.5  # przesunięcie widma BCI w LEWO (kalibracja do wolniejszych rytmów bad. nr 1)

# Spójna kolorystyka grup (3 pierwsze = jak w check_classification_types).
GROUP_COLORS = {
    "Alzheimer": "#D62728",
    LBL_HEALTHY1: "#2CA02C",
    "FTD": "#1F77B4",
    LBL_BCI_NOCAL: "#FF7F0E",
    LBL_BCI_CAL: "#9467BD",
}
GROUP_ORDER = list(GROUP_COLORS)

# 10 kanałów wspólnych dla montażu 10-20 (ds004504, stare nazwy) i EMOTIV EPOC X.
COMMON_ALZ = ["F3", "F4", "F7", "F8", "T3", "T4", "T5", "T6", "O1", "O2"]
COMMON_BCI = ["F3", "F4", "F7", "F8", "T7", "T8", "P7", "P8", "O1", "O2"]

THETA_BAND = (4.0, 8.0)
ALPHA_BAND = (8.0, 13.0)

ALZ_GROUPS = {  # zakresy ID jak w check_classification_types
    "Alzheimer": range(1, 37),
    LBL_HEALTHY1: range(37, 66),
    "FTD": range(66, 89),
}


def freq_shift_raw(raw, df):
    """Przesuwa całe widmo każdego kanału o df Hz (SSB przez sygnał analityczny Hilberta).

    df<0 = przesunięcie w dół/w lewo (kalibracja do wolniejszych rytmów danych bad. nr 1).
    Re{ x_a(t) · exp(j 2π df t) }, gdzie x_a = sygnał analityczny. Odwzorowane z infer_bci_cortex.py.
    """
    sf = raw.info["sfreq"]

    def _shift(x):
        x = x - np.mean(x)  # usuń DC (Hilbert na stałej -> artefakt)
        t = np.arange(x.shape[-1]) / sf
        return np.real(hilbert(x) * np.exp(2j * np.pi * df * t))

    raw.apply_function(_shift, picks="all", channel_wise=True, verbose="ERROR")


def tar_from_psd(raw, picks):
    """TAR (theta/alfa) z PSD Welcha uśrednionej po `picks`. Skala PSD nieistotna (iloraz)."""
    n_fft = min(int(4 * raw.info["sfreq"]), raw.n_times)
    sp = raw.compute_psd(method="welch", fmin=1.0, fmax=40.0, n_fft=n_fft,
                         picks=picks, verbose="ERROR")
    psd, freqs = sp.get_data(return_freqs=True)
    mean_psd = psd.mean(axis=0)
    theta = mean_psd[(freqs >= THETA_BAND[0]) & (freqs <= THETA_BAND[1])].mean()
    alpha = mean_psd[(freqs >= ALPHA_BAND[0]) & (freqs <= ALPHA_BAND[1])].mean()
    return float(theta / alpha)


def tar_ds004504():
    """TAR per osoba dla 3 grup ds004504, liczony na 10 wspólnych kanałach."""
    rows = []
    for group, ids in ALZ_GROUPS.items():
        for i in ids:
            bp = BIDSPath(subject=str(i).zfill(3), task="eyesclosed",
                          datatype="eeg", root=ALZ_DERIV)
            raw = mne.io.read_raw_eeglab(bp, preload=True, verbose="ERROR")
            picks = [c for c in COMMON_ALZ if c in raw.ch_names]
            rows.append({"Grupa": group, "Osoba": f"sub-{i:03d}",
                         "TAR": tar_from_psd(raw, picks)})
        print(f"  ds004504/{group}: {len(list(ids))} osób")
    return pd.DataFrame(rows)


def tar_bci(bci_root, group_label, fshift=0.0):
    """TAR per osoba dla BCI_Cortex: per zadanie na oczyszczonej sesji, uśrednione per osoba.

    fshift != 0 -> kalibracja: przesunięcie widma o fshift Hz PO clean() (jak w infer_bci_cortex).
    """
    sys.path.insert(0, str(bci_root))
    from analiza.wczytywanie import (find_sessions, load_raw, add_tasks,  # noqa: E402
                                     interval_marker_path, task_intervals, session_label)
    from analiza.czyszczenie import clean  # noqa: E402

    files = find_sessions(str(bci_root / "data"))
    per_subj = {}  # subj -> lista TAR po zadaniach (wszystkie sesje)
    for f in files:
        subj, session = session_label(f)
        raw = load_raw(f)
        raw = add_tasks(raw, interval_marker_path(f))
        intervals = task_intervals(raw)
        raw_clean, _ = clean(raw)
        if fshift:
            freq_shift_raw(raw_clean, fshift)
        picks = [c for c in COMMON_BCI if c in raw_clean.ch_names]
        tars = []
        for label, onset, dur in intervals:
            tmax = min(onset + dur, raw_clean.times[-1])
            if tmax - onset < 4.0:  # za krótkie na okno Welcha 4 s
                continue
            seg = raw_clean.copy().crop(tmin=onset, tmax=tmax)
            tars.append(tar_from_psd(seg, picks))
        per_subj.setdefault(subj, []).extend(tars)
        print(f"  BCI/{subj}/{session} (fshift={fshift:+g}): {len(tars)} zadań, śr. TAR={np.mean(tars):.3f}")

    rows = [{"Grupa": group_label, "Osoba": subj, "TAR": float(np.mean(t))}
            for subj, t in sorted(per_subj.items()) if t]
    return pd.DataFrame(rows)


def plot_boxplot(df, save_path):
    plt.figure(figsize=(13, 6.5))
    sns.set_theme(style="whitegrid")
    order = [g for g in GROUP_ORDER if g in df["Grupa"].unique()]
    ax = sns.boxplot(x="Grupa", y="TAR", data=df, order=order, hue="Grupa",
                     palette=GROUP_COLORS, legend=False, showfliers=False,
                     boxprops={"alpha": 0.6})
    sns.stripplot(x="Grupa", y="TAR", data=df, order=order,
                  color="black", alpha=0.7, jitter=True)
    # Zawijanie długich etykiet (pierwsza spacja przed nawiasem -> nowa linia).
    ax.set_xticklabels([g.replace(" (", "\n(") for g in order], fontsize=10)
    plt.title("Stosunek mocy Theta/Alfa (TAR) w poszczególnych grupach\n"
              "(10 kanałów wspólnych)", fontsize=13)
    plt.ylabel("Wskaźnik TAR", fontsize=14)
    plt.xlabel("Grupa", fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"\nZapisano: {save_path}")


def main():
    ap = argparse.ArgumentParser(description="Boxplot TAR ds004504 + BCI_Cortex.")
    ap.add_argument("--bci-root", default="/home/luki/Documents/projects/BCI_cortex")
    ap.add_argument("--out", default=str(RESULTS_DIR / "boxplot_TAR_group_with_bci.svg"))
    args = ap.parse_args()

    bci_root = Path(args.bci_root)
    print("Liczę TAR ds004504 (10 wspólnych kanałów)...")
    df_alz = tar_ds004504()
    print(f"\nLiczę TAR BCI_Cortex BEZ kalibracji -> '{LBL_BCI_NOCAL}'...")
    df_bci_nocal = tar_bci(bci_root, LBL_BCI_NOCAL, fshift=0.0)
    print(f"\nLiczę TAR BCI_Cortex Z kalibracją {FSHIFT_HZ:+g} Hz -> '{LBL_BCI_CAL}'...")
    df_bci_cal = tar_bci(bci_root, LBL_BCI_CAL, fshift=FSHIFT_HZ)
    df = pd.concat([df_alz, df_bci_nocal, df_bci_cal], ignore_index=True)

    print("\nPodsumowanie TAR (mediana / średnia / N):")
    summ = df.groupby("Grupa")["TAR"].agg(["count", "mean", "median", "std"]).reindex(GROUP_ORDER)
    print(summ.round(3).to_string())

    df.to_csv(RESULTS_DIR / "tar_with_bci.csv", index=False)
    plot_boxplot(df, args.out)


if __name__ == "__main__":
    main()
