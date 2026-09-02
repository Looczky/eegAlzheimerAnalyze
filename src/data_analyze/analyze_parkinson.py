"""Analiza danych Parkinsona (ds004584).

Analogiczna do src/data_analyze/check_classification_types.py (Alzheimer), ale:
  - sterowana przez participants.tsv (grupy PD / Control),
  - dane surowe -> lekkie czyszczenie (notch 60 Hz + bandpass 1-45 Hz + ref. uśredniona),
  - wyniki zapisywane do analyze-data/parkinson/ (osobno od Alzheimera).

Wykresy: demografia (wiek/płeć), PSD per grupa, PSD per kanał, boxplot TAR,
względna moc pasm.

Uruchomienie:
    uv run python src/data_analyze/analyze_parkinson.py            # pełny przebieg (149 osób)
    uv run python src/data_analyze/analyze_parkinson.py --limit 5  # szybki test: 5 osób na grupę
"""

import os
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import mne
import matplotlib.pyplot as plt
import seaborn as sns

DATA_ROOT = Path('data/ds004584')
META_PATH = DATA_ROOT / 'participants.tsv'
RESULTS_DIR = Path('analyze-data/parkinson')

# Spójna kolorystyka grup (jak w analizie Alzheimera: chorzy = czerwony, zdrowi = zielony)
GROUP_COLORS = {
    'PD': '#D62728',
    'Control': '#2CA02C',
}
GROUP_ORDER = ['PD', 'Control']

# Pasma EEG (Hz)
BANDS = {
    'delta': (1, 4),
    'theta': (4, 8),
    'alpha': (8, 13),
    'beta': (13, 30),
    'gamma': (30, 45),
}

# Parametry estymacji PSD (Welch) — jak we wzorcu Alzheimera
PSD_FMIN, PSD_FMAX = 1, 45
ZOOM_BAND = (3, 14)  # zbliżenie na theta/alfa


# --------------------------------------------------------------------------- #
# Wczytywanie danych
# --------------------------------------------------------------------------- #
def remove_ocular_ica(raw, n_components: int = 40, eog_chs=('Fp1', 'Fp2'),
                      threshold: float = 3.0, seed: int = 42):
    """Usuwa artefakty oczne (mruganie/ruch oczu) metodą ICA — in-place.

    Surowe dane Parkinsona mają mruganie skoncentrowane w kanałach czołowych
    Fp1/Fp2, co zawyża moc w paśmie delta ~10x (pik ~250 µV^2/Hz). To odpowiednik
    czyszczenia ICA zastosowanego w derivatives/ zbioru Alzheimera, dzięki czemu
    skale obu zbiorów stają się porównywalne.

    ICA dopasowane jest na danych po filtracji; odrzucane są komponenty
    skorelowane z Fp1/Fp2 (proxy EOG — zbiór nie ma osobnych elektrod EOG).
    Potrzeba ~40 komponentów: przy mniejszej liczbie silny artefakt rozmywa się
    na wiele komponentów i bywa niewykrywalny (np. sub-105). Walidacja na próbce
    pokazała spadek delty do ~6–20 µV^2/Hz przy zachowanych pasmach alfa/beta.

    Gdyby ICA się nie powiodło dla pojedynczej osoby, dane zostają bez zmian
    (analiza nie jest przerywana).
    """
    eog_present = [ch for ch in eog_chs if ch in raw.ch_names]
    if not eog_present:
        return raw
    try:
        n_comp = min(n_components, len(raw.ch_names) - 2)  # < rank (avg-ref: -1)
        ica = mne.preprocessing.ICA(n_components=n_comp, method='fastica',
                                    max_iter='auto', random_state=seed)
        ica.fit(raw)
        bad = set()
        for ch in eog_present:
            idx, _ = ica.find_bads_eog(raw, ch_name=ch, threshold=threshold,
                                       verbose=False)
            bad.update(idx)
        ica.exclude = sorted(bad)
        ica.apply(raw, verbose=False)
    except Exception as exc:  # zabezpieczenie: jedna trudna osoba nie psuje całości
        print(f'  [ICA pominięte: {exc}]', flush=True)
    return raw


def load_subject(participant_id: str, apply_ica: bool = True):
    """Wczytuje surowe EEG jednej osoby i stosuje lekkie czyszczenie.

    Domyślnie usuwa też artefakty oczne (ICA, patrz remove_ocular_ica), aby skala
    mocy była porównywalna z oczyszczonym zbiorem Alzheimera.
    """
    set_path = DATA_ROOT / participant_id / 'eeg' / f'{participant_id}_task-Rest_eeg.set'
    raw = mne.io.read_raw_eeglab(set_path, preload=True, verbose=False)
    raw.pick_types(eeg=True)
    raw.notch_filter(60, verbose=False)
    raw.filter(PSD_FMIN, PSD_FMAX, verbose=False)
    raw.set_eeg_reference('average', verbose=False)
    if apply_ica:
        remove_ocular_ica(raw)
    return raw


def compute_all(df_meta: pd.DataFrame, apply_ica: bool = True):
    """Jeden przebieg po danych: liczy PSD (Welch) dla każdej osoby.

    Liczba kanałów różni się między osobami (60–66: dodatkowe elektrody I1/I2/Iz,
    PO3/PO4/FT9 oraz kanały nie-EEG Resp/X/Y/Z), więc po wczytaniu wszystkich osób
    wyrównujemy widma do wspólnego zestawu kanałów (część wspólna, w kolejności
    z pierwszej osoby). To odrzuca kanały nie-EEG i niespójne elektrody.

    Zwraca listę rekordów {participant, group, psd[ch x freq]}, wspólną oś freqs
    oraz wspólne nazwy kanałów. Wynik jest cache'owany i wykorzystywany przez
    wszystkie wykresy widmowe (PSD, TAR, względna moc pasm).
    """
    records = []
    freqs = None

    for n, row in enumerate(df_meta.itertuples(index=False), start=1):
        pid = row.participant_id
        print(f'[{n}/{len(df_meta)}] {pid} ({row.GROUP}) ...', flush=True)
        raw = load_subject(pid, apply_ica=apply_ica)

        spectrum = raw.compute_psd(
            method='welch',
            fmin=PSD_FMIN,
            fmax=PSD_FMAX,
            n_fft=int(4 * raw.info['sfreq']),
            verbose=False,
        )
        psd, f = spectrum.get_data(return_freqs=True)
        psd = (10 ** 12) * psd  # V^2/Hz -> µV^2/Hz
        freqs = f

        records.append({'participant': pid, 'group': row.GROUP, 'psd': psd,
                        'ch_names': list(raw.info['ch_names'])})

    # Wspólny zestaw kanałów obecnych u wszystkich osób (kolejność z 1. osoby)
    common_ch = [ch for ch in records[0]['ch_names']
                 if all(ch in r['ch_names'] for r in records)]
    print(f'Wspólny zestaw kanałów: {len(common_ch)} '
          f'(z zakresu {min(len(r["ch_names"]) for r in records)}–'
          f'{max(len(r["ch_names"]) for r in records)})')

    # Wyrównanie każdej osoby do wspólnego zestawu
    for r in records:
        idx = [r['ch_names'].index(ch) for ch in common_ch]
        r['psd'] = r['psd'][idx]

    return records, freqs, common_ch


# --------------------------------------------------------------------------- #
# Pomocnicze (pasma)
# --------------------------------------------------------------------------- #
def band_power(mean_psd_per_freq: np.ndarray, freqs: np.ndarray, band) -> float:
    """Średnia moc w paśmie (na uśrednionym po kanałach widmie)."""
    idx = np.where((freqs >= band[0]) & (freqs <= band[1]))[0]
    return float(np.mean(mean_psd_per_freq[idx]))


def group_avg_psd(records, group: str) -> np.ndarray:
    """Uśrednione po osobach widmo grupy, kształt (kanały, częstotliwości)."""
    arrs = [r['psd'] for r in records if r['group'] == group]
    return np.mean(np.array(arrs), axis=0)


# --------------------------------------------------------------------------- #
# 1. Demografia (participants.tsv)
# --------------------------------------------------------------------------- #
def analyze_demographics(df_meta: pd.DataFrame, save_dir: Path):
    lines = []
    lines.append('=== ds004584 (Parkinson) — podsumowanie participants.tsv ===')
    lines.append('Kodowanie TYPE: 1 = PD (Parkinson), 0 = Control (zdrowi)')
    lines.append('')

    # Liczność grup
    lines.append('Liczność grup:')
    for g in GROUP_ORDER:
        lines.append(f'  {g}: {int((df_meta["GROUP"] == g).sum())}')
    lines.append(f'  RAZEM: {len(df_meta)}')
    lines.append('')

    # Średni wiek per grupa i ogółem
    lines.append('Średni wiek (lata):')
    for g in GROUP_ORDER:
        ages = df_meta.loc[df_meta['GROUP'] == g, 'AGE']
        lines.append(f'  {g}: {ages.mean():.1f} ± {ages.std():.1f} '
                     f'(min {ages.min():.0f}, max {ages.max():.0f})')
    lines.append(f'  OGÓŁEM: {df_meta["AGE"].mean():.1f} ± {df_meta["AGE"].std():.1f}')
    lines.append('')

    # Rozkład płci per grupa
    lines.append('Rozkład płci:')
    gender_tab = df_meta.groupby('GROUP')['GENDER'].value_counts().unstack(fill_value=0)
    lines.append(gender_tab.to_string())

    summary = '\n'.join(lines)
    print(summary)
    (save_dir / 'summary.txt').write_text(summary + '\n', encoding='utf-8')

    # Wykres: wiek per grupa (boxplot + stripplot)
    plt.figure(figsize=(8, 5))
    sns.set_theme(style='whitegrid')
    sns.boxplot(x='GROUP', y='AGE', data=df_meta, order=GROUP_ORDER, hue='GROUP',
                palette=GROUP_COLORS, legend=False, showfliers=False,
                boxprops={'alpha': 0.6})
    sns.stripplot(x='GROUP', y='AGE', data=df_meta, order=GROUP_ORDER,
                  color='black', alpha=0.6, jitter=True)
    plt.title('Rozkład wieku w grupach (PD vs Control)')
    plt.xlabel('Grupa')
    plt.ylabel('Wiek (lata)')
    plt.tight_layout()
    plt.savefig(save_dir / 'age_by_group.svg')
    plt.close()

    # Wykres: rozkład płci per grupa
    plt.figure(figsize=(8, 5))
    sns.countplot(x='GROUP', hue='GENDER', data=df_meta, order=GROUP_ORDER)
    plt.title('Rozkład płci w grupach')
    plt.xlabel('Grupa')
    plt.ylabel('Liczba osób')
    plt.legend(title='Płeć')
    plt.tight_layout()
    plt.savefig(save_dir / 'gender_by_group.svg')
    plt.close()


# --------------------------------------------------------------------------- #
# 2. PSD per grupa
# --------------------------------------------------------------------------- #
def plot_group_psd(records, freqs, save_dir: Path, ylim=None,
                   fname='group_psd_combined.svg'):
    """Średnie widmo PSD per grupa (pełne pasmo + zbliżenie theta/alfa).

    ylim: opcjonalny (dolny, górny) limit osi Y wspólny dla obu paneli. Bez
    niego górny panel autoskaluje się do piku w delcie (~250 µV^2/Hz, w dużej
    mierze artefakty surowych danych); z limitem (np. 0–32) skala staje się
    porównywalna z oczyszczonym zbiorem Alzheimera.
    """
    group_psd = {g: group_avg_psd(records, g) for g in GROUP_ORDER}
    zoom = (freqs >= ZOOM_BAND[0]) & (freqs <= ZOOM_BAND[1])

    fig, (ax_all, ax_band) = plt.subplots(2, 1, figsize=(8.27, 6))

    title_suffix = f' (oś Y ≤ {ylim[1]:g})' if ylim else ''

    # Górny panel: pełne pasmo
    for g in GROUP_ORDER:
        mean_psd = np.mean(group_psd[g], axis=0)
        ax_all.plot(freqs, mean_psd, '-', linewidth=2,
                    color=GROUP_COLORS[g], label=g)
    ax_all.set_xlabel('Częstotliwość (Hz)')
    ax_all.set_ylabel('Gęstość mocy widmowej ($\\frac{\\mu V^2}{Hz}$)')
    ax_all.set_title('Średnia gęstość mocy widmowej między grupami' + title_suffix)
    ax_all.grid(alpha=0.3)
    ax_all.legend()

    # Dolny panel: zbliżenie theta/alfa
    for g in GROUP_ORDER:
        mean_psd = np.mean(group_psd[g], axis=0)
        ax_band.plot(freqs[zoom], mean_psd[zoom], '-o', linewidth=1.2,
                     markersize=5, color=GROUP_COLORS[g], label=g)
    ax_band.set_xlabel('Częstotliwość (Hz)')
    ax_band.set_ylabel('Gęstość mocy widmowej ($\\frac{\\mu V^2}{Hz}$)')
    ax_band.set_title('Zbliżenie na pasma theta oraz alfa' + title_suffix)
    ax_band.grid(alpha=0.3)
    ax_band.legend()

    if ylim is not None:
        ax_all.set_ylim(*ylim)
        ax_band.set_ylim(*ylim)

    plt.tight_layout()
    plt.savefig(save_dir / fname, format='svg', bbox_inches='tight')
    plt.close()


# --------------------------------------------------------------------------- #
# 3. PSD per kanał (osobny panel na grupę)
# --------------------------------------------------------------------------- #
def plot_channel_psd(records, freqs, ch_names, save_dir: Path):
    zoom = (freqs >= ZOOM_BAND[0]) & (freqs <= ZOOM_BAND[1])
    fig, axes = plt.subplots(len(GROUP_ORDER), 1, figsize=(8, 9),
                             sharex=True, sharey=True)

    for ax, g in zip(axes, GROUP_ORDER):
        avg_psd = group_avg_psd(records, g)
        for ch_idx in range(avg_psd.shape[0]):
            ax.plot(freqs[zoom], avg_psd[ch_idx, zoom], '-',
                    label=ch_names[ch_idx], alpha=0.7, linewidth=0.8)
        ax.set_title(f'Grupa: {g}')
        ax.set_ylabel('PSD ($\\frac{\\mu V^2}{Hz}$)')
        ax.grid(alpha=0.3)

    axes[-1].set_xlabel('Częstotliwość (Hz)')
    fig.suptitle('Średnia gęstość mocy widmowej w kanałach (theta/alfa) między grupami',
                 fontsize=13)
    plt.tight_layout()
    plt.savefig(save_dir / 'channel_psd_groups.svg', format='svg', bbox_inches='tight')
    plt.close()


# --------------------------------------------------------------------------- #
# 4. Boxplot TAR (Theta/Alpha Ratio)
# --------------------------------------------------------------------------- #
def plot_tar_boxplot(records, freqs, save_dir: Path):
    rows = []
    for r in records:
        mean_psd = np.mean(r['psd'], axis=0)  # uśrednienie po kanałach
        theta = band_power(mean_psd, freqs, BANDS['theta'])
        alpha = band_power(mean_psd, freqs, BANDS['alpha'])
        rows.append({'Grupa': r['group'], 'TAR': theta / alpha})
    df_tar = pd.DataFrame(rows)

    plt.figure(figsize=(8, 6))
    sns.set_theme(style='whitegrid')
    sns.boxplot(x='Grupa', y='TAR', data=df_tar, order=GROUP_ORDER, hue='Grupa',
                palette=GROUP_COLORS, legend=False, showfliers=False,
                boxprops={'alpha': 0.6})
    sns.stripplot(x='Grupa', y='TAR', data=df_tar, order=GROUP_ORDER,
                  color='black', alpha=0.7, jitter=True)
    plt.title('Stosunek mocy Theta/Alfa (TAR) w grupach', fontsize=14)
    plt.ylabel('Wskaźnik TAR', fontsize=13)
    plt.xlabel('Grupa', fontsize=13)
    plt.tight_layout()
    plt.savefig(save_dir / 'boxplot_TAR_group.svg')
    plt.close()


# --------------------------------------------------------------------------- #
# 5. Względna moc pasm (słupki)
# --------------------------------------------------------------------------- #
def plot_relative_band_power(records, freqs, save_dir: Path):
    rows = []
    for r in records:
        mean_psd = np.mean(r['psd'], axis=0)
        powers = {b: band_power(mean_psd, freqs, rng) for b, rng in BANDS.items()}
        total = sum(powers.values())
        for b in BANDS:
            rows.append({'Grupa': r['group'], 'Pasmo': b,
                         'Względna moc': powers[b] / total})
    df_bp = pd.DataFrame(rows)

    plt.figure(figsize=(9, 5.5))
    sns.set_theme(style='whitegrid')
    sns.barplot(x='Pasmo', y='Względna moc', hue='Grupa', data=df_bp,
                order=list(BANDS.keys()), hue_order=GROUP_ORDER,
                palette=GROUP_COLORS, errorbar='sd')
    plt.title('Względna moc pasm EEG w grupach (PD vs Control)')
    plt.xlabel('Pasmo')
    plt.ylabel('Względna moc (udział w całości)')
    plt.legend(title='Grupa')
    plt.tight_layout()
    plt.savefig(save_dir / 'relative_band_power.svg')
    plt.close()


# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser(description='Analiza EEG Parkinsona (ds004584)')
    parser.add_argument('--limit', type=int, default=None,
                        help='Maksymalna liczba osób na grupę (do szybkiego testu).')
    parser.add_argument('--no-ica', action='store_true',
                        help='Wyłącz usuwanie artefaktów ocznych metodą ICA.')
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)

    df_meta = pd.read_csv(META_PATH, sep='\t')
    # Liczby na potrzeby wykresów/statystyk
    for col in ('AGE', 'MOCA', 'UPDRS'):
        if col in df_meta.columns:
            df_meta[col] = pd.to_numeric(df_meta[col], errors='coerce')

    if args.limit is not None:
        df_meta = (df_meta.groupby('GROUP', group_keys=False)
                   .head(args.limit).reset_index(drop=True))
        print(f'[tryb testowy] ograniczono do {args.limit} osób na grupę '
              f'-> łącznie {len(df_meta)}')

    # 1. Demografia
    analyze_demographics(df_meta, RESULTS_DIR)

    # Wczytanie EEG + PSD (jeden przebieg)
    print(f'Usuwanie artefaktów ocznych (ICA): {"WYŁĄCZONE" if args.no_ica else "włączone"}')
    records, freqs, ch_names = compute_all(df_meta, apply_ica=not args.no_ica)

    # 2-5. Wykresy widmowe
    plot_group_psd(records, freqs, RESULTS_DIR)
    # Wersja z osią Y obciętą do 32 µV^2/Hz — porównywalna skalą ze zdrowymi
    # z oczyszczonego zbioru Alzheimera (bez dominującego piku w delcie)
    plot_group_psd(records, freqs, RESULTS_DIR, ylim=(0, 32),
                   fname='group_psd_combined_ylim32.svg')
    plot_channel_psd(records, freqs, ch_names, RESULTS_DIR)
    plot_tar_boxplot(records, freqs, RESULTS_DIR)
    plot_relative_band_power(records, freqs, RESULTS_DIR)

    print(f'\nGotowe. Wyniki zapisano w: {RESULTS_DIR}/')


if __name__ == '__main__':
    main()
