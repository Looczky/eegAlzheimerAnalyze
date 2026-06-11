"""Zharmonizowane porównanie ds004504 (Alzheimer) + ds003490 (Parkinson), eyes-closed.

Cel: doprowadzić oba zbiory do JEDNEGO, identycznego pipeline'u liczonego od SUROWYCH
danych, żeby wartości (TAR, PSD, moc pasm) były porównywalne i dało się je łączyć.

Dlaczego od surowych: gotowe `derivatives` Alzheimera przeszły ASR+ICA i re-referencję
do A1-A2, a ds003490 nie — to czyni je nieporównywalnymi. Surowe Alzheimera mają tylko
19 kanałów 10-20 i NIE zawierają A1/A2, więc wspólna, odtwarzalna referencja to
uśredniona z 19 kanałów.

Identyczny pipeline (na obu, od surowych):
  - wybór 19 kanałów 10-20 (ds004504 ma stare nazwy T3/T4/T5/T6 -> T7/T8/P7/P8),
  - montaż standard_1020,
  - filtr 0.5-45 Hz,
  - referencja uśredniona z 19 kanałów.
ds003490: dodatkowo wycięcie bloku EYES CLOSED z triggerów events.tsv (ds004504 jest
w całości eyes-closed). Bez ASR — lekkie, identyczne czyszczenie (ASR = opcjonalny upgrade).

Grupy: AD, FTD, CN (zdrowi Alz) | PD (OFF), CTL (zdrowi Park).
Kluczowy test: czy po harmonizacji CN ≈ CTL (dwie grupy zdrowe) w TAR.

Uruchomienie:
    uv run python src/data_analyze/analyze_combined.py
    uv run python src/data_analyze/analyze_combined.py --limit 6   # szybki test
"""

import os
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import mne
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import kruskal, mannwhitneyu

mne.set_log_level('ERROR')

ALZ_ROOT = Path('data/ds004504')
PARK_ROOT = Path('data/ds003490')
RESULTS_DIR = Path('analyze-data/combined')

# Kanonalne 19 kanałów 10-20 (nowoczesne nazwy)
CANON19 = ['Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2',
           'F7', 'F8', 'T7', 'T8', 'P7', 'P8', 'Fz', 'Cz', 'Pz']
RENAME_ALZ = {'T3': 'T7', 'T4': 'T8', 'T5': 'P7', 'T6': 'P8'}  # stare -> nowe
NON_EEG = {'VEOG', 'X', 'Y', 'Z'}

FILTER = (0.5, 45)
PSD_FMIN, PSD_FMAX = 1, 45
ZOOM_BAND = (3, 14)

BANDS = {'delta': (1, 4), 'theta': (4, 8), 'alpha': (8, 13),
         'beta': (13, 30), 'gamma': (30, 45)}

# ZDR_z1 = zdrowi ze zbioru Alzheimera (ds004504, dawniej CN)
# ZDR_z2 = zdrowi ze zbioru Parkinsona (ds003490, dawniej CTL)
GROUP_ORDER = ['AD', 'FTD', 'ZDR_z1', 'PD', 'ZDR_z2']
GROUP_COLORS = {
    'AD': '#D62728',      # Alzheimer
    'FTD': '#1F77B4',
    'ZDR_z1': '#2CA02C',  # zdrowi (zbiór Alzheimera)
    'PD': '#FF7F0E',      # Parkinson
    'ZDR_z2': '#9467BD',  # zdrowi (zbiór Parkinsona)
}
ALZ_GROUP_MAP = {'A': 'AD', 'F': 'FTD', 'C': 'ZDR_z1'}
HEALTHY = ('ZDR_z1', 'ZDR_z2')


# --------------------------------------------------------------------------- #
def finalize(raw):
    """Wspólny finisz: 19 kanałów -> montaż -> referencja uśredniona."""
    raw.pick(CANON19)                                  # wybór + kolejność
    raw.set_montage('standard_1020', match_case=False, on_missing='ignore')
    raw.set_eeg_reference('average', verbose=False)
    return raw


def load_alz(participant_id):
    p = ALZ_ROOT / participant_id / 'eeg' / f'{participant_id}_task-eyesclosed_eeg.set'
    raw = mne.io.read_raw_eeglab(p, preload=True, verbose=False)
    raw.rename_channels({k: v for k, v in RENAME_ALZ.items() if k in raw.ch_names})
    raw.filter(*FILTER, verbose=False)
    return finalize(raw)


def load_park(participant_id, session):
    base = PARK_ROOT / participant_id / session / 'eeg' / f'{participant_id}_{session}_task-Rest'
    raw = mne.io.read_raw_eeglab(f'{base}_eeg.set', preload=True, verbose=False)
    raw.drop_channels([c for c in NON_EEG if c in raw.ch_names])
    raw.filter(*FILTER, verbose=False)
    # wytnij blok EYES CLOSED
    ev = pd.read_csv(f'{base}_events.tsv', sep='\t')
    on = ev.loc[ev['trial_type'].astype(str).str.contains('Eyes Closed', na=False), 'onset'].astype(float)
    raw.crop(tmin=float(on.min()), tmax=min(float(on.max()), raw.times[-1]))
    return finalize(raw)


# --------------------------------------------------------------------------- #
def welch_psd(raw):
    sp = raw.compute_psd(method='welch', fmin=PSD_FMIN, fmax=PSD_FMAX,
                         n_fft=int(4 * raw.info['sfreq']), verbose=False)
    psd, freqs = sp.get_data(return_freqs=True)
    return (10 ** 12) * psd, freqs


def band_power(mean_psd, freqs, band):
    idx = np.where((freqs >= band[0]) & (freqs <= band[1]))[0]
    return float(np.mean(mean_psd[idx]))


def compute_records(alz_meta, park_meta, limit=None):
    """Zharmonizowany przebieg po obu zbiorach. Zwraca records + freqs."""
    records, freqs = [], None

    # --- Alzheimer: AD / FTD / CN (całość eyes-closed) ---
    alz_meta = alz_meta.copy()
    alz_meta['grp'] = alz_meta['Group'].map(ALZ_GROUP_MAP)
    if limit is not None:
        alz_meta = alz_meta.groupby('grp', group_keys=False).head(limit)
    for row in alz_meta.itertuples(index=False):
        print(f'  [ALZ] {row.participant_id} ({row.grp}) ...', flush=True)
        psd, freqs = welch_psd(load_alz(row.participant_id))
        records.append({'group': row.grp, 'dataset': 'ds004504', 'psd': psd})

    # --- Parkinson: PD (sesja OFF) + CTL (ses-01) ---
    pk = park_meta.copy()
    if limit is not None:
        pk = pk.groupby('Group', group_keys=False).head(limit)
    for row in pk.itertuples(index=False):
        if row.Group == 'CTL':
            sess = [('ses-01', 'n/a')]
        else:  # PD: tylko sesja OFF
            sess = [('ses-01', row.sess1_Med), ('ses-02', row.sess2_Med)]
            sess = [(s, m) for s, m in sess if str(m) == 'OFF']
        for ses, _ in sess:
            grp = 'ZDR_z2' if row.Group == 'CTL' else 'PD'
            print(f'  [PARK] {row.participant_id} {ses} ({grp}) ...', flush=True)
            psd, freqs = welch_psd(load_park(row.participant_id, ses))
            records.append({'group': grp, 'dataset': 'ds003490', 'psd': psd})

    return records, freqs


# --------------------------------------------------------------------------- #
def plot_tar(records, freqs, save_dir):
    rows = []
    for r in records:
        mp = r['psd'].mean(axis=0)
        rows.append({'Grupa': r['group'],
                     'TAR': band_power(mp, freqs, BANDS['theta']) / band_power(mp, freqs, BANDS['alpha'])})
    df = pd.DataFrame(rows)

    plt.figure(figsize=(10, 6))
    sns.set_theme(style='whitegrid')
    sns.boxplot(x='Grupa', y='TAR', data=df, order=GROUP_ORDER, hue='Grupa',
                palette=GROUP_COLORS, legend=False, showfliers=False, boxprops={'alpha': 0.6})
    sns.stripplot(x='Grupa', y='TAR', data=df, order=GROUP_ORDER, color='black', alpha=0.6, jitter=True)
    plt.title('TAR (theta/alfa) — zharmonizowany pipeline, eyes-closed', fontsize=14)
    plt.ylabel('Wskaźnik TAR')
    plt.xlabel('')
    plt.tight_layout()
    plt.savefig(save_dir / 'tar_all_groups.svg')
    plt.close()
    return df


def plot_group_psd(records, freqs, save_dir):
    """ZNORMALIZOWANE PSD: każde nagranie (uśrednione po kanałach) dzielone przez swoją
    całkowitą moc (suma po pasmie), potem średnia per grupa. Dzięki temu porównanie
    między badaniami nie zależy od różnicy skali amplitud (~2,5×) i jest uczciwe."""
    zmask = (freqs >= ZOOM_BAND[0]) & (freqs <= ZOOM_BAND[1])
    fig, (ax_all, ax_z) = plt.subplots(2, 1, figsize=(8.27, 6))
    for g in GROUP_ORDER:
        recs = [r for r in records if r['group'] == g]
        if not recs:
            continue
        # względna gęstość widmowa per nagranie (integruje się do 1), potem średnia
        norm = [(r['psd'].mean(axis=0) / r['psd'].mean(axis=0).sum()) for r in recs]
        m = np.mean(norm, axis=0)
        ax_all.plot(freqs, m, '-', lw=2, color=GROUP_COLORS[g], label=f'{g} (n={len(recs)})')
        ax_z.plot(freqs[zmask], m[zmask], '-o', ms=4, lw=1.2, color=GROUP_COLORS[g], label=g)
    for ax in (ax_all, ax_z):
        ax.set_xlabel('Częstotliwość (Hz)')
        ax.set_ylabel('Względna gęstość widmowa')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    ax_all.set_title('Znormalizowane PSD wszystkich grup (cross-study, eyes-closed)')
    ax_z.set_title('Zbliżenie theta/alfa')
    plt.tight_layout()
    plt.savefig(save_dir / 'psd_all_groups.svg', format='svg', bbox_inches='tight')
    plt.close()


YLABEL = {True: 'Względna moc (udział)', False: 'Moc bezwzględna ($\\mu V^2/Hz$)'}


def band_df(records, freqs, normalize=True):
    """Długa tabela mocy pasm per nagranie. normalize=True -> względna (udział),
    False -> bezwzględna (µV²/Hz, średnia w paśmie)."""
    col = 'Moc'
    rows = []
    for i, r in enumerate(records):
        mp = r['psd'].mean(axis=0)
        powers = {b: band_power(mp, freqs, rng) for b, rng in BANDS.items()}
        tot = sum(powers.values())
        for b in BANDS:
            val = powers[b] / tot if normalize else powers[b]
            rows.append({'rec': i, 'Grupa': r['group'], 'Pasmo': b, col: val})
    return pd.DataFrame(rows)


def plot_relative_bands(records, freqs, save_dir):
    df = band_df(records, freqs, normalize=True)
    plt.figure(figsize=(11, 5.5))
    sns.set_theme(style='whitegrid')
    sns.barplot(x='Pasmo', y='Moc', hue='Grupa', data=df,
                order=list(BANDS.keys()), hue_order=GROUP_ORDER,
                palette=GROUP_COLORS, errorbar='sd')
    plt.title('Względna moc pasm — zharmonizowany pipeline, eyes-closed')
    plt.ylabel(YLABEL[True])
    plt.legend(title='Grupa', ncol=5)
    plt.tight_layout()
    plt.savefig(save_dir / 'relative_band_power_all.svg')
    plt.close()


def plot_bands_boxplots(records, freqs, save_dir, normalize=True):
    """Boxploty mocy każdego pasma osobno (rozkłady 5 grup).
    normalize=True -> względna (porównywalna między zbiorami),
    normalize=False -> bezwzględna µV²/Hz (widać różnicę skali amplitud między zbiorami)."""
    df = band_df(records, freqs, normalize=normalize)
    fig, axes = plt.subplots(1, len(BANDS), figsize=(17, 4.6))
    sns.set_theme(style='whitegrid')
    for ax, band in zip(axes, BANDS):
        sub = df[df['Pasmo'] == band]
        sns.boxplot(x='Grupa', y='Moc', data=sub, order=GROUP_ORDER, hue='Grupa',
                    palette=GROUP_COLORS, legend=False, showfliers=False,
                    boxprops={'alpha': 0.6}, ax=ax)
        sns.stripplot(x='Grupa', y='Moc', data=sub, order=GROUP_ORDER,
                      color='black', alpha=0.45, jitter=True, size=3, ax=ax)
        ax.set_title(band)
        ax.set_xlabel('')
        ax.set_ylabel(YLABEL[normalize] if ax is axes[0] else '')
        ax.tick_params(axis='x', labelrotation=45)
    kind = 'znormalizowane (względna moc)' if normalize else 'BEZ normalizacji (µV²/Hz)'
    fig.suptitle(f'Moc pasm per grupa — {kind}, eyes-closed', fontsize=14)
    plt.tight_layout()
    fname = 'bands_normalized_boxplots.svg' if normalize else 'bands_absolute_boxplots.svg'
    plt.savefig(save_dir / fname, bbox_inches='tight')
    plt.close()
    return df


def band_stats(df_rel, save_dir):
    """Testy nieparametryczne na względnej mocy pasm. Kruskal-Wallis (5 grup) +
    wybrane pary: ZDR_z1 vs ZDR_z2 (czy zdrowi zbliżeni), AD/FTD vs ZDR_z1, PD vs ZDR_z2."""
    pairs = [('ZDR_z1', 'ZDR_z2'), ('AD', 'ZDR_z1'), ('FTD', 'ZDR_z1'), ('PD', 'ZDR_z2')]
    lines = ['=== Statystyki względnej mocy pasm (zharmonizowane, eyes-closed) ===',
             'Kruskal-Wallis: różnica między 5 grupami. Mann-Whitney U: pary.', '']
    for band in BANDS:
        sub = df_rel[df_rel['Pasmo'] == band]
        groups = [sub.loc[sub['Grupa'] == g, 'Moc'].values for g in GROUP_ORDER]
        groups = [g for g in groups if len(g)]
        H, p = kruskal(*groups)
        lines.append(f'[{band}]  Kruskal-Wallis H={H:.2f}, p={p:.2e}'
                     + ('  *' if p < 0.05 else ''))
        for a, b in pairs:
            xa = sub.loc[sub['Grupa'] == a, 'Moc'].values
            xb = sub.loc[sub['Grupa'] == b, 'Moc'].values
            if len(xa) and len(xb):
                _, pp = mannwhitneyu(xa, xb, alternative='two-sided')
                star = ' *' if pp < 0.05 else ''
                lines.append(f'      {a} vs {b}: med {np.median(xa):.3f} vs {np.median(xb):.3f}'
                             f' | p={pp:.2e}{star}')
        lines.append('')
    txt = '\n'.join(lines)
    print('\n' + txt)
    (save_dir / 'band_stats.txt').write_text(txt + '\n', encoding='utf-8')


# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int, default=None, help='Maks. osób na grupę (test).')
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    alz_meta = pd.read_csv(ALZ_ROOT / 'participants.tsv', sep='\t')
    park_meta = pd.read_csv(PARK_ROOT / 'participants.tsv', sep='\t')

    records, freqs = compute_records(alz_meta, park_meta, limit=args.limit)

    df_tar = plot_tar(records, freqs, RESULTS_DIR)
    plot_group_psd(records, freqs, RESULTS_DIR)
    plot_relative_bands(records, freqs, RESULTS_DIR)
    df_rel = plot_bands_boxplots(records, freqs, RESULTS_DIR, normalize=True)   # cross-study = tylko znormalizowane
    band_stats(df_rel, RESULTS_DIR)

    # Podsumowanie tekstowe — szczególnie zdrowi ZDR_z2 vs ZDR_z1
    lines = ['=== Zharmonizowane TAR (theta/alfa), eyes-closed, 19 ch, avg-ref ===', '']
    for g in GROUP_ORDER:
        s = df_tar.loc[df_tar['Grupa'] == g, 'TAR']
        if len(s):
            lines.append(f'  {g:7s}: mediana {s.median():.2f} | średnia {s.mean():.2f} ± {s.std():.2f} (n={len(s)})')
    lines += ['', 'Kluczowy test porównywalności: dwie grupy zdrowe powinny być teraz zbliżone.']
    z1 = df_tar.loc[df_tar['Grupa'] == 'ZDR_z1', 'TAR']  # Alzheimer
    z2 = df_tar.loc[df_tar['Grupa'] == 'ZDR_z2', 'TAR']  # Parkinson
    if len(z1) and len(z2):
        lines.append(f'  ZDR_z1 (Alz) mediana={z1.median():.2f}  vs  ZDR_z2 (Park) mediana={z2.median():.2f}')
    summary = '\n'.join(lines)
    print('\n' + summary)
    (RESULTS_DIR / 'summary.txt').write_text(summary + '\n', encoding='utf-8')
    print(f'\nGotowe. Wyniki w: {RESULTS_DIR}/')


if __name__ == '__main__':
    main()
