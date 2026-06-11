"""Analiza danych Parkinsona ds003490 (UNM/Cavanagh): bloki eyes-closed / eyes-open.

W przeciwieństwie do ds004584 (tylko eyes-open) ten zbiór ma w obrębie `task-Rest`
trzy fazy oznaczone triggerami: ~1 min EYES CLOSED, ~1 min EYES OPEN, potem oddball.
Podział EC/EO bierzemy z `events.tsv` (czytelne `trial_type` "Eyes Closed/Open").

50 osób (25 PD + 25 CTL). PD nagrani dwukrotnie (ses-01/ses-02 = ON/OFF leki,
naprzemiennie wg participants.tsv), CTL tylko ses-01.

Trzy osie porównań + demografia:
  1. PD(OFF) vs CTL na EYES CLOSED  (porównywalne z analizą Alzheimera, też eyes-closed)
  2. EYES CLOSED vs EYES OPEN       (efekt Bergera — wzrost alfy przy zamkniętych oczach)
  3. PD ON vs OFF na EYES CLOSED    (wpływ leków, parowane wewnątrz osoby)

Lekkie czyszczenie: odrzucenie kanałów nie-EEG (VEOG/X/Y/Z) + notch 60 Hz +
bandpass 1-45 Hz + referencja uśredniona. PSD: Welch, fmin=1, fmax=45, ×10^12 (µV^2/Hz).

Uruchomienie:
    uv run python src/data_analyze/analyze_ds003490.py            # pełny przebieg (75 nagrań)
    uv run python src/data_analyze/analyze_ds003490.py --limit 4  # szybki test: 4 osoby na grupę
"""

import os
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import mne
import matplotlib.pyplot as plt
import seaborn as sns

DATA_ROOT = Path('data/ds003490')
META_PATH = DATA_ROOT / 'participants.tsv'
RESULTS_DIR = Path('analyze-data/ds003490')

NON_EEG = {'VEOG', 'X', 'Y', 'Z'}  # EOG + akcelerometr -> odrzucamy

GROUP_ORDER = ['PD', 'CTL']
GROUP_COLORS = {'PD': '#D62728', 'CTL': '#2CA02C'}      # chorzy/zdrowi (jak w Alzheimerze)

# Etykiety wyświetlane (po polsku) — używane w rekordach i na wykresach
EC, EO = 'Oczy zamknięte', 'Oczy otwarte'
BLOCK_DISPLAY = {'closed': EC, 'open': EO}
BLOCK_COLORS = {EC: '#1F77B4', EO: '#FF7F0E'}
MED_COLORS = {'OFF': '#9467BD', 'ON': '#17BECF'}

# Napisy dopasowujące w events.tsv (kolumna trial_type) — to są DANE, zostają po angielsku
BLOCK_LABEL = {'closed': 'Eyes Closed', 'open': 'Eyes Open'}

BANDS = {
    'delta': (1, 4),
    'theta': (4, 8),
    'alpha': (8, 13),
    'beta': (13, 30),
    'gamma': (30, 45),
}
PSD_FMIN, PSD_FMAX = 1, 45
ZOOM_BAND = (3, 14)


# --------------------------------------------------------------------------- #
# Tabela nagrań (subject × session) z mapowaniem leków
# --------------------------------------------------------------------------- #
def build_recording_table(df_meta: pd.DataFrame, limit: int | None = None):
    """Lista nagrań: dla PD obie sesje (med wg sess1/sess2_Med), dla CTL tylko ses-01."""
    if limit is not None:
        df_meta = (df_meta.groupby('Group', group_keys=False)
                   .head(limit).reset_index(drop=True))

    recs = []
    for row in df_meta.itertuples(index=False):
        subj = row.participant_id
        for ses_dir in sorted((DATA_ROOT / subj).glob('ses-*')):
            ses = ses_dir.name                       # 'ses-01' / 'ses-02'
            med = row.sess1_Med if ses == 'ses-01' else row.sess2_Med
            set_path = ses_dir / 'eeg' / f'{subj}_{ses}_task-Rest_eeg.set'
            ev_path = ses_dir / 'eeg' / f'{subj}_{ses}_task-Rest_events.tsv'
            if not set_path.exists():
                continue
            recs.append({'subject': subj, 'group': row.Group, 'session': ses,
                         'med': str(med), 'set_path': set_path, 'events_path': ev_path})
    return recs


# --------------------------------------------------------------------------- #
# Wczytywanie + czyszczenie + wycinanie bloków
# --------------------------------------------------------------------------- #
def load_clean(set_path: Path):
    raw = mne.io.read_raw_eeglab(set_path, preload=True, verbose=False)
    raw.drop_channels([c for c in NON_EEG if c in raw.ch_names])
    raw.notch_filter(60, verbose=False)
    raw.filter(PSD_FMIN, PSD_FMAX, verbose=False)
    raw.set_eeg_reference('average', verbose=False)
    return raw


def crop_block(raw, events_path: Path, block: str):
    """Wycina ciągły blok EC/EO między pierwszym a ostatnim triggerem danej fazy."""
    ev = pd.read_csv(events_path, sep='\t')
    mask = ev['trial_type'].astype(str).str.contains(BLOCK_LABEL[block], na=False)
    onsets = ev.loc[mask, 'onset'].astype(float)
    if onsets.empty:
        return None
    tmin = float(onsets.min())
    tmax = min(float(onsets.max()), raw.times[-1])
    return raw.copy().crop(tmin=tmin, tmax=tmax)


def compute_psd(raw):
    spectrum = raw.compute_psd(method='welch', fmin=PSD_FMIN, fmax=PSD_FMAX,
                               n_fft=int(4 * raw.info['sfreq']), verbose=False)
    psd, freqs = spectrum.get_data(return_freqs=True)
    return (10 ** 12) * psd, freqs


def compute_all(recordings):
    """Jeden przebieg: dla każdego nagrania liczy PSD osobno dla EC i EO.

    Zwraca listę rekordów {subject, group, session, med, block, psd[ch×freq]},
    wspólną oś freqs i wspólne nazwy kanałów (po wyrównaniu do części wspólnej).
    """
    records = []
    freqs = None
    for n, rec in enumerate(recordings, start=1):
        print(f'[{n}/{len(recordings)}] {rec["subject"]} {rec["session"]} '
              f'({rec["group"]}/{rec["med"]}) ...', flush=True)
        raw = load_clean(rec['set_path'])
        for block in ('closed', 'open'):
            cropped = crop_block(raw, rec['events_path'], block)
            if cropped is None:
                print(f'    POMINIĘTO {block}: brak triggerów')
                continue
            psd, freqs = compute_psd(cropped)
            records.append({**{k: rec[k] for k in ('subject', 'group', 'session', 'med')},
                            'block': BLOCK_DISPLAY[block], 'psd': psd,
                            'ch_names': list(cropped.info['ch_names'])})

    # Wyrównanie do wspólnego zestawu kanałów (tu i tak spójny: 63 EEG)
    common = [ch for ch in records[0]['ch_names']
              if all(ch in r['ch_names'] for r in records)]
    print(f'Wspólny zestaw kanałów EEG: {len(common)}')
    for r in records:
        idx = [r['ch_names'].index(ch) for ch in common]
        r['psd'] = r['psd'][idx]
    return records, freqs, common


# --------------------------------------------------------------------------- #
# Pomocnicze
# --------------------------------------------------------------------------- #
def msel(records, block=None, group=None, med=None):
    out = records
    if block is not None:
        out = [r for r in out if r['block'] == block]
    if group is not None:
        out = [r for r in out if r['group'] == group]
    if med is not None:
        meds = med if isinstance(med, (set, list, tuple)) else {med}
        out = [r for r in out if r['med'] in meds]
    return out


def band_power(mean_psd_per_freq, freqs, band):
    idx = np.where((freqs >= band[0]) & (freqs <= band[1]))[0]
    return float(np.mean(mean_psd_per_freq[idx]))


def relative_powers(r, freqs):
    mp = r['psd'].mean(axis=0)
    powers = {b: band_power(mp, freqs, rng) for b, rng in BANDS.items()}
    total = sum(powers.values())
    return {b: powers[b] / total for b in BANDS}


def tar_value(r, freqs):
    mp = r['psd'].mean(axis=0)
    return band_power(mp, freqs, BANDS['theta']) / band_power(mp, freqs, BANDS['alpha'])


# --------------------------------------------------------------------------- #
# Wykresy generyczne
# --------------------------------------------------------------------------- #
def plot_psd_overlay(recs_by_cat, freqs, colors, title, fname, save_dir):
    zmask = (freqs >= ZOOM_BAND[0]) & (freqs <= ZOOM_BAND[1])
    fig, (ax_all, ax_z) = plt.subplots(2, 1, figsize=(8.27, 6))
    for lab, recs in recs_by_cat.items():
        m = np.mean([r['psd'] for r in recs], axis=0).mean(axis=0)
        ax_all.plot(freqs, m, '-', lw=2, color=colors[lab], label=f'{lab} (n={len(recs)})')
        ax_z.plot(freqs[zmask], m[zmask], '-o', ms=5, lw=1.2, color=colors[lab], label=lab)
    for ax in (ax_all, ax_z):
        ax.set_xlabel('Częstotliwość (Hz)')
        ax.set_ylabel('PSD ($\\frac{\\mu V^2}{Hz}$)')
        ax.grid(alpha=0.3)
        ax.legend()
    ax_all.set_title(title)
    ax_z.set_title('Zbliżenie na pasma theta/alfa')
    plt.tight_layout()
    plt.savefig(save_dir / fname, format='svg', bbox_inches='tight')
    plt.close()


def plot_channel_psd(recs_by_cat, freqs, ch_names, title, fname, save_dir):
    zmask = (freqs >= ZOOM_BAND[0]) & (freqs <= ZOOM_BAND[1])
    fig, axes = plt.subplots(len(recs_by_cat), 1, figsize=(8, 4.5 * len(recs_by_cat)),
                             sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (lab, recs) in zip(axes, recs_by_cat.items()):
        avg = np.mean([r['psd'] for r in recs], axis=0)
        for ci in range(avg.shape[0]):
            ax.plot(freqs[zmask], avg[ci, zmask], '-', lw=0.8, alpha=0.7,
                    label=ch_names[ci])
        ax.set_title(f'{lab} (n={len(recs)})')
        ax.set_ylabel('PSD ($\\frac{\\mu V^2}{Hz}$)')
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel('Częstotliwość (Hz)')
    fig.suptitle(title, fontsize=13)
    plt.tight_layout()
    plt.savefig(save_dir / fname, format='svg', bbox_inches='tight')
    plt.close()


def plot_box(df, x, y, order, colors, title, ylabel, fname, save_dir, paired_col=None):
    plt.figure(figsize=(8, 6))
    sns.set_theme(style='whitegrid')
    sns.boxplot(x=x, y=y, data=df, order=order, hue=x, palette=colors,
                legend=False, showfliers=False, boxprops={'alpha': 0.6})
    if paired_col is not None:  # linie łączące te same osoby
        xpos = {c: i for i, c in enumerate(order)}
        for _, sub in df.groupby(paired_col):
            sub = sub.set_index(x).reindex(order).dropna()
            if len(sub) == len(order):
                plt.plot([xpos[c] for c in order], sub[y].values,
                         color='gray', alpha=0.35, lw=0.8, zorder=0)
    sns.stripplot(x=x, y=y, data=df, order=order, color='black', alpha=0.6, jitter=True)
    plt.title(title, fontsize=14)
    plt.ylabel(ylabel, fontsize=13)
    plt.xlabel('')
    plt.tight_layout()
    plt.savefig(save_dir / fname)
    plt.close()


def plot_relative_band_power(recs_by_cat, freqs, colors, title, fname, save_dir):
    rows = []
    for lab, recs in recs_by_cat.items():
        for r in recs:
            rp = relative_powers(r, freqs)
            for b in BANDS:
                rows.append({'kat': lab, 'Pasmo': b, 'Względna moc': rp[b]})
    df = pd.DataFrame(rows)
    plt.figure(figsize=(9, 5.5))
    sns.set_theme(style='whitegrid')
    sns.barplot(x='Pasmo', y='Względna moc', hue='kat', data=df,
                order=list(BANDS.keys()), hue_order=list(recs_by_cat.keys()),
                palette=colors, errorbar='sd')
    plt.title(title)
    plt.xlabel('Pasmo')
    plt.ylabel('Względna moc (udział w całości)')
    plt.legend(title='')
    plt.tight_layout()
    plt.savefig(save_dir / fname)
    plt.close()


def plot_band_boxplots_abs(recs_by_cat, freqs, colors, title, fname, save_dir):
    """BEZWZGLĘDNE boxploty mocy pasm (µV²/Hz), osobny panel na pasmo. Tu absolut
    jest poprawny — jeden zbiór, jeden aparat (ds003490). Skala bezwzględna ma sens
    tylko w obrębie jednego badania, dlatego ten wykres żyje w analizie ds003490-only."""
    rows = []
    for lab, recs in recs_by_cat.items():
        for r in recs:
            mp = r['psd'].mean(axis=0)
            for b, rng in BANDS.items():
                rows.append({'kat': lab, 'Pasmo': b, 'Moc': band_power(mp, freqs, rng)})
    df = pd.DataFrame(rows)
    order = list(recs_by_cat.keys())
    fig, axes = plt.subplots(1, len(BANDS), figsize=(17, 4.6))
    sns.set_theme(style='whitegrid')
    for ax, band in zip(axes, BANDS):
        sub = df[df['Pasmo'] == band]
        sns.boxplot(x='kat', y='Moc', data=sub, order=order, hue='kat',
                    palette=colors, legend=False, showfliers=False,
                    boxprops={'alpha': 0.6}, ax=ax)
        sns.stripplot(x='kat', y='Moc', data=sub, order=order,
                      color='black', alpha=0.45, jitter=True, size=3, ax=ax)
        ax.set_title(band)
        ax.set_xlabel('')
        ax.set_ylabel('Moc bezwzględna ($\\mu V^2/Hz$)' if ax is axes[0] else '')
    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.savefig(save_dir / fname, bbox_inches='tight')
    plt.close()


# --------------------------------------------------------------------------- #
# Demografia
# --------------------------------------------------------------------------- #
def analyze_demographics(df_meta, save_dir):
    lines = ['=== ds003490 (Parkinson, UNM/Cavanagh) — podsumowanie ===',
             'Group: PD / CTL. PD nagrani 2x (ses-01/ses-02 = ON/OFF leki, naprzemiennie).',
             'Do porównania PD vs CTL na eyes-closed używamy sesji PD OFF (stan bez leków).', '']
    lines.append('Liczność grup:')
    for g in GROUP_ORDER:
        lines.append(f'  {g}: {int((df_meta["Group"] == g).sum())}')
    lines.append('')
    lines.append('Średni wiek (lata):')
    for g in GROUP_ORDER:
        a = df_meta.loc[df_meta['Group'] == g, 'age']
        lines.append(f'  {g}: {a.mean():.1f} ± {a.std():.1f} (min {a.min():.0f}, max {a.max():.0f})')
    lines.append('')
    lines.append('Rozkład płci:')
    lines.append(df_meta.groupby('Group')['sex'].value_counts().unstack(fill_value=0).to_string())
    lines.append('')
    lines.append('Projekt leków (PD): kolejność ON/OFF względem sesji')
    pd_meta = df_meta[df_meta['Group'] == 'PD']
    lines.append(pd_meta.groupby(['sess1_Med', 'sess2_Med']).size().to_string())

    summary = '\n'.join(lines)
    print(summary)
    (save_dir / 'summary.txt').write_text(summary + '\n', encoding='utf-8')

    plt.figure(figsize=(8, 5))
    sns.set_theme(style='whitegrid')
    sns.boxplot(x='Group', y='age', data=df_meta, order=GROUP_ORDER, hue='Group',
                palette=GROUP_COLORS, legend=False, showfliers=False, boxprops={'alpha': 0.6})
    sns.stripplot(x='Group', y='age', data=df_meta, order=GROUP_ORDER,
                  color='black', alpha=0.6, jitter=True)
    plt.title('Rozkład wieku w grupach (PD vs CTL)')
    plt.xlabel('Grupa')
    plt.ylabel('Wiek (lata)')
    plt.tight_layout()
    plt.savefig(save_dir / 'age_by_group.svg')
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.countplot(x='Group', hue='sex', data=df_meta, order=GROUP_ORDER)
    plt.title('Rozkład płci w grupach')
    plt.xlabel('Grupa')
    plt.ylabel('Liczba osób')
    plt.legend(title='Płeć')
    plt.tight_layout()
    plt.savefig(save_dir / 'sex_by_group.svg')
    plt.close()


# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser(description='Analiza EEG ds003490 (Parkinson EC/EO)')
    parser.add_argument('--limit', type=int, default=None,
                        help='Maks. liczba osób na grupę (szybki test).')
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    df_meta = pd.read_csv(META_PATH, sep='\t')
    df_meta['age'] = pd.to_numeric(df_meta['age'], errors='coerce')

    df_meta['sex'] = df_meta['sex'].map({'Male': 'Mężczyzna', 'Female': 'Kobieta'}).fillna(df_meta['sex'])

    # 0. Demografia
    analyze_demographics(df_meta, RESULTS_DIR)

    # Wczytanie + PSD dla EC i EO (jeden przebieg)
    recordings = build_recording_table(df_meta, limit=args.limit)
    records, freqs, ch_names = compute_all(recordings)

    # 1. PD(OFF) vs CTL na EYES CLOSED
    ec_pd = msel(records, block=EC, group='PD', med='OFF')
    ec_ctl = msel(records, block=EC, group='CTL')
    by_group = {'PD': ec_pd, 'CTL': ec_ctl}
    plot_psd_overlay(by_group, freqs, GROUP_COLORS,
                     'Oczy zamknięte: średnie PSD (PD OFF vs CTL)', 'ec_group_psd.svg', RESULTS_DIR)
    plot_channel_psd(by_group, freqs, ch_names,
                     'Oczy zamknięte: PSD per kanał (PD OFF vs CTL)', 'ec_channel_psd.svg', RESULTS_DIR)
    plot_relative_band_power(by_group, freqs, GROUP_COLORS,
                             'Oczy zamknięte: względna moc pasm (PD OFF vs CTL)',
                             'ec_relative_band_power.svg', RESULTS_DIR)
    plot_band_boxplots_abs(by_group, freqs, GROUP_COLORS,
                           'Oczy zamknięte: bezwzględna moc pasm (PD OFF vs CTL)',
                           'bands_absolute_boxplots.svg', RESULTS_DIR)
    tar_rows = [{'Grupa': lab, 'TAR': tar_value(r, freqs)}
                for lab, recs in by_group.items() for r in recs]
    plot_box(pd.DataFrame(tar_rows), 'Grupa', 'TAR', GROUP_ORDER, GROUP_COLORS,
             'Oczy zamknięte: TAR (theta/alfa) PD OFF vs CTL', 'Wskaźnik TAR',
             'ec_TAR_boxplot.svg', RESULTS_DIR)

    # 2. EYES CLOSED vs EYES OPEN (po jednym nagraniu na osobę: PD OFF + CTL)
    base = msel(records, group='PD', med='OFF') + msel(records, group='CTL')
    by_block = {EC: [r for r in base if r['block'] == EC],
                EO: [r for r in base if r['block'] == EO]}
    plot_psd_overlay(by_block, freqs, BLOCK_COLORS,
                     'Oczy zamknięte vs Oczy otwarte: średnie PSD (efekt Bergera)',
                     'ec_vs_eo_psd.svg', RESULTS_DIR)
    alpha_rows = [{'Faza': r['block'], 'Względna alfa': relative_powers(r, freqs)['alpha'],
                   'subject': r['subject']} for r in base]
    plot_box(pd.DataFrame(alpha_rows), 'Faza', 'Względna alfa', [EC, EO], BLOCK_COLORS,
             'Względna moc alfa: Oczy zamknięte vs Oczy otwarte', 'Względna moc alfa',
             'ec_vs_eo_alpha_boxplot.svg', RESULTS_DIR, paired_col='subject')

    # 3. PD ON vs OFF na EYES CLOSED (parowane wewnątrz osoby)
    on = msel(records, block=EC, group='PD', med='ON')
    off = msel(records, block=EC, group='PD', med='OFF')
    by_med = {'OFF': off, 'ON': on}
    plot_psd_overlay(by_med, freqs, MED_COLORS,
                     'PD oczy zamknięte: średnie PSD ON vs OFF leki', 'pd_on_vs_off_psd.svg', RESULTS_DIR)
    plot_relative_band_power(by_med, freqs, MED_COLORS,
                             'PD oczy zamknięte: względna moc pasm ON vs OFF',
                             'pd_on_vs_off_relative_band_power.svg', RESULTS_DIR)

    print(f'\nGotowe. Wyniki zapisano w: {RESULTS_DIR}/')


if __name__ == '__main__':
    main()
