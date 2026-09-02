import os
import numpy as np
import pandas as pd
import mne
import matplotlib.pyplot as plt
from pathlib import Path
import seaborn as sns
from mne_bids import BIDSPath

DATA_PATH = Path('data/ds004504/derivatives')
METADATA_PATH = Path('data/ds004504/participants.tsv')
RESULTS_DIR = Path('analyze-data/')

# Spójna kolorystyka grup używana we wszystkich wykresach
GROUP_COLORS = {
    'Alzheimer': '#D62728',
    'Zdrowi': '#2CA02C',
    'FTD': '#1F77B4',
}


def generate_MMSE_histogram(df_metadata, save_path: str = None) -> None:
    plt.figure(figsize=(8, 5))
    sns.histplot(data=df_metadata, x='MMSE', bins=20, hue='Gender')

    plt.xlabel("Wynik testu MMSE")
    plt.ylabel("Ilość")
    plt.title("Rozkład wartości MMSE uczestników w zależności od płci")

    if save_path:
        plt.savefig(save_path)
    else:
        plt.show()
    plt.close()

def generate_mmse_by_group(df_metadata, save_path: str = None) -> None:
    plt.figure(figsize=(8, 5))
    data = df_metadata.rename(columns={'Group':'Grupa'})
    data['Grupa'] = data['Grupa'].map({'A': 'Alzheimer', 'F': 'FTD', 'C': 'Zdrowi'})
    sns.histplot(data=data, x='MMSE', bins=20, hue='Grupa', palette=GROUP_COLORS)

    plt.xlabel("Wynik testu MMSE")
    plt.ylabel("Ilość")
    plt.title("Rozkład wartości MMSE uczestników w zależności od grupy")

    if save_path:
        plt.savefig(save_path)
    else:
        plt.show()
    plt.close()

def load_subject(subj_id):
    bids_path = BIDSPath(
        subject=str(subj_id).zfill(3),
        task='eyesclosed',
        datatype='eeg',
        root=DATA_PATH
    )
    return mne.io.read_raw_eeglab(bids_path, preload=True)

def generate_psd_by_group(save_dir):
    group_ranges = {
        'Alzheimer': range(1, 37),      # subjects 1-36 for AD
        'Zdrowi': range(37, 66),    # subjects 37-65 for HC
        'FTD': range(66, 89)      # subjects 66-89 for FTD
    }

    group_psd = {}

    # plt.style.use("ggplot")

    for group, subject_ids in group_ranges.items():
        spectrum_array_all = []
        for i in subject_ids:
            raw = load_subject(i)  
            spectrum = raw.compute_psd(method='welch', 
                                    fmin=1, 
                                    fmax=40, 
                                    n_fft=int(4*raw.info['sfreq']), 
                                    verbose=False)
            spectrum_array, freqs = spectrum.get_data(return_freqs=True)
            spectrum_array = (10**12) * spectrum_array  
            spectrum_array_all.append(spectrum_array)
        avg_psd = np.mean(np.array(spectrum_array_all), axis=0)
        group_psd[group] = avg_psd

    # Szerokość A4 (210 mm = 8.27 cala), dwa niskie wiersze
    fig, (ax_all, ax_band) = plt.subplots(2, 1, figsize=(8.27, 6))

    # Dolny wiersz: zbliżenie na pasma theta/alfa (z większymi kropkami)
    for group, avg_psd in group_psd.items():
        mean_psd = np.mean(avg_psd, axis=0)
        ax_band.plot(freqs[10:50], mean_psd[10:50], '-o', linewidth=1.2,
                     markersize=6, color=GROUP_COLORS.get(group), label=group)
    ax_band.set_xlabel('Częstotliwość (Hz)')
    ax_band.set_ylabel('Gęstość mocy widmowej ($\\frac{\\mu V^2}{Hz}$)')
    ax_band.set_title("Średnia gęstość mocy widmowej w pasmach alfa oraz theta")
    ax_band.set_ylim(0, 40)
    ax_band.grid(alpha=0.3)
    ax_band.legend()

    # Górny wiersz: pełne pasmo
    for group, avg_psd in group_psd.items():
        mean_psd = np.mean(avg_psd, axis=0)
        ax_all.plot(freqs, mean_psd, '-', linewidth=2,
                    color=GROUP_COLORS.get(group), label=group)
    ax_all.set_xlabel('Częstotliwość (Hz)')
    ax_all.set_ylabel('Gęstość mocy widmowej ($\\frac{\\mu V^2}{Hz}$)')
    ax_all.set_title("Średnia gęstość mocy widmowej między poszczególnymi grupami")
    ax_all.set_ylim(0, 40)
    ax_all.grid(alpha=0.3)
    ax_all.legend()

    plt.tight_layout()
    if save_dir:
        plt.savefig(save_dir / 'group_psd_combined.svg', format='svg', bbox_inches='tight')
    else:
        plt.show()
    plt.close()

    # --- Wersje w skali logarytmicznej (dodatkowe pliki *_log.svg) ---

    # Odpowiednik group_psd_combined: dwa panele, oś Y w skali log
    fig, (ax_all, ax_band) = plt.subplots(2, 1, figsize=(8.27, 6))

    for group, avg_psd in group_psd.items():
        mean_psd = np.mean(avg_psd, axis=0)
        ax_band.plot(freqs[10:50], mean_psd[10:50], '-o', linewidth=1.2,
                     markersize=6, color=GROUP_COLORS.get(group), label=group)
    ax_band.set_xlabel('Częstotliwość (Hz)')
    ax_band.set_ylabel('Gęstość mocy widmowej ($\\frac{\\mu V^2}{Hz}$)')
    ax_band.set_title("Średnia gęstość mocy widmowej w pasmach alfa oraz theta (skala log)")
    ax_band.set_yscale('log')
    ax_band.grid(which='both', alpha=0.3)
    ax_band.legend()

    for group, avg_psd in group_psd.items():
        mean_psd = np.mean(avg_psd, axis=0)
        ax_all.plot(freqs, mean_psd, '-', linewidth=2,
                    color=GROUP_COLORS.get(group), label=group)
    ax_all.set_xlabel('Częstotliwość (Hz)')
    ax_all.set_ylabel('Gęstość mocy widmowej ($\\frac{\\mu V^2}{Hz}$)')
    ax_all.set_title("Średnia gęstość mocy widmowej między poszczególnymi grupami (skala log)")
    ax_all.set_yscale('log')
    ax_all.grid(which='both', alpha=0.3)
    ax_all.legend()

    plt.tight_layout()
    if save_dir:
        plt.savefig(save_dir / 'group_psd_combined_log.svg', format='svg', bbox_inches='tight')
    else:
        plt.show()
    plt.close()

    # Odpowiednik group_psd_all: pełne pasmo, oś Y w skali log
    fig, ax_all = plt.subplots(figsize=(8.27, 5))
    for group, avg_psd in group_psd.items():
        mean_psd = np.mean(avg_psd, axis=0)
        ax_all.plot(freqs, mean_psd, '-', linewidth=2,
                    color=GROUP_COLORS.get(group), label=group)
    ax_all.set_xlabel('Częstotliwość (Hz)')
    ax_all.set_ylabel('Gęstość mocy widmowej ($\\frac{\\mu V^2}{Hz}$)')
    ax_all.set_title("Średnia gęstość mocy widmowej między poszczególnymi grupami (skala log)")
    ax_all.set_yscale('log')
    ax_all.grid(which='both', alpha=0.3)
    ax_all.legend()

    plt.tight_layout()
    if save_dir:
        plt.savefig(save_dir / 'group_psd_all_log.svg', format='svg', bbox_inches='tight')
    else:
        plt.show()
    plt.close()

    fig, axes = plt.subplots(3, 1, figsize=(8, 9), sharex=True, sharey=True)

    for ax, (group, avg_psd) in zip(axes, group_psd.items()):

        for ch_idx in range(avg_psd.shape[0]):
            ax.plot(
                freqs[10:50],
                avg_psd[ch_idx, 10:50],
                '-o',
                label=raw.info.ch_names[ch_idx],
                alpha=0.8
            )

        ax.set_title(f"Grupa: {group}")
        ax.set_ylim(0, 40)
        ax.grid()
        ax.legend(fontsize=8, ncol=2)

    axes[0].set_ylabel('Gęstość mocy widmowej ($\\frac{\\mu V^2}{Hz}$)')
    axes[1].set_ylabel('Gęstość mocy widmowej ($\\frac{\\mu V^2}{Hz}$)')
    axes[2].set_ylabel('Gęstość mocy widmowej ($\\frac{\\mu V^2}{Hz}$)')
    axes[2].set_xlabel('Częstotliwość (Hz)')

    fig.suptitle("Średnia gęstość mocy widmowej (PSD) w wybranych kanałach między grupami", fontsize=14)

    plt.tight_layout()

    if save_dir:
        plt.savefig(save_dir / 'channel_psd_all_groups.svg', format='svg', bbox_inches='tight')
    else:
        plt.show()

    plt.close()

    ch_names = raw.info.ch_names

    # --- Wersje w skali logarytmicznej (dodatkowe pliki *_log.svg) ---

    # Wszystkie grupy razem (3 subplots), oś Y w skali log
    fig, axes = plt.subplots(3, 1, figsize=(8, 9), sharex=True, sharey=True)

    for ax, (group, avg_psd) in zip(axes, group_psd.items()):
        for ch_idx in range(avg_psd.shape[0]):
            ax.plot(
                freqs[10:50],
                avg_psd[ch_idx, 10:50],
                '-o',
                label=ch_names[ch_idx],
                alpha=0.8
            )

        ax.set_title(f"Grupa: {group}")
        ax.set_yscale('log')
        ax.grid(which='both', alpha=0.4)
        ax.legend(fontsize=8, ncol=2)

    for ax in axes:
        ax.set_ylabel('Gęstość mocy widmowej ($\\frac{\\mu V^2}{Hz}$)')
    axes[2].set_xlabel('Częstotliwość (Hz)')

    fig.suptitle("Średnia gęstość mocy widmowej (PSD) w wybranych kanałach między grupami (skala log)", fontsize=14)
    plt.tight_layout()

    if save_dir:
        plt.savefig(save_dir / 'channel_psd_all_groups_log.svg', format='svg', bbox_inches='tight')
    else:
        plt.show()
    plt.close()

    # Osobny wykres log dla każdej grupy
    for group, avg_psd in group_psd.items():
        fig, ax = plt.subplots(figsize=(8, 5))

        for ch_idx in range(avg_psd.shape[0]):
            ax.plot(
                freqs[10:50],
                avg_psd[ch_idx, 10:50],
                '-o',
                label=ch_names[ch_idx],
                alpha=0.8
            )

        ax.set_yscale('log')
        ax.set_xlabel('Częstotliwość (Hz)')
        ax.set_ylabel('Gęstość mocy widmowej ($\\frac{\\mu V^2}{Hz}$)')
        ax.set_title(f"Średnia gęstość mocy widmowej w kanałach – grupa {group} (skala log)")
        ax.grid(which='both', alpha=0.4)
        ax.legend(fontsize=8, ncol=2)
        plt.tight_layout()

        if save_dir:
            plt.savefig(save_dir / f'channel_psd_{group}_log.svg', format='svg', bbox_inches='tight')
        else:
            plt.show()
        plt.close()


def calculate_tar_per_subject(save_dir=None):
    group_ranges = {
        'Alzheimer': range(1, 37),
        'Zdrowi': range(37, 66),
        'FTD': range(66, 89)
    }

    # Definiujemy zakresy częstotliwości dla pasm
    theta_band = (4, 8)
    alpha_band = (8, 13)

    data = [] # Tu będziemy zbierać wyniki wszystkich pacjentów

    for group, subject_ids in group_ranges.items():
        for i in subject_ids:
            raw = load_subject(i)  
            spectrum = raw.compute_psd(method='welch', 
                                       fmin=1, 
                                       fmax=40, 
                                       n_fft=int(4*raw.info['sfreq']), 
                                       verbose=False)
            
            # Pobieramy dane i częstotliwości
            spectrum_array, freqs = spectrum.get_data(return_freqs=True)
            spectrum_array = (10**12) * spectrum_array  
            
            # Uśredniamy moc po wszystkich kanałach/elektrodach dla tego konkretnego pacjenta
            # Zakładam, że shape to (kanały, częstotliwości), więc axis=0 uśrednia kanały
            mean_psd_across_channels = np.mean(spectrum_array, axis=0)

            # Znajdujemy indeksy odpowiadające częstotliwościom Theta i Alfa
            theta_idx = np.where((freqs >= theta_band[0]) & (freqs <= theta_band[1]))[0]
            alpha_idx = np.where((freqs >= alpha_band[0]) & (freqs <= alpha_band[1]))[0]

            # Obliczamy średnią moc wewnątrz tych pasm
            theta_power = np.mean(mean_psd_across_channels[theta_idx])
            alpha_power = np.mean(mean_psd_across_channels[alpha_idx])

            # Wyliczamy wskaźnik TAR (Theta/Alpha Ratio)
            tar_value = theta_power / alpha_power

            # Zapisujemy wynik do listy w formie słownika
            data.append({
                'Grupa': group, 
                'ID_Pacjenta': i, 
                'TAR': tar_value
            })

    # Konwertujemy listę słowników na czytelną tabelę (DataFrame)
    return pd.DataFrame(data)

def create_TAR_boxplot_per_group(save_dir):
    df_tar = calculate_tar_per_subject()

    plt.figure(figsize=(10, 6))
    sns.set_theme(style="whitegrid")

    sns.boxplot(
        x='Grupa',
        y='TAR',
        data=df_tar,
        hue='Grupa',
        palette=GROUP_COLORS,
        legend=False,
        showfliers=False,
        boxprops={'alpha': 0.6}
    )

    sns.stripplot(
        x='Grupa', 
        y='TAR', 
        data=df_tar, 
        color='black', 
        alpha=0.7, 
        jitter=True 
    )

    plt.title('Stosunek mocy Theta/Alfa (TAR) w poszczególnych grupach', fontsize=14)
    plt.ylabel('Wskaźnik TAR', fontsize=14)
    plt.xlabel('Grupa', fontsize=14)

    if save_dir:
        plt.savefig(save_dir / 'boxplot_TAR_group.svg')
    else:
        plt.show()
    plt.close()


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)


    df_metadata = pd.read_csv(METADATA_PATH, sep='\t')

    # sns.set_style("whitegrid")

    print(df_metadata.head())

    generate_MMSE_histogram(df_metadata, RESULTS_DIR / 'mmse_hist.svg')
    generate_mmse_by_group(df_metadata, RESULTS_DIR / 'mmse_hist2.svg')
    
    generate_psd_by_group(RESULTS_DIR)
    create_TAR_boxplot_per_group(RESULTS_DIR)



if __name__ == "__main__":
    main()
