"""
EEG Preprocessing Pipeline (multi-dataset, harmonized).

Buduje foldy do treningu z JEDNEGO lub DWÓCH zbiorów, zharmonizowanych do wspólnych
19 kanałów 10-20:
  - ds004504 (Alzheimer): grupy A (Alzheimer), F (FTD), C (zdrowi). Całe nagranie = eyes-closed.
  - ds003490 (Parkinson): grupa P (PD) oraz C (zdrowi=CTL) — DOŁĄCZANE TYLKO gdy 'P' ∈ --groups.
    Z ds003490 wycinany jest blok eyes-closed (z events.tsv). PD = obie sesje (ON+OFF).

Etykiety: alfabetyczne po sorted(--groups) (np. AFCP -> A=0, C=1, F=2, P=3).
Normalizacja: per-epoka per-kanał z-score (bez zmian względem wcześniejszej wersji).

Usage:
    python preprocess.py --groups AFCP            # 4 klasy: oba zbiory (raw)
    python preprocess.py --groups ACF             # 3 klasy: tylko ds004504 (raw)
    python preprocess.py --derived --groups ACF   # 3 klasy: ds004504 derivatives
"""

import argparse
import gc
import os
import warnings

import mne
import numpy as np
import pandas as pd
from mne_bids import BIDSPath, read_raw_bids
from pathlib import Path
import shutil
from sklearn.model_selection import StratifiedGroupKFold
from utils import unique_sorted_string

warnings.filterwarnings("ignore", category=RuntimeWarning, module="mne_bids")
warnings.filterwarnings("ignore", category=RuntimeWarning, message="The data contains 'boundary' events")

PROJECT_ROOT = Path(__file__).parent.parent
ALZ_ROOT = PROJECT_ROOT / "data" / "ds004504"
PARK_ROOT = PROJECT_ROOT / "data" / "ds003490"

# Wspólne 19 kanałów 10-20 w kolejności natywnej ds004504 (stare nazwy).
CANON19 = ['Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2',
           'F7', 'F8', 'T3', 'T4', 'T5', 'T6', 'Fz', 'Cz', 'Pz']
# ds003490 ma nowe nazwy -> mapujemy na stare, by montaż pasował do ds004504.
RENAME_PARK_TO_ALZ = {'T7': 'T3', 'T8': 'T4', 'P7': 'T5', 'P8': 'T6'}
NON_EEG = {'VEOG', 'X', 'Y', 'Z'}  # EOG + akcelerometr w ds003490

# Próg odrzucania epok (peak-to-peak, V) zależny od zbioru. ds003490 ma niższą amplitudę
# i częste szpilki kanałowe -> 150 µV wywala większość epok; rozluźniamy do 300 µV,
# żeby odzyskać epoki małych klas (utniemy tylko duże artefakty).
REJECT_UV = {"ds004504": 150e-6, "ds003490": 300e-6}

# Czytelne nazwy klas (po literze grupy). Aktualizowane dynamicznie w build_manifest.
GROUP_DISPLAY = {"A": "Alzheimer's (A)", "F": "FTD (F)", "C": "Healthy (C)", "P": "Parkinson (P)"}
LABEL_NAMES = {0: "Alzheimer's (A)", 1: "Healthy (C)", 2: "FTD (F)"}


# ── Loadery per źródło (zwracają oczyszczony raw z 19 kan. w kolejności CANON19) ──

def load_raw_alz(participant, is_derived):
    """ds004504 (Alzheimer), całe nagranie eyes-closed."""
    subj_clean = participant.replace("sub-", "")
    root = ALZ_ROOT / "derivatives" if is_derived else ALZ_ROOT
    bids_path = BIDSPath(subject=subj_clean, task="eyesclosed", root=root, datatype="eeg")
    raw = read_raw_bids(bids_path, verbose=False)
    raw.load_data(verbose=False)
    raw.pick(CANON19)
    
    # Always filter baseline drift and apply average reference, even on derived data
    raw.filter(1., 40., verbose=False)
    if not is_derived:
        raw.notch_filter(50, verbose=False)
    raw.set_eeg_reference("average", verbose=False)
    
    return raw


def load_raw_park(participant, session):
    """ds003490 (Parkinson): drop non-EEG, rename->stare nazwy, 19 kan., filtr+notch 60+avg-ref,
    wycięcie bloku EYES CLOSED z events.tsv."""
    base = PARK_ROOT / participant / session / "eeg" / f"{participant}_{session}_task-Rest"
    raw = mne.io.read_raw_eeglab(f"{base}_eeg.set", preload=True, verbose=False)
    raw.drop_channels([c for c in NON_EEG if c in raw.ch_names])
    raw.rename_channels({k: v for k, v in RENAME_PARK_TO_ALZ.items() if k in raw.ch_names})
    raw.pick(CANON19)
    raw.filter(1., 40., verbose=False)
    raw.notch_filter(60, verbose=False)
    raw.set_eeg_reference("average", verbose=False)

    ev = pd.read_csv(f"{base}_events.tsv", sep="\t")
    onsets = ev.loc[ev["trial_type"].astype(str).str.contains("Eyes Closed", na=False), "onset"].astype(float)
    raw.crop(tmin=float(onsets.min()), tmax=min(float(onsets.max()), raw.times[-1]))
    return raw


# ── Wspólne przetwarzanie pojedynczego nagrania ───────────────────────────

def process_recording_to_tmp(raw, label, rec_id, tmp_dir, reject):
    """Epokowanie + drop_bad + z-score per-epoka i zapis tymczasowy. Zwraca (n_epok, t, c)."""
    # Boundary -> bad_boundary, by epoki na granicy nieciągłości były odrzucane
    if len(raw.annotations) > 0:
        new_desc = [('bad_boundary' if d == 'boundary' else d) for d in raw.annotations.description]
        raw.set_annotations(mne.Annotations(
            onset=raw.annotations.onset, duration=raw.annotations.duration,
            description=new_desc, orig_time=raw.annotations.orig_time))

    epochs = mne.make_fixed_length_epochs(
        raw, 
        duration=10.0, 
        overlap=5.0, 
        preload=True, 
        verbose=False,
    )
    epochs.drop_bad(reject=reject, verbose=False)

    X = epochs.get_data(verbose=False)   # (epoki, kanały, czas)
    X = X.transpose(0, 2, 1)             # (epoki, czas, kanały)

    # z-score per-epoka per-kanał (oś czasu)
    mean = X.mean(axis=1, keepdims=True)
    std = X.std(axis=1, keepdims=True) + 1e-8
    X = (X - mean) / std

    y = np.full(len(X), label, dtype=np.int64)
    np.save(os.path.join(tmp_dir, f"tmp_{rec_id}_X.npy"), X.astype(np.float32))
    np.save(os.path.join(tmp_dir, f"tmp_{rec_id}_y.npy"), y)
    return len(X), X.shape[1], X.shape[2]


# ── Manifest nagrań (recording vs subject) ────────────────────────────────

def build_manifest(groups, is_derived):
    """Buduje listę nagrań z jednego/dwóch zbiorów oraz mapy subject<->recording.

    Zwraca: recordings (list dict), subject_to_label, subject_to_recordings.
    Każde nagranie: {rec_id, subject_id, label, source, participant, session}.
    """
    label_map = {ch: idx for idx, ch in enumerate(sorted(set(groups)))}

    global LABEL_NAMES
    LABEL_NAMES = {idx: GROUP_DISPLAY.get(ch, f"Group {ch}") for ch, idx in label_map.items()}

    recordings = []

    # --- ds004504 (Alzheimer): A / F / C ---
    alz = pd.read_csv(ALZ_ROOT / "participants.tsv", sep="\t")
    alz = alz[alz["Group"].isin([g for g in groups if g in {"A", "F", "C"}])]
    for row in alz.itertuples(index=False):
        pid = row.participant_id
        sid = f"ds004504_{pid}"
        recordings.append({"rec_id": sid, "subject_id": sid, "label": label_map[row.Group],
                           "source": "ds004504", "participant": pid, "session": None})

    # --- ds003490 (Parkinson): P (PD, obie sesje) + C (CTL) — tylko gdy P w groups ---
    if "P" in groups:
        park = pd.read_csv(PARK_ROOT / "participants.tsv", sep="\t")
        for row in park.itertuples(index=False):
            pid = row.participant_id
            sid = f"ds003490_{pid}"
            if row.Group == "PD":
                sessions, group_char = ["ses-01", "ses-02"], "P"
            elif row.Group == "CTL" and "C" in groups:
                sessions, group_char = ["ses-01"], "C"
            else:
                continue
            for ses in sessions:
                if not (PARK_ROOT / pid / ses).exists():
                    continue
                recordings.append({"rec_id": f"{sid}_{ses}", "subject_id": sid,
                                   "label": label_map[group_char], "source": "ds003490",
                                   "participant": pid, "session": ses})

    subject_to_label = {r["subject_id"]: r["label"] for r in recordings}
    subject_to_recordings = {}
    for r in recordings:
        subject_to_recordings.setdefault(r["subject_id"], []).append(r["rec_id"])

    # Log rozkładu
    print("\n--- Rozkład klas (alfabetycznie 0-indeksowane) ---")
    for ch, idx in label_map.items():
        n_subj = sum(1 for s, l in subject_to_label.items() if l == idx)
        n_rec = sum(1 for r in recordings if r["label"] == idx)
        print(f"  Klasa {idx} ({ch}, {GROUP_DISPLAY.get(ch, ch)}): {n_subj} osób / {n_rec} nagrań")
    print(f"  Razem: {len(subject_to_label)} osób / {len(recordings)} nagrań")
    print("-" * 50)

    return recordings, subject_to_label, subject_to_recordings


def preprocess_all(recordings, tmp_dir, is_derived):
    """Przetwarza wszystkie nagrania do tmp. Zwraca subject_stats kluczowane rec_id."""
    print("\n--- Przetwarzanie nagrań (epokowanie + z-score) ---")
    subject_stats = {}
    for rec in recordings:
        rec_id = rec["rec_id"]
        try:
            if rec["source"] == "ds004504":
                raw = load_raw_alz(rec["participant"], is_derived)
            else:
                raw = load_raw_park(rec["participant"], rec["session"])
            reject = dict(eeg=REJECT_UV[rec["source"]])
            stats = process_recording_to_tmp(raw, rec["label"], rec_id, tmp_dir, reject)
            subject_stats[rec_id] = stats
            print(f"  {rec_id}: {stats[0]} epok")
        except Exception as e:
            print(f"  ERROR pomijam {rec_id}: {e}")
        gc.collect()
    return subject_stats


# ── Budowa splitów (po nagraniach, podział po osobach) ─────────────────────

def build_split_memmap(split_name, rec_ids, rec_to_subject, subject_stats, prep_dir, fold_dir):
    """Buduje memmap .npy dla jednego splitu (train/test) z nagrań danego splitu."""
    print(f"\n--- Buduję split {split_name} ---")

    meta_records = []
    total_epochs = 0
    time_steps, n_channels = None, None
    for rec_id in rec_ids:
        if rec_id not in subject_stats:
            continue
        epochs_count, t_steps, chs = subject_stats[rec_id]
        if time_steps is None:
            time_steps, n_channels = t_steps, chs
        meta_records.append((rec_id, epochs_count))
        total_epochs += epochs_count

    if total_epochs == 0:
        print(f"WARNING: brak danych dla splitu {split_name}!")
        return None, None

    x_final_path = os.path.join(fold_dir, f"{split_name}_X.npy")
    y_final_path = os.path.join(fold_dir, f"{split_name}_y.npy")

    X_master = np.lib.format.open_memmap(
        x_final_path, mode='w+', dtype='float32',
        shape=(total_epochs, time_steps, n_channels))
    y_master = np.zeros(total_epochs, dtype=np.int64)
    subjects_master = np.empty(total_epochs, dtype=object)

    current_idx = 0
    for rec_id, epochs_count in meta_records:
        x_data = np.load(os.path.join(prep_dir, "tmp", f"tmp_{rec_id}_X.npy"))
        y_data = np.load(os.path.join(prep_dir, "tmp", f"tmp_{rec_id}_y.npy"))
        X_master[current_idx:current_idx + epochs_count] = x_data
        y_master[current_idx:current_idx + epochs_count] = y_data
        subjects_master[current_idx:current_idx + epochs_count] = rec_to_subject[rec_id]
        current_idx += epochs_count

    np.save(y_final_path, y_master)
    np.save(os.path.join(fold_dir, f"{split_name}_subjects.npy"), subjects_master)
    X_master.flush()

    unique, counts = np.unique(y_master, return_counts=True)
    dist = {LABEL_NAMES.get(u, u): c for u, c in zip(unique, counts)}
    print(f"Zapisano {split_name}. Shape: {X_master.shape} | Rozkład: {dist}")
    return x_final_path, y_final_path


def create_epoch_arrays(valid_recordings, subject_stats):
    """Tablice epok do StratifiedGroupKFold. Grupa = subject_id (obie sesje PD razem)."""
    epoch_groups, epoch_labels = [], []
    for rec in valid_recordings:
        count = subject_stats[rec["rec_id"]][0]
        epoch_groups.extend([rec["subject_id"]] * count)
        epoch_labels.extend([rec["label"]] * count)
    return np.array(epoch_groups), np.array(epoch_labels)


# ── Argumenty / katalogi ──────────────────────────────────────────────────

def parse_arguments():
    parser = argparse.ArgumentParser(description="Preprocess EEG data for model training.")
    parser.add_argument("--derived", action="store_true",
                        help="Use derived (preprocessed) data from data/ds004504/derivatives/")
    parser.add_argument("--n-folds", type=int, default=5, help="Number of folds for Stratified K-Fold")
    parser.add_argument('--groups', type=unique_sorted_string, default="ACF")
    return parser.parse_args()


def setup_directories(is_derived, groups):
    suffix = f"_{groups}"
    if is_derived:
        prep_dir = PROJECT_ROOT / f"preprocessed_data_derived{suffix}"
        print(f"Tryb: DERIVED (ds004504) | Grupy: {groups}")
    else:
        prep_dir = PROJECT_ROOT / f"preprocessed_data{suffix}"
        print(f"Tryb: RAW | Grupy: {groups}")
    os.makedirs(prep_dir, exist_ok=True)
    return str(prep_dir)


# ── Main ──────────────────────────────────────────────────────────────────

def main():
    args = parse_arguments()
    print(f"Preprocessing groups: {args.groups}")

    # Łączenie z ds003490 wymaga raw ds004504 (parytet referencji/montażu); derived nie ma P.
    is_derived = args.derived
    if "P" in args.groups and is_derived:
        print("UWAGA: --derived zignorowane dla grup z P (łączenie ds003490 wymaga raw).")
        is_derived = False

    prep_dir = setup_directories(is_derived, args.groups)

    recordings, subject_to_label, subject_to_recordings = build_manifest(args.groups, is_derived)

    tmp_dir = os.path.join(prep_dir, "tmp")
    os.makedirs(tmp_dir, exist_ok=True)

    subject_stats = preprocess_all(recordings, tmp_dir, is_derived)

    valid_recordings = [r for r in recordings if r["rec_id"] in subject_stats]
    if not valid_recordings:
        print("ERROR: brak poprawnie przetworzonych nagrań. Koniec.")
        return

    rec_to_subject = {r["rec_id"]: r["subject_id"] for r in valid_recordings}
    epoch_groups, epoch_labels = create_epoch_arrays(valid_recordings, subject_stats)

    sgkf = StratifiedGroupKFold(n_splits=args.n_folds, shuffle=True, random_state=42)
    for fold, (train_val_idx, test_idx) in enumerate(sgkf.split(epoch_labels, epoch_labels, epoch_groups)):
        print(f"\n{'='*40}\nFold {fold}\n{'='*40}")
        fold_dir = os.path.join(prep_dir, f"fold_{fold}")
        os.makedirs(fold_dir, exist_ok=True)

        train_subjects = np.unique(epoch_groups[train_val_idx])
        test_subjects = np.unique(epoch_groups[test_idx])
        for name, subjs in [("Train", train_subjects), ("Test", test_subjects)]:
            labs = np.array([subject_to_label[s] for s in subjs])
            uniq, cnt = np.unique(labs, return_counts=True)
            print(f"  {name}: {len(subjs)} osób -> { {LABEL_NAMES.get(u, u): c for u, c in zip(uniq, cnt)} }")

        # Rozwiń osoby do ich nagrań (PD: 2 sesje)
        train_recs = [rid for s in train_subjects for rid in subject_to_recordings[s] if rid in subject_stats]
        test_recs = [rid for s in test_subjects for rid in subject_to_recordings[s] if rid in subject_stats]

        build_split_memmap("train", train_recs, rec_to_subject, subject_stats, prep_dir, fold_dir)
        build_split_memmap("test", test_recs, rec_to_subject, subject_stats, prep_dir, fold_dir)
        print(f"\nFold {fold} zapisany.")

    shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
