"""
EEG Preprocessing Pipeline.

Handles both raw and derived data via the --derived flag.

Usage:
    python preprocess.py              # Process raw data → preprocessed_data/
    python preprocess.py --derived    # Process derived data → preprocessed_data_derived/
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
from sklearn.model_selection import train_test_split, StratifiedGroupKFold

warnings.filterwarnings("ignore", category=RuntimeWarning, module="mne_bids")

PROJECT_ROOT = Path(__file__).parent.parent

# Label mapping: A (Alzheimer's) = 0, F (Frontotemporal Dementia) = 1, C (Healthy Control) = 2
GROUP_TO_LABEL = {"A": 0, "F": 1, "C": 2}
LABEL_NAMES = {0: "Alzheimer's (A)", 1: "FTD (F)", 2: "Healthy (C)"}


# ── Per-subject processing ────────────────────────────────────────────────

def process_and_save_temp(subj, subject_to_label, bids_root, prep_dir):
    """Processes a single subject, cleans artifacts, normalizes individually, and saves."""
    subj_clean = subj.replace("sub-", "")
    bids_path = BIDSPath(subject=subj_clean, task="eyesclosed", root=bids_root, datatype="eeg")

    raw = read_raw_bids(bids_path, verbose=False)
    raw.load_data(verbose=False)
    raw.filter(1., 40., verbose=False)
    raw.notch_filter(50, verbose=False)
    raw.set_eeg_reference("average", verbose=False)

    # 1. ADD ARTIFACT REJECTION (Crucial if running raw data)
    # Automatically drops 2-second windows containing massive voltage spikes (>150 microvolts)
    epochs = mne.make_fixed_length_epochs(raw, duration=2.0, overlap=1.0, preload=True, verbose=False)
    epochs.drop_bad(reject=dict(eeg=150e-6), verbose=False)
    
    X = epochs.get_data(verbose=False)  # Shape: (epochs, channels, time)
    X = X.transpose(0, 2, 1)            # Shape: (epochs, time, channels)

    # 2. FIX THE NORMALIZATION (Z-score each channel *individually per subject*)
    # Computes mean/std across this specific subject's epochs and time-steps
    subj_mean = X.mean(axis=(0, 1), keepdims=True)
    subj_std = X.std(axis=(0, 1), keepdims=True) + 1e-8
    X = (X - subj_mean) / subj_std

    label = subject_to_label[subj]
    y = np.full(len(X), label, dtype=np.int64)

    # Save temporary file
    x_temp_path = os.path.join(prep_dir, f"tmp_{subj}_X.npy")
    y_temp_path = os.path.join(prep_dir, f"tmp_{subj}_y.npy")
    np.save(x_temp_path, X.astype(np.float32))
    np.save(y_temp_path, y)

    return len(X), X.shape[1], X.shape[2]


# ── Split builder ─────────────────────────────────────────────────────────

def build_split_memmap(split_name, subjects, subject_stats, prep_dir, fold_dir):
    """Build a memory-mapped .npy file for one data split (train/val/test) using preprocessed data."""
    print(f"\n--- Building {split_name} Split ---")

    meta_records = []
    total_epochs = 0
    time_steps, n_channels = None, None

    # Step 1: Gather subject statistics
    for subj in subjects:
        if subj not in subject_stats:
            continue
        epochs_count, t_steps, chs = subject_stats[subj]
        if time_steps is None:
            time_steps, n_channels = t_steps, chs

        meta_records.append((subj, epochs_count))
        total_epochs += epochs_count

    if total_epochs == 0:
        print(f"WARNING: No data for {split_name} split!")
        return None, None

    # Step 2: Create a master Memory Map file on disk
    x_final_path = os.path.join(fold_dir, f"{split_name}_X.npy")
    y_final_path = os.path.join(fold_dir, f"{split_name}_y.npy")

    # This acts as an empty container allocated directly on your SSD
    X_master = np.lib.format.open_memmap(
        x_final_path, mode='w+', dtype='float32',
        shape=(total_epochs, time_steps, n_channels)
    )

    y_master = np.zeros(total_epochs, dtype=np.int64)

    # Step 3: Stream temporary data chunks into the master container
    current_idx = 0
    for subj, epochs_count in meta_records:
        x_temp_path = os.path.join(prep_dir, "tmp", f"tmp_{subj}_X.npy")
        y_temp_path = os.path.join(prep_dir, "tmp", f"tmp_{subj}_y.npy")

        X_master[current_idx:current_idx + epochs_count] = np.load(x_temp_path)
        y_master[current_idx:current_idx + epochs_count] = np.load(y_temp_path)

        current_idx += epochs_count

    np.save(y_final_path, y_master)
    X_master.flush()  # Secure save to disk

    # Print per-class epoch counts for this split
    unique, counts = np.unique(y_master, return_counts=True)
    dist = {LABEL_NAMES.get(u, u): c for u, c in zip(unique, counts)}
    print(f"Saved {split_name} dataset. Shape: {X_master.shape} | Label dist: {dist}")

    return x_final_path, y_final_path


# ── Main ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Preprocess EEG data for model training.")
    parser.add_argument("--derived", action="store_true",
                        help="Use derived (preprocessed) data from data/ds004504/derivatives/")
    parser.add_argument("--n-folds", type=int, default=5,
                        help="Number of folds for Stratified K-Fold")
    args = parser.parse_args()

    # Select paths based on --derived flag
    if args.derived:
        bids_root = os.path.join(PROJECT_ROOT, "data", "ds004504", "derivatives")
        prep_dir = os.path.join(PROJECT_ROOT, "preprocessed_data_derived")
        print("Mode: DERIVED data (from derivatives/)")
    else:
        bids_root = os.path.join(PROJECT_ROOT, "data", "ds004504")
        prep_dir = os.path.join(PROJECT_ROOT, "preprocessed_data")
        print("Mode: RAW data")

    # participants.tsv is always in the root dataset directory
    meta_path = os.path.join(PROJECT_ROOT, "data", "ds004504", "participants.tsv")
    os.makedirs(prep_dir, exist_ok=True)

    meta = pd.read_csv(meta_path, sep="\t")

    # Map the Group column directly to numeric labels
    meta["label"] = meta["Group"].map(GROUP_TO_LABEL)

    # Drop any subjects without a recognized group
    unknown = meta[meta["label"].isna()]
    if len(unknown) > 0:
        print(f"WARNING: Dropping {len(unknown)} subjects with unknown Group: {unknown['participant_id'].tolist()}")
        meta = meta.dropna(subset=["label"])
    meta["label"] = meta["label"].astype(int)

    print("\n--- Dataset Label Distribution ---")
    for label_val, name in LABEL_NAMES.items():
        count = (meta["label"] == label_val).sum()
        print(f"  {name}: {count} subjects")
    print(f"  Total: {len(meta)} subjects")
    print("-" * 40)

    # Prepare subjects and labels for K-Fold
    subjects = np.array(meta["participant_id"].tolist())
    labels = np.array(meta["label"].tolist())
    subject_to_label = dict(zip(subjects, labels))

    # --- Preprocess ALL subjects once to get epoch counts ---
    tmp_dir = os.path.join(prep_dir, "tmp")
    os.makedirs(tmp_dir, exist_ok=True)

    print("\n--- Preprocessing all subjects to determine epoch counts ---")
    subject_stats = {}
    for subj in subjects:
        try:
            epochs_count, t_steps, chs = process_and_save_temp(subj, subject_to_label, bids_root, tmp_dir)
            subject_stats[subj] = (epochs_count, t_steps, chs)
            print(f"Preprocessed {subj} ({epochs_count} epochs)")
        except Exception as e:
            print(f"ERROR Skipping {subj}: {e}")
        gc.collect()

    valid_subjects = list(subject_stats.keys())
    if not valid_subjects:
        print("ERROR: No valid subjects processed. Exiting.")
        return

    # Build epoch-level arrays for StratifiedGroupKFold
    epoch_groups = []
    epoch_labels = []
    for subj in valid_subjects:
        count = subject_stats[subj][0]
        label = subject_to_label[subj]
        epoch_groups.extend([subj] * count)
        epoch_labels.extend([label] * count)
    
    epoch_groups = np.array(epoch_groups)
    epoch_labels = np.array(epoch_labels)

    sgkf = StratifiedGroupKFold(n_splits=args.n_folds, shuffle=True, random_state=42)

    for fold, (train_val_idx, test_idx) in enumerate(sgkf.split(epoch_labels, epoch_labels, epoch_groups)):
        print(f"\n{'='*40}")
        print(f"Processing Fold {fold}")
        print(f"{'='*40}")

        fold_dir = os.path.join(prep_dir, f"fold_{fold}")
        os.makedirs(fold_dir, exist_ok=True)

        # Map back from epoch indices to unique subjects
        train_val_subjects_fold = np.unique(epoch_groups[train_val_idx])
        test_subjects = np.unique(epoch_groups[test_idx])
        
        train_val_labels_fold = np.array([subject_to_label[s] for s in train_val_subjects_fold])
        test_labels = np.array([subject_to_label[s] for s in test_subjects])

        # Split train_val into train and val (80% train, 20% val of the remaining)
        train_subjects, val_subjects, train_labels, val_labels = train_test_split(
            train_val_subjects_fold, train_val_labels_fold, test_size=0.20, random_state=42, stratify=train_val_labels_fold
        )

        # Report split composition (subject-level labels)
        for name, subjs, labs in [("Train", train_subjects, train_labels),
                                  ("Val", val_subjects, val_labels),
                                  ("Test", test_subjects, test_labels)]:
            unique, counts = np.unique(labs, return_counts=True)
            dist = {LABEL_NAMES.get(u, u): c for u, c in zip(unique, counts)}
            print(f"  {name}: {len(subjs)} subjects -> {dist}")

        # Build the disk files using the preprocessed data
        train_x_path, train_y_path = build_split_memmap("train", train_subjects, subject_stats, prep_dir, fold_dir)
        val_x_path, val_y_path = build_split_memmap("val", val_subjects, subject_stats, prep_dir, fold_dir)
        test_x_path, test_y_path = build_split_memmap("test", test_subjects, subject_stats, prep_dir, fold_dir)
        print(f"\nFold {fold} data successfully saved to disk!")

        # Normalization
        print("\n--- Computing normalization statistics ---")
        X_train = np.load(train_x_path, mmap_mode='r')

        mean = X_train.mean(axis=(0, 1), keepdims=True)
        std = X_train.std(axis=(0, 1), keepdims=True)
        std = std + 1e-8

        np.save(os.path.join(fold_dir, "mean.npy"), mean)
        np.save(os.path.join(fold_dir, "std.npy"), std)

        print("Mean shape:", mean.shape)
        print("Std shape:", std.shape)

        print(f"Normalization for fold {fold} complete.")

        # Just to double check normalization on the training set
        X_train = np.load(train_x_path, mmap_mode='r')
        print(f"Post-norm Mean (close to 0): {X_train.mean(axis=(0, 1)).mean()}")
        print(f"Post-norm Std (close to 1): {X_train.std(axis=(0, 1)).mean()}")

    # Clean up tmp directory
    shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()