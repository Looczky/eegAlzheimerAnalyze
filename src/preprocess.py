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
warnings.filterwarnings("ignore", category=RuntimeWarning, message="The data contains 'boundary' events")

PROJECT_ROOT = Path(__file__).parent.parent

# Label mapping: A (Alzheimer's) = 0, F (Frontotemporal Dementia) = 1, C (Healthy Control) = 2
GROUP_TO_LABEL = {"A": 0, "F": 1, "C": 2}
LABEL_NAMES = {0: "Alzheimer's (A)", 1: "FTD (F)", 2: "Healthy (C)"}


class EEGAugment:
    def __init__(self):
        pass

    def gaussian_noise(self, x, std=0.02):
        noise = np.random.normal(0, std, size=x.shape)
        return x + noise

    def time_shift(self, x, shift_max=25):
        shift = np.random.randint(-shift_max, shift_max)
        return np.roll(x, shift, axis=0)

    def channel_dropout(self, x, drop_prob=0.1):
        x = x.copy()
        n_channels = x.shape[-1]

        mask = np.random.rand(n_channels) < drop_prob
        x[:, mask] = 0

        return x

    def spectral_augment(self, x, scale_std=0.05):
        Xf = np.fft.rfft(x, axis=0)

        scale = np.random.normal(1.0, scale_std, size=Xf.shape)
        Xf *= scale

        return np.fft.irfft(Xf, n=x.shape[0], axis=0)

    def __call__(self, x):

        if np.random.rand() < 0.5:
            x = self.gaussian_noise(x)

        if np.random.rand() < 0.5:
            x = self.time_shift(x)

        if np.random.rand() < 0.3:
            x = self.channel_dropout(x)

        if np.random.rand() < 0.3:
            x = self.spectral_augment(x)

        return x.astype(np.float32)


# Instantiate the augmentor once globally for training data augmentation
augmentor = EEGAugment()


# ── Per-subject processing ────────────────────────────────────────────────

def process_and_save_temp(subj, subject_to_label, bids_root, prep_dir, is_derived):
    """Processes a single subject, cleans artifacts, normalizes individually, and saves."""
    subj_clean = subj.replace("sub-", "")
    bids_path = BIDSPath(subject=subj_clean, task="eyesclosed", root=bids_root, datatype="eeg")

    raw = read_raw_bids(bids_path, verbose=False)
    raw.load_data(verbose=False)

    # Rename boundary events to bad_boundary so epochs overlapping them are automatically rejected
    if len(raw.annotations) > 0:
        new_descriptions = [('bad_boundary' if d == 'boundary' else d) for d in raw.annotations.description]
        raw.set_annotations(mne.Annotations(
            onset=raw.annotations.onset,
            duration=raw.annotations.duration,
            description=new_descriptions,
            orig_time=raw.annotations.orig_time
        ))
    
    if not is_derived:
        raw.filter(1., 40., verbose=False)
        raw.notch_filter(50, verbose=False)
        raw.set_eeg_reference("average", verbose=False)

    epochs = mne.make_fixed_length_epochs(raw, duration=4.0, overlap=0.0, preload=True, verbose=False)
    if not is_derived:
            epochs.drop_bad(reject=dict(eeg=150e-6), verbose=False)
        
    X = epochs.get_data(verbose=False)  # Shape: (epochs, channels, time)
    X = X.transpose(0, 2, 1)            # Shape: (epochs, time, channels)

    # --- NEW: Epoch-wise and Channel-wise Z-scoring ---
    # axis=1 is the time dimension. We want the mean and std of each channel, for each epoch independently.
    mean = X.mean(axis=1, keepdims=True)
    std = X.std(axis=1, keepdims=True) + 1e-8
    X = (X - mean) / std
    # --------------------------------------------------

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

    is_train = (split_name == "train")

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

    # if is_train:
    #     total_epochs *= 2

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

        x_data = np.load(x_temp_path)
        y_data = np.load(y_temp_path)

        X_master[current_idx:current_idx + epochs_count] = x_data
        y_master[current_idx:current_idx + epochs_count] = y_data
        current_idx += epochs_count

        # if is_train:
        #     x_aug = np.zeros_like(x_data)
        #     for i in range(len(x_data)):
        #         x_aug[i] = augmentor(x_data[i])
        #     X_master[current_idx:current_idx + epochs_count] = x_aug
        #     y_master[current_idx:current_idx + epochs_count] = y_data
        #     current_idx += epochs_count

    np.save(y_final_path, y_master)
    X_master.flush()  # Secure save to disk

    # Print per-class epoch counts for this split
    unique, counts = np.unique(y_master, return_counts=True)
    dist = {LABEL_NAMES.get(u, u): c for u, c in zip(unique, counts)}
    print(f"Saved {split_name} dataset. Shape: {X_master.shape} | Label dist: {dist}")

    return x_final_path, y_final_path


# ── Pipeline Functions ────────────────────────────────────────────────────

def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Preprocess EEG data for model training.")
    parser.add_argument("--derived", action="store_true",
                        help="Use derived (preprocessed) data from data/ds004504/derivatives/")
    parser.add_argument("--n-folds", type=int, default=5,
                        help="Number of folds for Stratified K-Fold")
    return parser.parse_args()


def setup_directories(is_derived):
    """Set up input and output directories based on the derived flag."""
    if is_derived:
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
    
    return bids_root, prep_dir, meta_path


def load_participant_metadata(meta_path):
    """Load and filter participant metadata, returning subject lists and labels."""
    meta = pd.read_csv(meta_path, sep="\t")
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
    labels = np.array(meta["label"].astype(int).tolist())
    subject_to_label = dict(zip(subjects, labels))
    
    return subjects, subject_to_label


def preprocess_all_subjects(subjects, subject_to_label, bids_root, tmp_dir, is_derived):
    """Preprocess all subjects to determine epoch counts and stream to temp files."""
    print("\n--- Preprocessing all subjects to determine epoch counts ---")
    subject_stats = {}
    for subj in subjects:
        try:
            epochs_count, t_steps, chs = process_and_save_temp(subj, subject_to_label, bids_root, tmp_dir, is_derived)
            subject_stats[subj] = (epochs_count, t_steps, chs)
            print(f"Preprocessed {subj} ({epochs_count} epochs)")
        except Exception as e:
            print(f"ERROR Skipping {subj}: {e}")
        gc.collect()
    return subject_stats


def create_epoch_arrays(valid_subjects, subject_stats, subject_to_label):
    """Create epoch-level arrays for StratifiedGroupKFold."""
    epoch_groups = []
    epoch_labels = []
    for subj in valid_subjects:
        count = subject_stats[subj][0]
        label = subject_to_label[subj]
        epoch_groups.extend([subj] * count)
        epoch_labels.extend([label] * count)
    
    return np.array(epoch_groups), np.array(epoch_labels)


def split_train_val_test(train_val_idx, test_idx, epoch_groups, subject_to_label):
    """Split indices into train, validation, and test sets by subject."""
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

    return train_subjects, val_subjects, test_subjects


def normalize_fold_data(train_x_path, val_x_path, test_x_path, fold_dir):
    """Compute global normalization statistics and apply to disk arrays."""
    print("\n--- Computing global normalization statistics ---")
    X_train_calc = np.load(train_x_path, mmap_mode='r')

    mean = X_train_calc.mean(axis=(0, 1), keepdims=True)
    std = X_train_calc.std(axis=(0, 1), keepdims=True) + 1e-8

    np.save(os.path.join(fold_dir, "mean.npy"), mean)
    np.save(os.path.join(fold_dir, "std.npy"), std)
    del X_train_calc # Clear reference

    print("Applying global normalization to disk arrays...")
    for path in [train_x_path, val_x_path, test_x_path]:
        if path and os.path.exists(path):
            # Open in r+ mode to allow writing directly back to the SSD memmap
            X_mmap = np.load(path, mmap_mode='r+')
            X_mmap[:] = (X_mmap - mean) / std
            X_mmap.flush() # Force save changes
            del X_mmap # Close file pointer

    # Double check the work
    X_train_check = np.load(train_x_path, mmap_mode='r')
    print(f"Post-norm Mean (should be ~0): {X_train_check.mean(axis=(0, 1)).mean()}")
    print(f"Post-norm Std (should be ~1): {X_train_check.std(axis=(0, 1)).mean()}")
    del X_train_check


# ── Main ──────────────────────────────────────────────────────────────────

def main():
    args = parse_arguments()
    bids_root, prep_dir, meta_path = setup_directories(args.derived)

    subjects, subject_to_label = load_participant_metadata(meta_path)

    # --- Preprocess ALL subjects once to get epoch counts ---
    tmp_dir = os.path.join(prep_dir, "tmp")
    os.makedirs(tmp_dir, exist_ok=True)

    subject_stats = preprocess_all_subjects(subjects, subject_to_label, bids_root, tmp_dir, args.derived)

    valid_subjects = list(subject_stats.keys())
    if not valid_subjects:
        print("ERROR: No valid subjects processed. Exiting.")
        return

    # Build epoch-level arrays for StratifiedGroupKFold
    epoch_groups, epoch_labels = create_epoch_arrays(valid_subjects, subject_stats, subject_to_label)

    sgkf = StratifiedGroupKFold(n_splits=args.n_folds, shuffle=True, random_state=42)

    for fold, (train_val_idx, test_idx) in enumerate(sgkf.split(epoch_labels, epoch_labels, epoch_groups)):
        print(f"\n{'='*40}")
        print(f"Processing Fold {fold}")
        print(f"{'='*40}")

        fold_dir = os.path.join(prep_dir, f"fold_{fold}")
        os.makedirs(fold_dir, exist_ok=True)

        train_subjects, val_subjects, test_subjects = split_train_val_test(
            train_val_idx, test_idx, epoch_groups, subject_to_label
        )


        # Build the disk files using the preprocessed data
        train_x_path, train_y_path = build_split_memmap("train", train_subjects, subject_stats, prep_dir, fold_dir)
        val_x_path, val_y_path = build_split_memmap("val", val_subjects, subject_stats, prep_dir, fold_dir)
        test_x_path, test_y_path = build_split_memmap("test", test_subjects, subject_stats, prep_dir, fold_dir)
        print(f"\nFold {fold} data successfully saved to disk!")

        # Normalization
        normalize_fold_data(train_x_path, val_x_path, test_x_path, fold_dir)
        
    # Clean up tmp directory
    shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()