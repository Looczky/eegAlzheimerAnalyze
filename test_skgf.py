from sklearn.model_selection import StratifiedGroupKFold
import numpy as np

# Suppose we have 3 subjects, with different number of epochs
subjects = ['sub-01', 'sub-02', 'sub-03', 'sub-04', 'sub-05', 'sub-06']
subject_labels = {'sub-01': 0, 'sub-02': 0, 'sub-03': 1, 'sub-04': 1, 'sub-05': 2, 'sub-06': 2}
subject_counts = {'sub-01': 100, 'sub-02': 10, 'sub-03': 50, 'sub-04': 50, 'sub-05': 80, 'sub-06': 20}

epoch_groups = []
epoch_labels = []

for subj in subjects:
    count = subject_counts[subj]
    epoch_groups.extend([subj] * count)
    epoch_labels.extend([subject_labels[subj]] * count)

sgkf = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=42)
for i, (train_idx, test_idx) in enumerate(sgkf.split(epoch_labels, epoch_labels, epoch_groups)):
    train_groups = set(np.array(epoch_groups)[train_idx])
    test_groups = set(np.array(epoch_groups)[test_idx])
    print(f"Fold {i}:")
    print(f"  Train: {train_groups}")
    print(f"  Test:  {test_groups}")
