import numpy as np
from collections import Counter

y = np.load("/home/luki/Documents/projects/eegAlzheimerAnalyze/preprocessed_data_derived/fold_0/train_y.npy")


print("Shape:", y.shape)
print("First samples:", y[:10])

# Count class occurrences
counts = Counter(y)

print("\nClass distribution:")
for cls, count in sorted(counts.items()):
    print(f"Class {cls}: {count}")

# Percentages
total = len(y)

print("\nPercentages:")
for cls, count in sorted(counts.items()):
    print(f"Class {cls}: {100 * count / total:.2f}%")