"""Check if training data is balanced and not corrupted."""
import torch
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent / "src"))

from models.base import EEGLazyDataset
from utils import LABEL_NAMES

# Load actual training data
prep_dir = Path("preprocessed_data_derived/fold_0")
train_dataset = EEGLazyDataset(
    str(prep_dir / "train_X.npy"),
    str(prep_dir / "train_y.npy")
)

print(f"Dataset size: {len(train_dataset)}")
print(f"X shape: {train_dataset.X.shape}")
print(f"y shape: {train_dataset.y.shape}")

# Check a few samples
print("\n=== First 10 samples ===")
for i in range(10):
    x, y = train_dataset[i]
    print(f"Sample {i}: label={y.item()} ({LABEL_NAMES[y.item()]}), "
          f"shape={x.shape}, min={x.min():.3f}, max={x.max():.3f}, "
          f"mean={x.mean():.3f}, std={x.std():.3f}")

# Check label distribution
unique, counts = np.unique(train_dataset.y, return_counts=True)
print(f"\n=== Label distribution ===")
for u, c in zip(unique, counts):
    print(f"  {LABEL_NAMES[u]}: {c} ({c/len(train_dataset)*100:.1f}%)")

# Compute class weights
class_counts = np.bincount(train_dataset.y)
class_weights = len(train_dataset) / (3 * class_counts)
print(f"\n=== Class weights (for loss) ===")
for i, w in enumerate(class_weights):
    print(f"  {LABEL_NAMES[i]}: {w:.4f}")

# Simulate WeightedRandomSampler
from torch.utils.data import WeightedRandomSampler, DataLoader

sample_weights = class_weights[train_dataset.y]
sampler = WeightedRandomSampler(
    weights=sample_weights,
    num_samples=len(train_dataset),
    replacement=True
)
loader = DataLoader(train_dataset, batch_size=64, sampler=sampler, num_workers=0)

print(f"\n=== First 5 batches from weighted sampler ===")
for batch_idx, (batch_x, batch_y) in enumerate(loader):
    if batch_idx >= 5:
        break
    unique_labels, counts = torch.unique(batch_y, return_counts=True)
    dist = {LABEL_NAMES[u.item()]: c.item() for u, c in zip(unique_labels, counts)}
    print(f"Batch {batch_idx}: {dist}")

print("\nExpected: each batch should have roughly balanced classes")
print("If all batches have only 1 class → weighted sampler not working!")
