"""Test if model can overfit on REAL training data."""
import torch
import torch.nn as nn
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from models import get_model
from models.base import EEGLazyDataset
from utils import N_CLASSES, augment_eeg

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load REAL training data
prep_dir = Path("preprocessed_data_derived/fold_0")
train_dataset = EEGLazyDataset(
    str(prep_dir / "train_X.npy"),
    str(prep_dir / "train_y.npy")
)

# Take first 16 samples (balanced: 6 A, 6 F, 4 C approximately)
indices = list(range(16))
batch_X = torch.stack([train_dataset[i][0] for i in indices]).to(device)
batch_y = torch.stack([train_dataset[i][1] for i in indices]).to(device)

print(f"Batch X shape: {batch_X.shape}")
print(f"Batch y: {batch_y.tolist()}")
unique, counts = torch.unique(batch_y, return_counts=True)
print(f"Class distribution in batch: {dict(zip(unique.tolist(), counts.tolist()))}")

model = get_model(
    "transformer_cnn_cls",
    n_channels=19,
    d_model=64,
    n_heads=2,
    n_classes=N_CLASSES
).to(device)

class_weights = torch.tensor([0.7979, 1.4304, 0.9546]).to(device)
criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.0)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

print("\n" + "="*60)
print("Testing with REAL EEG data")
print("="*60)

for i in range(50):
    optimizer.zero_grad()

    # Apply augmentation like in training
    batch_X_aug = augment_eeg(batch_X)

    logits = model(batch_X_aug)
    loss = criterion(logits, batch_y)
    loss.backward()
    optimizer.step()

    if i % 10 == 0:
        preds = logits.argmax(dim=1)
        acc = (preds == batch_y).float().mean().item()
        print(f"Iter {i:2d}: Loss={loss.item():.4f}, Acc={acc:.1%}")

print("\nIf loss drops and accuracy improves → DATA IS FINE")
print("If loss stuck at ~1.0, acc at ~33% → SOMETHING WRONG WITH REAL DATA OR MODEL")
