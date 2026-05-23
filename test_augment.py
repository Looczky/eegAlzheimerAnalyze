"""Test if model can overfit WITH augmentation (like in real training)."""
import torch
import torch.nn as nn
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from models import get_model
from utils import N_CLASSES, augment_eeg

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = get_model(
    "transformer_spatial_graph",
    n_channels=19,
    d_model=64,
    n_heads=4,
    n_classes=N_CLASSES
).to(device)

batch_X = torch.randn(8, 2000, 19).to(device)
batch_y = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1], dtype=torch.long).to(device)

class_weights = torch.tensor([0.7979, 1.4304, 0.9546]).to(device)
criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)

print("Test 1: WITHOUT augmentation (baseline)")
print("=" * 50)
for i in range(20):
    optimizer.zero_grad()
    logits = model(batch_X)
    loss = criterion(logits, batch_y)
    loss.backward()
    optimizer.step()
    if i % 5 == 0:
        acc = (logits.argmax(dim=1) == batch_y).float().mean().item()
        print(f"Iter {i:2d}: Loss={loss.item():.4f}, Acc={acc:.1%}")

print("\n\nTest 2: WITH augmentation (like real training)")
print("=" * 50)

# Reset model and optimizer
model = get_model(
    "transformer_spatial_graph",
    n_channels=19,
    d_model=64,
    n_heads=4,
    n_classes=N_CLASSES
).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)

for i in range(20):
    optimizer.zero_grad()

    # Apply augmentation (like in train_epoch)
    batch_X_aug = augment_eeg(batch_X)

    logits = model(batch_X_aug)
    loss = criterion(logits, batch_y)
    loss.backward()
    optimizer.step()
    if i % 5 == 0:
        acc = (logits.argmax(dim=1) == batch_y).float().mean().item()
        print(f"Iter {i:2d}: Loss={loss.item():.4f}, Acc={acc:.1%}")

print("\nComparison:")
print("  Without aug: loss should drop significantly")
print("  With aug: if loss doesn't drop → AUGMENTATION BREAKS LEARNING")
