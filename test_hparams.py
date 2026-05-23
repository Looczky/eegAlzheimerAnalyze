"""Test different hyperparameters to find working settings."""
import torch
import torch.nn as nn
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from models import get_model
from utils import N_CLASSES, augment_eeg

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

batch_X = torch.randn(8, 2000, 19).to(device)
batch_y = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1], dtype=torch.long).to(device)

class_weights = torch.tensor([0.7979, 1.4304, 0.9546]).to(device)
criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)

configs = [
    ("CURRENT (lr=3e-4, wd=1e-2)", 3e-4, 1e-2),
    ("Higher LR (lr=1e-3, wd=1e-2)", 1e-3, 1e-2),
    ("Higher LR (lr=1e-2, wd=1e-2)", 1e-2, 1e-2),
    ("No weight decay (lr=1e-3, wd=0)", 1e-3, 0),
]

for config_name, lr, wd in configs:
    print(f"\n{'='*60}")
    print(f"Testing: {config_name}")
    print(f"{'='*60}")

    model = get_model(
        "transformer_spatial_graph",
        n_channels=19,
        d_model=64,
        n_heads=4,
        n_classes=N_CLASSES
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    losses = []
    accs = []

    for i in range(20):
        optimizer.zero_grad()
        batch_X_aug = augment_eeg(batch_X)
        logits = model(batch_X_aug)
        loss = criterion(logits, batch_y)
        loss.backward()
        optimizer.step()

        acc = (logits.argmax(dim=1) == batch_y).float().mean().item()
        losses.append(loss.item())
        accs.append(acc)

        if i % 5 == 0:
            print(f"  Iter {i:2d}: Loss={loss.item():.4f}, Acc={acc:.1%}")

    final_loss = losses[-1]
    initial_loss = losses[0]
    loss_improvement = (initial_loss - final_loss) / initial_loss * 100

    print(f"\n  ✓ Loss improvement: {loss_improvement:.1f}%")
    print(f"  ✓ Initial acc: {accs[0]:.1%}, Final acc: {accs[-1]:.1%}")

    if loss_improvement > 20:
        print(f"  ✓✓ THIS CONFIG WORKS!")
