"""Test if model can overfit on a single batch (sanity check)."""
import torch
import torch.nn as nn
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from models import get_model
from utils import N_CLASSES

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Create model
model = get_model(
    "transformer_spatial_graph",
    n_channels=19,
    d_model=64,
    n_heads=4,
    n_classes=N_CLASSES
).to(device)

# Create dummy batch: (batch=8, seq_len=2000, n_channels=19)
batch_X = torch.randn(8, 2000, 19).to(device)
batch_y = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1], dtype=torch.long).to(device)

# Loss with class weights
class_weights = torch.tensor([0.7979, 1.4304, 0.9546]).to(device)
criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

print("Training for 50 iterations on 1 batch...")
print("Expected: loss should drop significantly (overfitting)")
print()

for i in range(50):
    optimizer.zero_grad()

    # Forward pass
    logits = model(batch_X)
    loss = criterion(logits, batch_y)

    # Backward pass
    loss.backward()

    # Check gradients
    total_grad_norm = sum(p.grad.data.norm(2).item()**2 for p in model.parameters() if p.grad is not None)**0.5

    # Update
    optimizer.step()

    if i % 10 == 0:
        preds = logits.argmax(dim=1)
        acc = (preds == batch_y).float().mean().item()
        print(f"Iter {i:3d} | Loss: {loss.item():.4f} | Acc: {acc:.1%} | Grad norm: {total_grad_norm:.4f}")

print("\nIf loss doesn't drop and accuracy doesn't improve → GRADIENT FLOW PROBLEM")
print("If loss drops to ~0 and accuracy to 100% → MODEL IS OK")
