"""Test if model actually uses input or outputs constant."""
import torch
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from models import get_model
from models.base import EEGLazyDataset
from utils import N_CLASSES

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load real data
prep_dir = Path("preprocessed_data_derived/fold_0")
train_dataset = EEGLazyDataset(
    str(prep_dir / "train_X.npy"),
    str(prep_dir / "train_y.npy")
)

model = get_model(
    "transformer_cnn_cls",
    n_channels=19,
    d_model=64,
    n_heads=2,
    n_classes=N_CLASSES
).to(device)

print("Testing if model uses input or outputs constant...")
print("=" * 60)

# Test 1: Same input twice
sample_x, sample_y = train_dataset[0]
batch_same = sample_x.unsqueeze(0).repeat(8, 1, 1).to(device)

with torch.no_grad():
    logits_same = model(batch_same)

print(f"\nTest 1: Same input repeated 8x")
print(f"  Logit std across batch: {logits_same.std(dim=0).mean().item():.6f}")
print(f"  Logits (first 3 samples):")
for i in range(3):
    print(f"    {i}: {logits_same[i].detach().cpu().numpy()}")

# Test 2: Different inputs
batch_diff = torch.stack([train_dataset[i][0] for i in range(8)]).to(device)

with torch.no_grad():
    logits_diff = model(batch_diff)

print(f"\nTest 2: Different inputs (samples 0-7)")
print(f"  Logit std across batch: {logits_diff.std(dim=0).mean().item():.6f}")
print(f"  Logits (first 3 samples):")
for i in range(3):
    print(f"    {i}: {logits_diff[i].detach().cpu().numpy()}")

print("\n" + "=" * 60)
if logits_same.std(dim=0).mean().item() < 0.001:
    print("⚠️  SAME INPUT → SAME OUTPUT (good)")
else:
    print("⚠️  SAME INPUT → DIFFERENT OUTPUT (model is adding noise)")

if logits_diff.std(dim=0).mean().item() > 0.01:
    print("✓ DIFFERENT INPUT → DIFFERENT OUTPUT (model learns)")
else:
    print("✗ DIFFERENT INPUT → SIMILAR OUTPUT (model ignores input!)")
