"""Simple CNN baseline to test if data can be learned."""
import torch
import torch.nn as nn
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent / "src"))

from models.base import EEGLazyDataset
from utils import N_CLASSES, augment_eeg

class SimpleCNN(nn.Module):
    def __init__(self, n_channels=19, n_classes=3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(n_channels, 32, kernel_size=31, stride=4, padding=15),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=15, stride=4, padding=7),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
        self.classifier = nn.Linear(64, n_classes)

    def forward(self, x):
        # x: (batch, seq_len, channels) → (batch, channels, seq_len)
        x = x.permute(0, 2, 1)
        x = self.features(x)
        x = x.squeeze(-1)
        x = self.classifier(x)
        return x

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load real data
prep_dir = Path("preprocessed_data_derived/fold_0")
train_dataset = EEGLazyDataset(
    str(prep_dir / "train_X.npy"),
    str(prep_dir / "train_y.npy")
)

# Get 64 balanced samples
indices = []
for label in range(3):
    label_indices = [i for i in range(len(train_dataset)) if train_dataset.y[i] == label]
    indices.extend(label_indices[:20])  # 20 per class = 60 samples
indices = indices[:64]

batch_X = torch.stack([train_dataset[i][0] for i in indices]).to(device)
batch_y = torch.stack([train_dataset[i][1] for i in indices]).to(device)

print(f"Batch shape: {batch_X.shape}")
print(f"Class distribution: {torch.unique(batch_y, return_counts=True)[1].tolist()}")

model = SimpleCNN(n_channels=19, n_classes=N_CLASSES).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

print("\nTraining simple CNN on 64 balanced samples...")
print("=" * 60)

for epoch in range(1000):
    optimizer.zero_grad()

    batch_X_aug = augment_eeg(batch_X)
    logits = model(batch_X_aug)
    loss = criterion(logits, batch_y)

    loss.backward()
    optimizer.step()

    if epoch % 100 == 0:
        acc = (logits.argmax(dim=1) == batch_y).float().mean().item()
        print(f"Epoch {epoch:3d}: Loss={loss.item():.4f}, Acc={acc:.1%}")

print("\nIf loss drops to ~0 and acc to 100% → DATA CAN BE LEARNED")
print("If loss stuck at ~1.1 and acc at ~33% → DATA CANNOT BE LEARNED OR IS CORRUPTED")
