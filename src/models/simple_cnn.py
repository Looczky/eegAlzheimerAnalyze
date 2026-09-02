import torch.nn as nn


class SimpleCNN(nn.Module):
    """Simple CNN baseline - proven to learn on EEG data."""

    def __init__(self, n_channels=19, d_model=None, n_heads=None, n_classes=3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(n_channels, 32, kernel_size=31, stride=4, padding=15),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=15, stride=4, padding=7),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
        self.classifier = nn.Sequential(
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, n_classes)
        )

    def forward(self, x):
        # x: (batch, seq_len, channels) → (batch, channels, seq_len)
        x = x.permute(0, 2, 1)
        x = self.features(x)
        x = x.squeeze(-1)
        x = self.classifier(x)
        return x
