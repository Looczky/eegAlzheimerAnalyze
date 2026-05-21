"""
EEGTransformerWithCNN — 1-D CNN embedding + Transformer encoder.
"""

import torch.nn as nn
from models.base import PositionalEncoding


class EEGTransformerWithCNN(nn.Module):
    """Hybrid CNN + Transformer for EEG classification.

    Uses a 1-D convolutional layer (with BatchNorm) to embed the raw EEG
    channels, then applies positional encoding and a Transformer encoder
    stack.  Classification is performed on the mean-pooled output.
    """

    def __init__(self, n_channels, d_model=32, n_heads=2, n_classes=3):
        super().__init__()
        self.conv_embedding = nn.Sequential(
            nn.Conv1d(in_channels=n_channels, out_channels=d_model, kernel_size=15, padding=7),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            # Optional: Add a MaxPool1d here to downsample the sequence length and save memory
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dropout=0.3,
            activation='gelu',
            dim_feedforward=128,
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=3)
        self.norm = nn.LayerNorm(d_model)
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(0.5),
            nn.Linear(d_model, n_classes)
        )
        self.pos_encoder = PositionalEncoding(d_model)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.conv_embedding(x)
        x = x.permute(0, 2, 1)
        x = self.pos_encoder(x)
        x = self.transformer(x)
        x = x.mean(dim=1)
        x = self.norm(x)
        x = self.classifier(x)
        return x
