"""
EEGTransformer — Linear embedding + Transformer encoder.
"""

import torch.nn as nn
from models.base import PositionalEncoding


class EEGTransformer(nn.Module):
    """Vanilla Transformer for EEG classification.

    Projects raw channel values through a linear layer, adds positional
    encoding, then passes through a stack of Transformer encoder layers.
    Classification is performed on the mean-pooled sequence output.
    """

    def __init__(self, n_channels, d_model=32, n_heads=2, n_classes=3):
        super().__init__()
        self.embedding = nn.Linear(n_channels, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dropout=0.3,
            activation='gelu',
            dim_feedforward=128,
            batch_first=True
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
        x = self.embedding(x)
        x = self.pos_encoder(x)
        x = self.transformer(x)
        x = x.mean(dim=1)
        x = self.norm(x)
        x = self.classifier(x)
        return x
