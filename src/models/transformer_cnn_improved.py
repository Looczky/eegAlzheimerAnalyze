import torch
import torch.nn as nn
from models.base import PositionalEncoding

class ImprovedEEGTransformerWithCNN(nn.Module):
    """
    Optimized Hybrid CNN + Transformer for EEG classification.
    Separates temporal and spatial features, downsamples sequence lengths,
    and scales representation capacity.
    """
    def __init__(self, n_channels, d_model=64, n_heads=4, n_classes=3):
        super().__init__()
        
        # 1. Depthwise Temporal Conv: Process time frequency *per channel independently*
        # Uses groups=n_channels to prevent channel mixing early on
        self.temporal_embedding = nn.Sequential(
            nn.Conv1d(
                in_channels=n_channels,
                out_channels=n_channels * 2,
                kernel_size=31, # Larger kernel captures lower frequencies (e.g. Delta/Theta)
                padding=15,
                groups=n_channels,
                bias=False
            ),
            nn.BatchNorm1d(n_channels * 2),
            nn.GELU()
        )
        
        # 2. Spatial Conv: Mixes the channel configurations together 
        self.spatial_mixer = nn.Sequential(
            nn.Conv1d(
                in_channels=n_channels * 2,
                out_channels=d_model,
                kernel_size=1, # Pointwise combination of channels
                bias=False
            ),
            nn.BatchNorm1d(d_model),
            nn.GELU()
        )
        
        # 3. Downsampling: Reduces sequence length (1000 -> 250) to ease Transformer memory/overfitting
        self.downsample = nn.AvgPool1d(kernel_size=4)
        
        # 4. Transformer Architecture
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,       # Increased to 64
            nhead=n_heads,         # Increased to 4 (64 / 4 = 16-dim per head, much healthier)
            dropout=0.4,           # Sightly higher dropout for noise resistance
            activation='gelu',
            dim_feedforward=256,   # Scaled proportionally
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
        # x shape assumed: (batch, seq_len, n_channels)
        x = x.permute(0, 2, 1)       # (batch, n_channels, seq_len)
        
        x = self.temporal_embedding(x)
        x = self.spatial_mixer(x)
        x = self.downsample(x)       # New shape: (batch, d_model, seq_len // 4)
        
        x = x.permute(0, 2, 1)       # (batch, downsampled_seq_len, d_model)
        x = self.pos_encoder(x)
        
        x = self.transformer(x)
        x = x.mean(dim=1)            # Global average pooling over the timeline
        x = self.norm(x)
        x = self.classifier(x)
        return x