import torch
import torch.nn as nn
from models.base import PositionalEncoding

class TransformerCNNCLS(nn.Module):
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
        # ... [Keep your temporal_embedding, spatial_mixer, and downsample blocks exactly the same] ...
        
        # NEW: Initialize a learnable classification token
        # Shape: (1 batch, 1 token, d_model features)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dropout=0.4,
            activation='gelu',
            dim_feedforward=256,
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
        # x shape: (batch, seq_len, n_channels)
        x = x.permute(0, 2, 1)       
        x = self.temporal_embedding(x)
        x = self.spatial_mixer(x)
        x = self.downsample(x)       
        x = x.permute(0, 2, 1)       
        
        # 1. Apply positional encoding to the raw time blocks first
        x = self.pos_encoder(x)
        
        # 2. NEW: Expand the CLS token to match the current batch size
        # If batch_size=256, cls_tokens shape becomes (256, 1, d_model)
        cls_tokens = self.cls_token.expand(x.shape[0], -1, -1)
        
        # 3. NEW: Prepend the CLS token to the front of your timeline sequence
        # Shape changes from (batch, 250, d_model) to (batch, 251, d_model)
        x = torch.cat((cls_tokens, x), dim=1)
        
        # 4. Pass the combined sequence through the Transformer
        x = self.transformer(x)
        
        # 5. NEW: Instead of x.mean(dim=1), slice out ONLY the CLS token (index 0)
        # This token now holds the custom-aggregated timeline representation
        x = x[:, 0, :] 
        
        x = self.norm(x)
        x = self.classifier(x)
        return x