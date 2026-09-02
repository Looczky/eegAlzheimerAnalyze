import torch
import torch.nn as nn
from models.base import PositionalEncoding

class SqueezeExcitation1D(nn.Module):
    """Dynamically weighs EEG channels based on global temporal context."""
    def __init__(self, channels, reduction=4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(channels, channels // reduction, bias=False),
            nn.GELU(),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        # b: batch, c: channels, t: time
        b, c, _ = x.size()
        w = self.fc(x).view(b, c, 1)
        return x * w

class MultiScaleTemporalConv(nn.Module):
    """Extracts both slow (Delta/Theta) and fast (Alpha/Beta) EEG oscillations."""
    def __init__(self, n_channels, out_channels):
        super().__init__()
        # Split out_channels across 3 different temporal resolutions
        path_channels = out_channels // 3
        rem = out_channels % 3
        
        # Short kernel for Beta/Gamma
        self.short_conv = nn.Conv1d(n_channels, path_channels, kernel_size=7, padding=3, groups=n_channels, bias=False)
        # Medium kernel for Alpha/Theta
        self.med_conv = nn.Conv1d(n_channels, path_channels, kernel_size=25, padding=12, groups=n_channels, bias=False)
        # Long kernel for Delta slowing (Crucial for Alzheimer's)
        self.long_conv = nn.Conv1d(n_channels, path_channels + rem, kernel_size=57, padding=28, groups=n_channels, bias=False)
        
    def forward(self, x):
        return torch.cat([self.short_conv(x), self.med_conv(x), self.long_conv(x)], dim=1)


class EnhancedTransformerCNNCLS(nn.Module):
    def __init__(self, n_channels, d_model=64, n_heads=2, n_classes=3, input_pool_k=4):
        super().__init__()
        # input_pool decymuje surowy sygnał PRZED konwolucją. Dobrane pod 500 Hz
        # (AvgPool(4) → 125 Hz efektywne). Dla danych 128 Hz ustaw input_pool_k=1,
        # inaczej Nyquist spada do 16 Hz i znikają beta/gamma.
        self.input_pool = (nn.AvgPool1d(kernel_size=input_pool_k, stride=input_pool_k)
                           if input_pool_k > 1 else nn.Identity())
        
        self.temporal_embedding = nn.Sequential(
            MultiScaleTemporalConv(n_channels, n_channels * 3),
            nn.BatchNorm1d(n_channels * 3),
            nn.GELU(),
            nn.Dropout1d(0.2)
        )
        
        self.channel_attention = SqueezeExcitation1D(n_channels * 3)

        self.spatial_mixer = nn.Sequential(
            nn.Conv1d(
                in_channels=n_channels * 3,
                out_channels=d_model,
                kernel_size=1, 
                bias=False
            ),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.Dropout1d(0.2)
        )

        self.downsample = nn.Conv1d(
            in_channels=d_model, 
            out_channels=d_model, 
            kernel_size=4,         
            stride=2,               
            padding=1,            
            bias=False
        )
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dropout=0.3,
            activation='gelu',
            dim_feedforward=256,
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.norm = nn.LayerNorm(d_model)
        
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(d_model, n_classes)
        )
        self.pos_encoder = PositionalEncoding(d_model)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        
        x = self.input_pool(x)
        
        x = self.temporal_embedding(x)
        x = self.channel_attention(x)
        x = self.spatial_mixer(x)
        x = self.downsample(x)       
        
        x = x.permute(0, 2, 1)
        
        cls_tokens = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        
        x = self.pos_encoder(x)
        x = self.transformer(x)
        
        x = x[:, 0, :] 
        
        x = self.norm(x)
        x = self.classifier(x)
        return x