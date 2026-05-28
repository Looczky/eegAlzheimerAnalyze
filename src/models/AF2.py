import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class PositionalEncoding(nn.Module):
    """Injects sequence order information into the tokens."""
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x shape: (Batch, Seq_Len, d_model)
        return x + self.pe[:, :x.size(1), :]

class SqueezeExcitation1D(nn.Module):
    """Dynamically weighs EEG channels based on global temporal context."""
    def __init__(self, channels, reduction=4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool1d(1), # Safe here: averaging features (which are post-ReLU/GELU), not raw waves
            nn.Flatten(),
            nn.Linear(channels, channels // reduction, bias=False),
            nn.GELU(),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _ = x.size()
        w = self.fc(x).view(b, c, 1)
        return x * w

class MultiScaleTemporalConv(nn.Module):
    """Extracts both slow (Delta/Theta) and fast (Alpha/Beta) EEG oscillations."""
    def __init__(self, n_channels, out_channels):
        super().__init__()
        path_channels = out_channels // 3
        rem = out_channels % 3
        
        # Depthwise Convolutions (groups=n_channels) treat each electrode independently
        self.short_conv = nn.Conv1d(n_channels, path_channels, kernel_size=7, padding=3, groups=n_channels, bias=False)
        self.med_conv = nn.Conv1d(n_channels, path_channels, kernel_size=25, padding=12, groups=n_channels, bias=False)
        self.long_conv = nn.Conv1d(n_channels, path_channels + rem, kernel_size=57, padding=28, groups=n_channels, bias=False)
        
    def forward(self, x):
        return torch.cat([self.short_conv(x), self.med_conv(x), self.long_conv(x)], dim=1)

class AF2(nn.Module):
    def __init__(self, n_channels=19, d_model=64, n_heads=4, n_classes=2):
        super().__init__()
        
        # Replaced AvgPool with MaxPool to preserve wave peaks while compressing sequence length
        self.input_pool = nn.MaxPool1d(kernel_size=4, stride=4)
        
        # Feature Extraction
        self.temporal_embedding = nn.Sequential(
            MultiScaleTemporalConv(n_channels, n_channels * 3),
            nn.BatchNorm1d(n_channels * 3),
            nn.GELU(),
            nn.Dropout1d(0.2)
        )
        
        # Channel Attention
        self.channel_attention = SqueezeExcitation1D(n_channels * 3)

        # Mix spatial channels into standard Transformer dimension
        self.spatial_mixer = nn.Sequential(
            nn.Conv1d(n_channels * 3, d_model, kernel_size=1, bias=False),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.Dropout1d(0.2)
        )

        # Further downsample the sequence length to save memory and increase receptive field
        self.downsample = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=4, stride=2, padding=1, bias=False),
            nn.MaxPool1d(kernel_size=2, stride=2)
        )
        
        # Transformer Setup
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))
        self.pos_encoder = PositionalEncoding(d_model)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dropout=0.3,
            activation='gelu',
            dim_feedforward=d_model * 4,
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.norm = nn.LayerNorm(d_model)
        
        # Classification Head (Cross-Entropy)
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(d_model // 2, n_classes)
        )
        
        # Contrastive Projection Head (SupCon)
        self.proj_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, 32) # Projects down to 32D space for clustering
        )

    def forward(self, x):
        # Ensure Input is (Batch, Channels, Time)
        if x.shape[-1] == 19:  
            x = x.transpose(1, 2)
            
        x = self.input_pool(x)
        x = self.temporal_embedding(x)
        x = self.channel_attention(x)
        x = self.spatial_mixer(x)
        x = self.downsample(x)       
        
        # Swap back to (Batch, Time, Channels) for Transformer
        x = x.transpose(1, 2)
        
        # Prepend [CLS] token
        cls_tokens = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        
        x = self.pos_encoder(x)
        x = self.transformer(x)
        
        # Extract the [CLS] token (represents the whole sequence)
        cls_out = x[:, 0, :] 
        cls_out = self.norm(cls_out)
        
        # Dual outputs for SupCon + CE Loss
        logits = self.classifier(cls_out)
        proj = F.normalize(self.proj_head(cls_out), dim=1)
        
        return logits, proj