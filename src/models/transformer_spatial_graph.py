import torch
import torch.nn as nn

class SpatialGraphTransformer(nn.Module):
    """
    Treats EEG channels as graph nodes, allowing the Transformer
    to learn cross-channel connectivity configurations rather than timelines.
    """
    def __init__(self, n_channels=19, seq_len=1000, d_model=64, n_heads=4, n_classes=3):
        super().__init__()
        
        # Temporal feature extractor per channel independently
        # Reduces a 1000 length sequence down to 125 features
        self.feature_extractor = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=32, kernel_size=31, stride=4, padding=15, bias=False),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Conv1d(in_channels=32, out_channels=d_model, kernel_size=15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1) # Collapses the time axis into a dense feature vector per channel
        )
        
        # Learnable channel embeddings (acting like spatial positional encodings)
        self.channel_embed = nn.Parameter(torch.randn(1, n_channels, d_model))
        
        # Transformer looks across CHANNELS (Nodes) instead of time
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dropout=0.3,
            dim_feedforward=256,
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=3)
        
        self.classifier = nn.Sequential(
            nn.Linear(d_model * n_channels, 128),
            nn.GELU(),
            nn.Dropout(0.4),
            nn.Linear(128, n_classes)
        )

    def forward(self, x):
        # x shape: (batch, seq_len, n_channels)
        batch_size, seq_len, n_channels = x.shape
        
        # Reshape to process each channel independently through the temporal CNN
        x = x.permute(0, 2, 1) # (batch, n_channels, seq_len)
        x = x.reshape(batch_size * n_channels, 1, seq_len) # (batch * n_channels, 1, seq_len)
        
        features = self.feature_extractor(x) # (batch * n_channels, d_model, 1)
        features = features.squeeze(-1).reshape(batch_size, n_channels, -1) # (batch, n_channels, d_model)
        
        # Add channel identity encodings
        features = features + self.channel_embed
        
        # Transformer computes cross-channel spatial attention (Data-driven functional graph)
        graph_features = self.transformer(features) # (batch, n_channels, d_model)
        
        # Flatten channels instead of averaging them to preserve spatial identity for FTD!
        graph_features = graph_features.reshape(batch_size, -1)
        
        return self.classifier(graph_features)