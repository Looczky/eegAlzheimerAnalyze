import torch 
import torch.nn as nn

class TA(nn.Module):
    def __init__(self, n_channels=19, n_layers = 2, n_classes = 3, *args, **kwargs):
        super().__init__()

        k = 64
        input_time_len = 2000
        time_after_conv = input_time_len - 25 + 1
        self.m = (time_after_conv - 75) // 15 + 1

        # 1. Convolutional Front-End (With added normalization and activations)
        self.temporal_conv = nn.Conv2d(1, k, (1, 25), (1, 1))
        self.spatial_conv = nn.Conv2d(k, k, (n_channels, 1), (1, 1))
        
        self.bn = nn.BatchNorm2d(k)
        self.activation = nn.ELU()
        
        self.avg_pooling = nn.AvgPool2d(kernel_size=(1, 75), stride=(1, 15))
        self.conv_dropout = nn.Dropout(0.5)

        # 2. Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=k,               
            nhead=4,                 
            dim_feedforward=k * 4,   
            batch_first=True,        
            dropout=0.5
        )
        self.self_attention_blocks = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        # 3. Classifier Module
        self.classifier = nn.Sequential(
            nn.Flatten(),            
            nn.Linear(self.m * k, 256),
            nn.GELU(),
            nn.Dropout(0.3),  # Added a small dropout here to prevent overfitting on the dense layer
            nn.Linear(256, n_classes)
        )

    def forward(self, x):
        # input: x(batch, time, channel)
        x = x.permute(0, 2, 1) # (batch, channel, time)
        x = x.unsqueeze(1)     # (batch, 1, channel, time)
        
        # Extract features with non-linearities intact
        x = self.temporal_conv(x)
        x = self.spatial_conv(x)
        x = self.bn(x)
        x = self.activation(x)
        x = self.avg_pooling(x)
        x = self.conv_dropout(x)

        # Rearrange to tokens: (batch, k, 1, m) -> (batch, m, k)
        x = x.squeeze(2)
        x = x.permute(0, 2, 1)

        # Attention & Classification
        x = self.self_attention_blocks(x)
        x = self.classifier(x)

        return x