import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from torch import Tensor
from einops.layers.torch import Reduce


# ── 1. Positional Encoding ─────────────────────────────────────────────────────

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.pe[:, :x.size(1)]
    
class LearnablePositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 3000):
        super().__init__()
        self.pe = nn.Embedding(max_len, d_model)

    def forward(self, x: Tensor) -> Tensor:
        positions = torch.arange(x.size(1), device=x.device)
        return x + self.pe(positions).unsqueeze(0)


# ── 2. Patch Embedding (your frontend, repackaged) ─────────────────────────────

class PatchEmbedding(nn.Module):
    """
    Converts raw EEG (batch, seq_len, n_channels) into a sequence of
    patch embeddings (batch, n_patches, d_model), then prepends a CLS token.
    """
    def __init__(self, n_channels: int = 19, d_model: int = 32, input_pool_k: int = 4):
        super().__init__()
        # AvgPool decymuje surowy sygnał. Dobrane pod 500 Hz; dla 128 Hz użyj
        # input_pool_k=1, inaczej Nyquist=16 Hz wycina beta/gamma.
        self.projection = nn.Sequential(
            (nn.AvgPool1d(kernel_size=input_pool_k, stride=input_pool_k)
             if input_pool_k > 1 else nn.Identity()),
            # Temporal: depthwise conv over each channel independently
            nn.Conv1d(n_channels, n_channels * 2, kernel_size=15,
                      padding=7, groups=n_channels, bias=False),
            nn.BatchNorm1d(n_channels * 2),
            nn.GELU(),
            # Spatial: mix all channels down to d_model
            nn.Conv1d(n_channels * 2, d_model, kernel_size=1, bias=False),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Dropout1d(0.3),
        )
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))
        self.pos_encoder = LearnablePositionalEncoding(d_model)

    def forward(self, x: Tensor) -> Tensor:
        # x: (batch, seq_len, n_channels)
        x = x.permute(0, 2, 1)          # (batch, n_channels, seq_len)
        x = self.projection(x)           # (batch, d_model, n_patches)
        x = x.permute(0, 2, 1)          # (batch, n_patches, d_model)

        cls_tokens = self.cls_token.expand(x.size(0), -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)  # (batch, n_patches+1, d_model)
        x = self.pos_encoder(x)
        return x


# ── 3. Residual wrapper ────────────────────────────────────────────────────────

class ResidualAdd(nn.Module):
    def __init__(self, fn: nn.Module):
        super().__init__()
        self.fn = fn

    def forward(self, x: Tensor, **kwargs) -> Tensor:
        return x + self.fn(x, **kwargs)


# ── 4. Feed-Forward Block ──────────────────────────────────────────────────────

class FeedForwardBlock(nn.Sequential):
    def __init__(self, d_model: int, expansion: int = 4, drop_p: float = 0.5):
        super().__init__(
            nn.Linear(d_model, expansion * d_model),
            nn.GELU(),
            nn.Dropout(drop_p),
            nn.Linear(expansion * d_model, d_model),
        )


# ── 5. Multi-Head Attention ────────────────────────────────────────────────────

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float):
        super().__init__()
        self.num_heads = num_heads
        self.queries   = nn.Linear(d_model, d_model)
        self.keys      = nn.Linear(d_model, d_model)
        self.values    = nn.Linear(d_model, d_model)
        self.att_drop  = nn.Dropout(dropout)
        self.proj      = nn.Linear(d_model, d_model)
        self.scale     = (d_model // num_heads) ** 0.5

    def forward(self, x: Tensor) -> Tensor:
        B, N, _ = x.shape
        H = self.num_heads

        def split_heads(t):
            return t.view(B, N, H, -1).transpose(1, 2)  # (B, H, N, d)

        q = split_heads(self.queries(x))
        k = split_heads(self.keys(x))
        v = split_heads(self.values(x))

        att = F.softmax((q @ k.transpose(-2, -1)) / self.scale, dim=-1)
        att = self.att_drop(att)

        out = (att @ v).transpose(1, 2).reshape(B, N, -1)
        return self.proj(out)


# ── 6. Transformer Encoder Block ──────────────────────────────────────────────

class TransformerEncoderBlock(nn.Sequential):
    def __init__(self,
                 d_model: int,
                 num_heads: int  = 2,
                 drop_p: float   = 0.5,
                 expansion: int  = 4):
        super().__init__(
            ResidualAdd(nn.Sequential(
                nn.LayerNorm(d_model),
                MultiHeadAttention(d_model, num_heads, drop_p),
                nn.Dropout(drop_p),
            )),
            ResidualAdd(nn.Sequential(
                nn.LayerNorm(d_model),
                FeedForwardBlock(d_model, expansion, drop_p),
                nn.Dropout(drop_p),
            )),
        )


# ── 7. Transformer Encoder (stack of blocks) ──────────────────────────────────

class TransformerEncoder(nn.Sequential):
    def __init__(self, depth: int, d_model: int, **kwargs):
        super().__init__(
            *[TransformerEncoderBlock(d_model, **kwargs) for _ in range(depth)]
        )


# ── 8. Classification Head ─────────────────────────────────────────────────────

class ClassificationHead(nn.Sequential):
    def __init__(self, d_model: int, n_classes: int):
        super().__init__(
            # Use only the CLS token (index 0) — sliced before this in forward()
            nn.LayerNorm(d_model),
            nn.Linear(d_model, n_classes),
        )


# ── 9. Full Model ──────────────────────────────────────────────────────────────

class AFTransformer(nn.Module):
    def __init__(self,
                 n_channels: int = 19,
                 d_model: int    = 32,
                 depth: int      = 2,
                 n_heads: int  = 2,
                 n_classes: int  = 2,
                 drop_p: float   = 0.3,
                 expansion: int  = 4,
                 input_pool_k: int = 4):
        super().__init__()
        self.patch_embedding = PatchEmbedding(n_channels, d_model, input_pool_k=input_pool_k)
        self.transformer     = TransformerEncoder(depth, d_model,
                                                  num_heads=n_heads,
                                                  drop_p=drop_p,
                                                  expansion=expansion)
        self.head            = ClassificationHead(d_model, n_classes)

    def forward(self, x: Tensor) -> Tensor:
        # x: (batch, seq_len, n_channels)
        x = self.patch_embedding(x)   # (batch, n_patches+1, d_model)
        x = self.transformer(x)       # (batch, n_patches+1, d_model)
        x = x[:, 0]                   # CLS token → (batch, d_model)
        x = self.head(x)              # (batch, n_classes)
        return x


# ── Quick sanity check ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    model = AFTransformer(n_channels=19, d_model=64, depth=2, n_heads=4, n_classes=2)
    dummy = torch.randn(8, 256, 19)   # (batch, seq_len, channels)
    out   = model(dummy)
    print("Output shape:", out.shape) # expect (8, 2)
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable params: {total:,}")