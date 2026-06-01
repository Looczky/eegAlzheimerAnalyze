"""
OT — uproszczony transformer EEG (czysty rewrite AF_transformer).

Założenia te same co w AFTransformer (frontend konwolucyjny → patche → token CLS →
encoder → głowa), ale bez redundancji:
  * jeden, konfigurowalny `drop_p` przewleczony wszędzie (brak zahardkodowanego 0.5,
    brak zdublowanych dropoutów po sublayerach),
  * jeden stopień downsamplingu czasu (AvgPool zachowuje moc sygnału — istotne dla TAR),
  * jawna normalizacja wejścia, brak martwego kodu.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


# ── 1. Positional Encoding (uczona) ────────────────────────────────────────────

class LearnablePositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 3000):
        super().__init__()
        self.pe = nn.Embedding(max_len, d_model)

    def forward(self, x: Tensor) -> Tensor:
        positions = torch.arange(x.size(1), device=x.device)
        return x + self.pe(positions).unsqueeze(0)


# ── 2. Patch Embedding ──────────────────────────────────────────────────────────

class PatchEmbedding(nn.Module):
    """
    Surowy EEG (batch, seq_len, n_channels) → sekwencja patchy (batch, n_patches, d_model)
    z doklejonym z przodu tokenem CLS.
    """
    def __init__(self,
                 n_channels: int = 19,
                 d_model: int    = 64,
                 pool: int       = 8,
                 emb_mult: int   = 2,
                 drop_p: float   = 0.2):
        super().__init__()
        hidden = n_channels * emb_mult
        self.projection = nn.Sequential(
            # Jawna normalizacja wejścia (po kanałach).
            nn.BatchNorm1d(n_channels),
            # Temporalnie: depthwise conv — niezależny filtr na każdy kanał.
            nn.Conv1d(n_channels, hidden, kernel_size=15,
                      padding=7, groups=n_channels, bias=False),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
            # Przestrzennie: pointwise conv 1×1 — miks kanałów do d_model.
            nn.Conv1d(hidden, d_model, kernel_size=1, bias=False),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            # Jeden stopień downsamplingu; AvgPool zachowuje moc sygnału (TAR).
            nn.AvgPool1d(kernel_size=pool, stride=pool),
            nn.Dropout1d(drop_p),
        )
        self.cls_token   = nn.Parameter(torch.randn(1, 1, d_model))
        self.pos_encoder = LearnablePositionalEncoding(d_model)

    def forward(self, x: Tensor) -> Tensor:
        # x: (batch, seq_len, n_channels)
        x = x.permute(0, 2, 1)           # (batch, n_channels, seq_len)
        x = self.projection(x)           # (batch, d_model, n_patches)
        x = x.permute(0, 2, 1)           # (batch, n_patches, d_model)

        cls_tokens = self.cls_token.expand(x.size(0), -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)   # (batch, n_patches+1, d_model)
        x = self.pos_encoder(x)
        return x


# ── 3. Multi-Head Attention ──────────────────────────────────────────────────────

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, drop_p: float):
        super().__init__()
        assert d_model % num_heads == 0, "d_model musi być podzielne przez num_heads"
        self.num_heads = num_heads
        self.qkv       = nn.Linear(d_model, d_model * 3)
        self.proj      = nn.Linear(d_model, d_model)
        self.proj_drop = nn.Dropout(drop_p)
        self.attn_drop = drop_p

    def forward(self, x: Tensor) -> Tensor:
        B, N, D = x.shape
        H = self.num_heads
        # (B, N, 3D) → 3 × (B, H, N, d_head)
        qkv = self.qkv(x).reshape(B, N, 3, H, D // H).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Skalowanie i dropout uwagi wbudowane; dropout aktywny tylko w trybie train.
        out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.attn_drop if self.training else 0.0
        )
        out = out.transpose(1, 2).reshape(B, N, D)
        return self.proj_drop(self.proj(out))


# ── 4. Feed-Forward ──────────────────────────────────────────────────────────────

class FeedForward(nn.Sequential):
    def __init__(self, d_model: int, expansion: int = 4, drop_p: float = 0.2):
        super().__init__(
            nn.Linear(d_model, expansion * d_model),
            nn.GELU(),
            nn.Dropout(drop_p),
            nn.Linear(expansion * d_model, d_model),
        )


# ── 5. Encoder Block (pre-norm, bez zdublowanych dropoutów) ─────────────────────

class EncoderBlock(nn.Module):
    def __init__(self,
                 d_model: int,
                 num_heads: int  = 4,
                 drop_p: float   = 0.2,
                 expansion: int  = 4):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn  = MultiHeadAttention(d_model, num_heads, drop_p)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn   = FeedForward(d_model, expansion, drop_p)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


# ── 6. Classification Head ─────────────────────────────────────────────────────

class ClassificationHead(nn.Sequential):
    def __init__(self, d_model: int, n_classes: int):
        super().__init__(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, n_classes),
        )


# ── 7. Full Model ──────────────────────────────────────────────────────────────

class OT(nn.Module):
    def __init__(self,
                 n_channels: int = 19,
                 d_model: int    = 64,
                 depth: int      = 2,
                 n_heads: int    = 4,
                 n_classes: int  = 2,
                 drop_p: float   = 0.2,
                 expansion: int  = 4,
                 pool: int       = 8,
                 emb_mult: int   = 2):
        super().__init__()
        self.patch_embedding = PatchEmbedding(
            n_channels, d_model, pool=pool, emb_mult=emb_mult, drop_p=drop_p
        )
        self.transformer = nn.Sequential(*[
            EncoderBlock(d_model, num_heads=n_heads, drop_p=drop_p, expansion=expansion)
            for _ in range(depth)
        ])
        self.head = ClassificationHead(d_model, n_classes)

    def forward(self, x: Tensor) -> Tensor:
        # x: (batch, seq_len, n_channels)
        x = self.patch_embedding(x)   # (batch, n_patches+1, d_model)
        x = self.transformer(x)       # (batch, n_patches+1, d_model)
        x = x[:, 0]                   # token CLS → (batch, d_model)
        x = self.head(x)              # (batch, n_classes)
        return x


# ── Sanity check ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    model = OT(n_channels=19, d_model=64, depth=2, n_heads=4, n_classes=2)
    dummy = torch.randn(8, 2000, 19)   # (batch, seq_len, channels)
    out   = model(dummy)
    print("Output shape:", out.shape)  # oczekiwane (8, 2)
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable params: {total:,}")
