"""
Shared building blocks used by all EEG model architectures.
"""

import math
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset


class EEGLazyDataset(Dataset):
    """Memory-mapped EEG dataset that reads data directly from disk.

    Uses numpy mmap_mode='r' so RAM usage stays near zero regardless of
    dataset size.
    """

    def __init__(self, x_path, y_path):
        # mmap_mode='r' maps files directly to virtual memory. RAM usage stays near 0.
        self.X = np.load(x_path, mmap_mode='r')
        self.y = np.load(y_path)  # Labels are tiny, keeping them in RAM is safe

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        # Data is read directly from your SSD right when the DataLoader requests it
        x_sample = torch.tensor(self.X[idx], dtype=torch.float32)
        y_sample = torch.tensor(self.y[idx], dtype=torch.long)
        return x_sample, y_sample


class PositionalEncoding(nn.Module):
    """Standard sinusoidal positional encoding for Transformer inputs."""

    def __init__(self, d_model, max_len=5000):
        super().__init__()

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(0, d_model, 2) *
            (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]
