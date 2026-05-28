import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from utils import EEGAugment
from models.base import EEGLazyDataset

PROJECT_ROOT = Path(__file__).parent.parent

# ── Load one sample ────────────────────────────────────────────────────────────
group   = "AF"
fold_id = 0

data_path = PROJECT_ROOT / f'preprocessed_data_derived_{group}'
fold_dir  = data_path / f"fold_{fold_id}"

dataset = EEGLazyDataset(fold_dir / "train_X.npy", fold_dir / "train_y.npy")
x0, y0  = dataset[0]
x0      = x0.unsqueeze(0).float()   # (1, time, channels)

augmentor = (
    EEGAugment()
    .with_gaussian_noise(p=1.0, std=0.1)
    .with_channel_dropout(p=1.0)
    .with_time_shift(p=1.0)
    .with_ft_surrogate(p=1.0)
    .with_time_reverse(p=1.0)
    .with_channel_shuffle(p=1.0)
    .build()
)

CHANNEL = 0

augmentations = {
    "Gaussian Noise"  : lambda x: augmentor.gaussian_noise(x.clone()),
    "Channel Dropout" : lambda x: augmentor.channel_dropout(x.clone()),
    "Time Shift"      : lambda x: augmentor.time_shift(x.clone()),
    "FT Surrogate"    : lambda x: augmentor.ft_surrogate(x.clone()),
    "Time Reverse"    : lambda x: augmentor.time_reverse(x.clone()),
    "Channel Shuffle" : lambda x: augmentor.channel_shuffle(x.clone()),  # heatmap below
}

# ── Plot ───────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(len(augmentations), 2, figsize=(14, len(augmentations) * 3))
fig.suptitle(f"Sample label={y0.item()}  |  Channel {CHANNEL}  |  Each Augmentation Isolated",
             fontsize=13, fontweight='bold')

original = x0[0, :, CHANNEL].numpy()

for i, (name, aug_fn) in enumerate(augmentations.items()):
    x_aug = aug_fn(x0)
    after = x_aug[0, :, CHANNEL].numpy()

    # Before (always a line plot)
    axes[i, 0].plot(original, linewidth=0.8, color='steelblue')
    axes[i, 0].set_title("Original")
    axes[i, 0].set_ylabel(name, fontsize=10, fontweight='bold')

    # After — heatmap for channel shuffle, line plot for everything else
    if name == "Channel Shuffle":
        axes[i, 1].imshow(x_aug[0].T.numpy(), aspect='auto', cmap='RdBu_r')
        axes[i, 1].set_title("After Channel Shuffle (all channels)")
        axes[i, 1].set_ylabel("Channel")
    else:
        axes[i, 1].plot(after,    linewidth=0.8, color='tomato',    label='augmented')
        axes[i, 1].plot(original, linewidth=0.5, color='steelblue', alpha=0.3, label='original')
        axes[i, 1].set_title(f"After {name}")
        axes[i, 1].legend(fontsize=8)

    diff = np.abs(after - original)
    print(f"{name:20s} | max_diff={diff.max():.5f} | mean_diff={diff.mean():.5f}")

for ax in axes.flat:
    ax.set_xlabel("Time steps")
    ax.label_outer()

plt.tight_layout()
plt.savefig("augment_types_check.png", dpi=150)
plt.show()
print("Saved to augment_types_check.png")