import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

import mne
from models.base import EEGLazyDataset

from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.parent

fold_id = 0
data_path = PROJECT_ROOT / "preprocessed_data_derived"
fold_dir = data_path / f"fold_{fold_id}"

X_path = fold_dir / "train_X.npy"
y_path = fold_dir / "train_y.npy"

LABEL_NAMES = {
    0: "Alzheimer's",
    1: "FTD",
    2: "Healthy"
}

FS = 500

BANDS = {
    "DELTA": (0.5, 4),
    "THETA": (4, 8),
    "ALPHA": (8, 13),
}

# ─────────────────────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────────────────────
dataset = EEGLazyDataset(X_path, y_path)

X_list, y_list = [], []
for i in range(len(dataset)):
    x, y = dataset[i]
    X_list.append(x.numpy())
    y_list.append(int(y.item()))

X = np.stack(X_list)   # (N, T, C)
y = np.array(y_list)

n_channels = X.shape[2]

montage = mne.channels.make_standard_montage("standard_1020")
ch_names = montage.ch_names[:n_channels]
info = mne.create_info(ch_names=ch_names, sfreq=FS, ch_types="eeg")
info.set_montage(montage)

# ─────────────────────────────────────────────────────────────
# BANDPOWER
# ─────────────────────────────────────────────────────────────
def bandpower(epoch, sfreq, band):
    fmin, fmax = band
    fft = np.fft.rfft(epoch, axis=0)
    freqs = np.fft.rfftfreq(epoch.shape[0], d=1/sfreq)

    power = np.abs(fft) ** 2
    idx = (freqs >= fmin) & (freqs <= fmax)

    return power[idx].mean(axis=0)  # (channels,)

# ─────────────────────────────────────────────────────────────
# COLLECT FEATURES
# ─────────────────────────────────────────────────────────────
band_features = []
labels = []

psd_store = {0: [], 1: [], 2: []}
conn_store = {0: [], 1: [], 2: []}

for xi, yi in zip(X, y):

    # band features (for ML + t-SNE)
    feat = []
    for b in BANDS.values():
        feat.append(bandpower(xi, FS, b))
    feat = np.concatenate(feat)
    band_features.append(feat)
    labels.append(yi)

    # PSD (Welch-like via FFT)
    fft = np.abs(np.fft.rfft(xi, axis=0)) ** 2
    psd_store[yi].append(fft.mean(axis=1))

    # connectivity (simple correlation)
    conn = np.corrcoef(xi.T)
    conn_store[yi].append(conn)

band_features = np.array(band_features)
labels = np.array(labels)

# ─────────────────────────────────────────────────────────────
# PLOT 1 — PSD PER CLASS
# ─────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

for cls in [0, 1, 2]:
    psd = np.mean(psd_store[cls], axis=0)
    freqs = np.fft.rfftfreq(X.shape[1], 1/FS)

    axes[cls].plot(freqs, psd)
    axes[cls].set_title(LABEL_NAMES[cls])
    axes[cls].set_xlim(1, 40)
    axes[cls].set_xlabel("Hz")
    axes[cls].set_ylabel("Power")

plt.suptitle("Mean PSD per Class")
plt.tight_layout()
plt.show()

# ─────────────────────────────────────────────────────────────
# PLOT 2 — CONNECTIVITY MATRICES
# ─────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for cls in [0, 1, 2]:
    conn = np.mean(conn_store[cls], axis=0)

    im = axes[cls].imshow(conn, cmap="viridis", vmin=-1, vmax=1)
    axes[cls].set_title(LABEL_NAMES[cls])

plt.suptitle("Mean EEG Connectivity (Correlation)")
plt.colorbar(im, ax=axes, shrink=0.7)
plt.tight_layout()
plt.show()

# ─────────────────────────────────────────────────────────────
# PLOT 3 — t-SNE EMBEDDING
# ─────────────────────────────────────────────────────────────
X_scaled = StandardScaler().fit_transform(band_features)

Z = TSNE(n_components=2, perplexity=30, random_state=42).fit_transform(X_scaled)

plt.figure(figsize=(6, 5))
scatter = plt.scatter(Z[:, 0], Z[:, 1], c=labels, cmap="tab10", s=10)
plt.legend(handles=scatter.legend_elements()[0], labels=LABEL_NAMES.values())
plt.title("t-SNE of Bandpower Features")
plt.show()

# ─────────────────────────────────────────────────────────────
# PLOT 4 — TOPOMAP (mean band example: ALPHA)
# ─────────────────────────────────────────────────────────────
alpha_maps = []

for xi in X:
    alpha = bandpower(xi, FS, BANDS["ALPHA"])
    alpha_maps.append(alpha)

alpha_maps = np.array(alpha_maps)

fig, axes = plt.subplots(1, 3, figsize=(12, 4))

for cls in [0, 1, 2]:
    avg_topo = alpha_maps[labels == cls].mean(axis=0)

    mne.viz.plot_topomap(
        avg_topo,
        info,
        axes=axes[cls],
        show=False,
        cmap="RdBu_r",
        sensors=False
    )
    axes[cls].set_title(LABEL_NAMES[cls])

plt.suptitle("Alpha Band Topomap (Mean)")
plt.tight_layout()
plt.show()

# ─────────────────────────────────────────────────────────────
print("Done: PSD + Connectivity + t-SNE + Topomap")