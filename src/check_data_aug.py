import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from utils import EEGAugment
from models.base import EEGLazyDataset

PROJECT_ROOT = Path(__file__).parent.parent
RESULTS_DIR  = PROJECT_ROOT / "analyze-data"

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
    .with_gaussian_noise(p=1.0, std=0.02)
    .with_channel_dropout(p=1.0, drop_prob=0.3)   # podbite do demonstracji (domyślnie 0.05)
    .with_time_shift(p=1.0)
    .with_ft_surrogate(p=1.0)
    .with_time_reverse(p=1.0)
    .with_sign_flip(p=1.0)
    .with_channel_shuffle(p=1.0)
    .build()
)

CHANNEL = 0

# Każda augmentacja: polska nazwa, funkcja oraz sposób wizualizacji.
#   kind="line"    – efekt widoczny w obrębie jednego kanału  → wykres liniowy
#   kind="heatmap" – efekt działa między kanałami             → mapa cieplna
augmentations = [
    ("Szum gaussowski",            lambda x: augmentor.gaussian_noise(x.clone()),  "line"),
    ("Przesunięcie w czasie",      lambda x: augmentor.time_shift(x.clone()),      "line"),
    ("FTSurrogate",                lambda x: augmentor.ft_surrogate(x.clone()),    "line"),
    ("Odwrócenie w czasie",        lambda x: augmentor.time_reverse(x.clone()),    "line"),
    ("Odbicie znaku",              lambda x: augmentor.sign_flip(x.clone()),       "line"),
    ("Wygaszanie kanałów",         lambda x: augmentor.channel_dropout(x.clone()), "heatmap"),
    ("Tasowanie kanałów",          lambda x: augmentor.channel_shuffle(x.clone()), "heatmap"),
]

# ── Plot ───────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(len(augmentations), 2, figsize=(14, len(augmentations) * 3))
fig.patch.set_facecolor("white")
fig.suptitle(
    "Wizualizacja wyników augmentacji na sygnale EEG",
    fontsize=13, fontweight='bold',
)

original = x0[0, :, CHANNEL].numpy()

for i, (name, aug_fn, kind) in enumerate(augmentations):
    x_aug = aug_fn(x0)
    after = x_aug[0, :, CHANNEL].numpy()

    if kind == "heatmap":
        # Lewa kolumna: oryginał (wszystkie kanały), prawa: po augmentacji
        vmax = np.abs(x0[0].numpy()).max()
        axes[i, 0].imshow(x0[0].T.numpy(), aspect='auto', cmap='RdBu_r',
                          vmin=-vmax, vmax=vmax)
        axes[i, 0].set_title("Oryginał (wszystkie kanały)")
        axes[i, 0].set_ylabel(name, fontsize=10, fontweight='bold')

        axes[i, 1].imshow(x_aug[0].T.numpy(), aspect='auto', cmap='RdBu_r',
                          vmin=-vmax, vmax=vmax)
        axes[i, 1].set_title(f"Po: {name} (wszystkie kanały)")

        # Tasowanie kanałów jest niewidoczne na surowej mapie (kanały są
        # skorelowane), więc obok dorysowujemy pasek z numerem kanału:
        # gładki gradient → po tasowaniu kolory są wymieszane.
        if name == "Tasowanie kanałów":
            before_arr, after_arr = x0[0].numpy(), x_aug[0].numpy()
            C = before_arr.shape[1]
            perm, used = np.empty(C, dtype=int), set()
            for j in range(C):
                for k in range(C):
                    if k not in used and np.array_equal(before_arr[:, k], after_arr[:, j]):
                        perm[j] = k
                        used.add(k)
                        break
            ids = np.arange(C).reshape(C, 1)
            for ax, strip in ((axes[i, 0], ids), (axes[i, 1], perm.reshape(C, 1))):
                bar = ax.inset_axes([1.012, 0, 0.035, 1])
                bar.imshow(strip, aspect='auto', cmap='viridis')
                bar.set_xticks([])
                bar.set_yticks([])
                bar.set_title("nr\nkan.", fontsize=6)
    else:
        axes[i, 0].plot(original, linewidth=0.8, color='steelblue')
        axes[i, 0].set_title("Oryginał")
        axes[i, 0].set_ylabel(name, fontsize=10, fontweight='bold')

        axes[i, 1].plot(after,    linewidth=0.8, color='tomato',    label='augmentacja')
        axes[i, 1].plot(original, linewidth=0.5, color='steelblue', alpha=0.3, label='oryginał')
        axes[i, 1].set_title(f"Po: {name}")
        axes[i, 1].legend(fontsize=8)

    diff = np.abs(x_aug[0].numpy() - x0[0].numpy())
    print(f"{name:28s} | max_diff={diff.max():.5f} | mean_diff={diff.mean():.5f}")

for ax in axes.flat:
    ax.set_xlabel("Próbki czasowe")
    ax.label_outer()

plt.tight_layout(rect=[0, 0, 1, 0.98])
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
out_path = RESULTS_DIR / "augment_types_check.png"
plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()
print(f"Zapisano do {out_path}")
