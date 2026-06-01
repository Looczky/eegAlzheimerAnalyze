"""
plot_fold_distributions.py

Loads label data from all CV folds and plots the class (group) distribution
for train / val / test splits on a single figure.

Usage:
    python plot_fold_distributions.py                        # auto-detects folds
    python plot_fold_distributions.py --n-folds 5
    python plot_fold_distributions.py --derived              # use preprocessed_data_derived/
    python plot_fold_distributions.py --output my_plot.png
    python plot_fold_distributions.py --counts              # show raw counts instead of %
"""

import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

# ── Mirrors the constants used in train.py ─────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.parent

LABEL_NAMES = {0: "HC", 1: "FTD", 2: "AD"}   # edit to match your utils.py
N_CLASSES   = len(LABEL_NAMES)

SPLIT_STYLES = {
    "train": {"color": "#4C8DFF", "hatch": ""},
    "val":   {"color": "#FF7043", "hatch": "//"},
    "test":  {"color": "#26C485", "hatch": "xx"},
}


# ── Helpers ────────────────────────────────────────────────────────────────────

def find_n_folds(data_root: Path) -> int:
    """Counts how many fold_N directories exist under data_root."""
    folds = sorted(data_root.glob("fold_*"))
    valid = [f for f in folds if f.is_dir()]
    if not valid:
        raise FileNotFoundError(f"No fold_* directories found under {data_root}")
    return len(valid)


def load_fold_distributions(data_root: Path, n_folds: int) -> list[dict]:
    """
    Returns a list of dicts, one per fold:
        {
          "fold": int,
          "train": np.ndarray of counts per class,
          "val":   np.ndarray of counts per class,
          "test":  np.ndarray of counts per class,
        }
    """
    records = []
    for fold_idx in range(n_folds):
        fold_path = data_root / f"fold_{fold_idx}"
        record = {"fold": fold_idx}

        for split in ("train", "val", "test"):
            y_path = fold_path / f"{split}_y.npy"
            if not y_path.exists():
                print(f"  [warn] Missing {y_path} — skipping split '{split}' for fold {fold_idx}")
                record[split] = None
                continue

            labels = np.load(y_path)
            counts = np.array(
                [np.sum(labels == cls) for cls in range(N_CLASSES)],
                dtype=float
            )
            record[split] = counts

        records.append(record)
    return records


# ── Plotting ───────────────────────────────────────────────────────────────────

def plot_distributions(records: list[dict], use_percent: bool, output_path: str):
    n_folds   = len(records)
    n_classes = N_CLASSES
    splits    = [s for s in ("train", "val", "test") if records[0].get(s) is not None]

    # ── Layout: one column per fold ─────────────────────────────────────────
    fig, axes = plt.subplots(
        1, n_folds,
        figsize=(3.2 * n_folds, 5),
        sharey=True,
    )
    if n_folds == 1:
        axes = [axes]

    fig.patch.set_facecolor("#0F1117")
    fig.suptitle(
        "Class Distribution Across CV Folds",
        fontsize=15, fontweight="bold", color="white", y=1.02
    )

    class_names = [LABEL_NAMES.get(c, f"Class {c}") for c in range(n_classes)]

    bar_width  = 0.22
    x_base     = np.arange(n_classes)
    n_splits   = len(splits)
    # centre the group of bars around each class tick
    offsets    = np.linspace(-(n_splits - 1) / 2, (n_splits - 1) / 2, n_splits) * bar_width

    for ax, record in zip(axes, records):
        ax.set_facecolor("#1A1D27")
        ax.tick_params(colors="white")
        for spine in ax.spines.values():
            spine.set_edgecolor("#3A3D4A")

        ax.set_title(f"Fold {record['fold']}", color="white", fontsize=11, fontweight="bold")
        ax.set_xticks(x_base)
        ax.set_xticklabels(class_names, color="white", fontsize=9)
        ax.yaxis.set_tick_params(labelcolor="white")
        ax.grid(axis="y", color="#3A3D4A", linestyle="--", linewidth=0.6, alpha=0.6)
        ax.set_axisbelow(True)

        for split_i, (split_name, offset) in enumerate(zip(splits, offsets)):
            counts = record[split_name]
            if counts is None:
                continue

            values = (counts / counts.sum() * 100) if use_percent else counts
            style  = SPLIT_STYLES[split_name]

            bars = ax.bar(
                x_base + offset,
                values,
                width=bar_width,
                color=style["color"],
                hatch=style["hatch"],
                edgecolor="white",
                linewidth=0.5,
                alpha=0.88,
                label=split_name.capitalize(),
                zorder=3,
            )

            # Value labels on each bar
            for bar, val, cnt in zip(bars, values, counts):
                label_txt = f"{val:.1f}%" if use_percent else f"{int(cnt)}"
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + (0.5 if use_percent else max(counts) * 0.01),
                    label_txt,
                    ha="center", va="bottom",
                    fontsize=6.5, color="white", fontweight="bold",
                )

    # ── Shared Y axis label ──────────────────────────────────────────────────
    y_label = "Percentage of Split (%)" if use_percent else "Sample Count"
    axes[0].set_ylabel(y_label, color="white", fontsize=10)
    if use_percent:
        axes[0].yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))

    # ── Legend (only on last axis to avoid duplication) ─────────────────────
    handles, labels_ = axes[-1].get_legend_handles_labels()
    # De-duplicate
    seen   = {}
    for h, l in zip(handles, labels_):
        if l not in seen:
            seen[l] = h
    axes[-1].legend(
        seen.values(), seen.keys(),
        loc="upper right", fontsize=8,
        facecolor="#1A1D27", edgecolor="#3A3D4A", labelcolor="white",
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"\n✓  Plot saved to: {output_path}")


# ── CLI ────────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Plot EEG fold class distributions")
    parser.add_argument("--n-folds", type=int, default=None,
                        help="Number of folds (auto-detected if omitted)")
    parser.add_argument("--derived", action="store_true",
                        help="Use preprocessed_data_derived/ instead of preprocessed_data/")
    parser.add_argument("--output", type=str, default="fold_distributions.png",
                        help="Output path for the plot (default: fold_distributions.png)")
    parser.add_argument("--counts", action="store_true",
                        help="Show raw sample counts instead of percentages")
    return parser.parse_args()


def main():
    args = parse_args()

    data_source = "preprocessed_data_derived" if args.derived else "preprocessed_data"
    data_root   = PROJECT_ROOT / data_source

    if not data_root.exists():
        raise FileNotFoundError(
            f"Data directory not found: {data_root}\n"
            f"Make sure you run this script from the project root, or adjust PROJECT_ROOT."
        )

    n_folds = args.n_folds or find_n_folds(data_root)
    print(f"Data source : {data_source}")
    print(f"Folds found : {n_folds}")
    print(f"Classes     : {LABEL_NAMES}")

    records = load_fold_distributions(data_root, n_folds)

    # Print a quick text summary
    print("\n── Distribution Summary ──────────────────────────────────")
    for rec in records:
        print(f"\n  Fold {rec['fold']}:")
        for split in ("train", "val", "test"):
            counts = rec.get(split)
            if counts is None:
                continue
            total  = counts.sum()
            pcts   = counts / total * 100
            detail = "  ".join(
                f"{LABEL_NAMES.get(i, i)}: {int(c)} ({p:.1f}%)"
                for i, (c, p) in enumerate(zip(counts, pcts))
            )
            print(f"    {split:5s} (n={int(total):4d}):  {detail}")

    plot_distributions(records, use_percent=not args.counts, output_path=args.output)


if __name__ == "__main__":
    main()