"""
check_fold_data.py

Loads label data from all CV folds and plots the class (group) distribution
for the train / test splits on a single figure (jasny motyw, bez walidacji).

Dane czytane są z katalogów preprocessed_data_derived_<GRUPY>, gdzie GRUPY to
jedna z kombinacji: AC, ACF, AF, CF. Wykresy trafiają do analyze-data/.

Usage:
    python check_fold_data.py                       # wszystkie dostępne grupy
    python check_fold_data.py --groups AC CF        # wybrane kombinacje
    python check_fold_data.py --groups AF --output my_plot.png
    python check_fold_data.py --n-folds 5
    python check_fold_data.py --counts              # liczby zamiast procentów
"""

import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

# ── Mirrors the constants used in train.py ─────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.parent

# Mapowanie kodów grup na czytelne nazwy (spójne z train.py / preprocess.py)
GROUP_NAMES = {"A": "Alzheimer", "C": "Zdrowi", "F": "FTD", "P": "Parkinson"}

# Dozwolone kombinacje grup — katalogi preprocessed_data[_derived]_XXX
AVAILABLE_GROUPS = ["AC", "ACF", "AF", "CF", "ACFP"]


def build_label_names(groups: str) -> dict:
    """Etykieta całkowita → nazwa, alfabetycznie (spójnie z preprocessingiem).

    Dla 'AC' zwraca {0: 'Alzheimer', 1: 'Zdrowi'}, dla 'CF' {0: 'Zdrowi', 1: 'FTD'} itd.
    """
    return {idx: GROUP_NAMES.get(ch, ch) for idx, ch in enumerate(sorted(set(groups)))}


SPLIT_STYLES = {
    "train": {"color": "#4C8DFF", "hatch": ""},
    "val":   {"color": "#FF7043", "hatch": "//"},
    "test":  {"color": "#26C485", "hatch": "xx"},
}

# Polskie etykiety zbiorów (legenda)
SPLIT_LABELS = {
    "train": "Treningowy",
    "val":   "Walidacyjny",
    "test":  "Testowy",
}


# ── Helpers ────────────────────────────────────────────────────────────────────

def find_n_folds(data_root: Path) -> int:
    """Counts how many fold_N directories exist under data_root."""
    folds = sorted(data_root.glob("fold_*"))
    valid = [f for f in folds if f.is_dir()]
    if not valid:
        raise FileNotFoundError(f"No fold_* directories found under {data_root}")
    return len(valid)


def load_fold_distributions(data_root: Path, n_folds: int, n_classes: int) -> list[dict]:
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

        for split in ("train", "test"):
            y_path = fold_path / f"{split}_y.npy"
            if not y_path.exists():
                print(f"  [warn] Missing {y_path} — skipping split '{split}' for fold {fold_idx}")
                record[split] = None
                continue

            labels = np.load(y_path)
            counts = np.array(
                [np.sum(labels == cls) for cls in range(n_classes)],
                dtype=float
            )
            record[split] = counts

        records.append(record)
    return records


# ── Plotting ───────────────────────────────────────────────────────────────────

def plot_distributions(records: list[dict], label_names: dict, use_percent: bool,
                       output_path: str, title_suffix: str = ""):
    n_folds   = len(records)
    n_classes = len(label_names)
    # Pomijamy zbiór walidacyjny — pokazujemy tylko train / test
    splits    = [s for s in ("train", "test") if records[0].get(s) is not None]

    # ── Layout: one column per fold ─────────────────────────────────────────
    fig, axes = plt.subplots(
        1, n_folds,
        figsize=(3.2 * n_folds, 5),
        sharey=True,
    )
    if n_folds == 1:
        axes = [axes]

    fig.patch.set_facecolor("white")
    fig.suptitle(
        f"Rozkład klas w foldach walidacji krzyżowej{title_suffix}",
        fontsize=15, fontweight="bold", color="black", y=1.02
    )

    class_names = [label_names.get(c, f"Class {c}") for c in range(n_classes)]

    bar_width  = 0.22
    x_base     = np.arange(n_classes)
    n_splits   = len(splits)
    # centre the group of bars around each class tick
    offsets    = np.linspace(-(n_splits - 1) / 2, (n_splits - 1) / 2, n_splits) * bar_width

    for ax, record in zip(axes, records):
        ax.set_facecolor("white")
        ax.tick_params(colors="black")
        for spine in ax.spines.values():
            spine.set_edgecolor("#CCCCCC")

        ax.set_title(f"Fold {record['fold']}", color="black", fontsize=11, fontweight="bold")
        ax.set_xticks(x_base)
        ax.set_xticklabels(class_names, color="black", fontsize=9)
        ax.yaxis.set_tick_params(labelcolor="black")
        ax.grid(axis="y", color="#CCCCCC", linestyle="--", linewidth=0.6, alpha=0.6)
        ax.set_axisbelow(True)

        for split_name, offset in zip(splits, offsets):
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
                edgecolor="#444444",
                linewidth=0.5,
                alpha=0.88,
                label=SPLIT_LABELS.get(split_name, split_name.capitalize()),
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
                    fontsize=6.5, color="black", fontweight="bold",
                )

    # ── Shared Y axis label ──────────────────────────────────────────────────
    y_label = "Udział w zbiorze (%)" if use_percent else "Liczba próbek"
    axes[0].set_ylabel(y_label, color="black", fontsize=10)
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
        facecolor="white", edgecolor="#CCCCCC", labelcolor="black",
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"\n✓  Plot saved to: {output_path}")


# ── CLI ────────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Plot EEG fold class distributions")
    parser.add_argument("--groups", nargs="+", choices=AVAILABLE_GROUPS, default=None,
                        help="Kombinacje grup do wygenerowania (domyślnie: wszystkie dostępne)")
    parser.add_argument("--n-folds", type=int, default=None,
                        help="Number of folds (auto-detected if omitted)")
    parser.add_argument("--output", type=str, default=None,
                        help="Ścieżka wyjściowa (tylko gdy podano jedną grupę; "
                             "domyślnie analyze-data/fold_distributions_<GRUPY>.svg)")
    parser.add_argument("--counts", action="store_true",
                        help="Show raw sample counts instead of percentages")
    return parser.parse_args()


def resolve_data_root(groups: str) -> Path | None:
    """Znajduje katalog z foldami dla danej kombinacji grup.

    Najpierw szuka wersji raw (`preprocessed_data_<GRUPY>`, używanej m.in. dla
    ACFP, które łączy dwa badania), potem derived (`preprocessed_data_derived_<GRUPY>`).
    """
    for name in (f"preprocessed_data_{groups}", f"preprocessed_data_derived_{groups}"):
        path = PROJECT_ROOT / name
        if path.exists():
            return path
    return None


def generate_for_groups(groups: str, args, out_dir: Path):
    groups = "".join(sorted(set(groups)))  # kolejność katalogu = alfabetyczna
    data_root = resolve_data_root(groups)
    if data_root is None:
        print(f"[skip] Brak katalogu z foldami dla grup '{groups}'")
        return

    label_names = build_label_names(groups)
    n_classes   = len(label_names)
    n_folds     = args.n_folds or find_n_folds(data_root)

    print(f"\n=== Grupy: {groups} ===")
    print(f"Data source : {data_root.name}")
    print(f"Folds found : {n_folds}")
    print(f"Classes     : {label_names}")

    records = load_fold_distributions(data_root, n_folds, n_classes)

    # Print a quick text summary
    print("\n── Distribution Summary ──────────────────────────────────")
    for rec in records:
        print(f"\n  Fold {rec['fold']}:")
        for split in ("train", "test"):
            counts = rec.get(split)
            if counts is None:
                continue
            total  = counts.sum()
            pcts   = counts / total * 100
            detail = "  ".join(
                f"{label_names.get(i, i)}: {int(c)} ({p:.1f}%)"
                for i, (c, p) in enumerate(zip(counts, pcts))
            )
            print(f"    {split:5s} (n={int(total):4d}):  {detail}")

    if args.output is not None:
        output_path = Path(args.output)
    else:
        output_path = out_dir / f"fold_distributions_{groups}.svg"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plot_distributions(
        records, label_names,
        use_percent=not args.counts,
        output_path=str(output_path),
        title_suffix=f" — {groups}",
    )


def main():
    args = parse_args()

    groups_list = args.groups or AVAILABLE_GROUPS
    if args.output is not None and len(groups_list) > 1:
        raise SystemExit("--output można podać tylko dla pojedynczej grupy (--groups XXX).")

    out_dir = PROJECT_ROOT / "analyze-data"
    out_dir.mkdir(parents=True, exist_ok=True)

    for groups in groups_list:
        generate_for_groups(groups, args, out_dir)


if __name__ == "__main__":
    main()