"""
Benchmark czasu predykcji POJEDYNCZEJ próbki (okna 10 s) na danych BCI_cortex.

Mierzy realistyczny czas "online" sklasyfikowania jednego sygnału, gdzie predykcja obejmuje
PEŁNY pipeline na tym oknie:
  1. filtracja górno- i dolnoprzepustowa (bandpass 1-40 Hz) + notch 50 Hz,
  2. ICA + usuwanie artefaktów ocznych (mruganie) — komponenty skorelowane z AF3/AF4,
  3. mapowanie kanałów do CANON19 (10 wspólnych, reszta zerowana), avg-ref, resampling 500 Hz, z-score,
  4. forward modelu (batch = 1, jedna próbka naraz).

Próbki klasyfikowane są pojedynczo i sekwencyjnie; czas każdej mierzony osobno (perf_counter,
z synchronizacją CUDA). Dane wyłącznie z BCI_cortex.

UWAGA: ICA dopasowywane jest TU per okno 10 s (worst-case dla trybu online). W praktyce ICA
często liczy się raz na dłuższej kalibracji — wtedy koszt per próbka byłby znacznie niższy.

Usage:
    python src/benchmark_predict_time.py                 # 100 próbek, model ot03
    python src/benchmark_predict_time.py --n 100 --model otac
    python src/benchmark_predict_time.py --device cpu
"""

import argparse
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from models import get_model                                  # noqa: E402
from infer_bci_cortex import CANON19, RENAME_TO_ALZ, MODELS   # noqa: E402

WIN_SEC = 10.0
STEP_SEC = 5.0           # overlap 5 s, jak w treningu
TARGET_SFREQ = 500.0
EOG_PROXY = ("AF3", "AF4")   # czołowe kanały EMOTIV jako proxy mrugań (brak osobnych EOG)
ICA_N_COMPONENTS = 40        # ograniczane do rank-2; przy 14 kan. -> 12

warnings.filterwarnings("ignore", category=RuntimeWarning)


def predict_one(seg, model, device):
    """Pełny pipeline na jednym 10 s oknie (mne.Raw, 14 kan., 128 Hz) -> (pred, p_healthy, czasy_ms).

    Zwraca czasy poszczególnych etapów oraz całość (perf_counter, ms).
    """
    t = {}
    t0 = time.perf_counter()

    # 1) filtracja górno/dolnoprzepustowa + notch
    s = time.perf_counter()
    seg.filter(1., 40., verbose=False)
    seg.notch_filter(50, verbose=False)
    t["filter"] = (time.perf_counter() - s) * 1e3

    # 2) ICA + usuwanie artefaktów ocznych (mruganie)
    s = time.perf_counter()
    eog_present = [ch for ch in EOG_PROXY if ch in seg.ch_names]
    n_comp = min(ICA_N_COMPONENTS, len(seg.ch_names) - 2)
    ica = mne.preprocessing.ICA(n_components=n_comp, method="fastica",
                                max_iter="auto", random_state=42, verbose=False)
    ica.fit(seg, verbose=False)
    bad = set()
    for ch in eog_present:
        # Próg BEZWZGLĘDNY korelacji (measure="correlation"): domyślny z-score 3.0 pomijał
        # ~80% mrugań (komponenty o |r|~0.95 nie wystawały 3σ ponad resztę). Patrz check_blink_ica.py.
        idx, _ = ica.find_bads_eog(seg, ch_name=ch, measure="correlation",
                                   threshold=0.6, verbose=False)
        bad.update(idx)
    ica.exclude = sorted(bad)
    ica.apply(seg, verbose=False)
    t["ica"] = (time.perf_counter() - s) * 1e3

    # 3) mapowanie kanałów -> CANON19 (10 wspólnych), avg-ref, resampling, z-score
    s = time.perf_counter()
    seg.rename_channels({k: v for k, v in RENAME_TO_ALZ.items() if k in seg.ch_names})
    present = [ch for ch in seg.ch_names if ch in CANON19]
    seg.pick(present)
    seg.set_eeg_reference("average", verbose=False)
    seg.resample(TARGET_SFREQ, verbose=False)
    canon_idx = {ch: i for i, ch in enumerate(CANON19)}
    rows = [canon_idx[ch] for ch in seg.ch_names]
    data = seg.get_data()                          # (n_present, t)
    n_t = data.shape[1]
    x19 = np.zeros((1, 19, n_t), dtype=np.float64)
    x19[0, rows, :] = data
    x19 = x19.transpose(0, 2, 1)                    # (1, t, 19)
    mean = x19.mean(axis=1, keepdims=True)
    std = x19.std(axis=1, keepdims=True) + 1e-8
    x19 = ((x19 - mean) / std).astype(np.float32)
    t["post"] = (time.perf_counter() - s) * 1e3

    # 4) forward modelu (batch = 1)
    s = time.perf_counter()
    xb = torch.from_numpy(x19).to(device)
    with torch.no_grad():
        logits = model(xb)
        prob = torch.softmax(logits, dim=1)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t["infer"] = (time.perf_counter() - s) * 1e3

    t["total"] = (time.perf_counter() - t0) * 1e3
    pred = int(logits.argmax(dim=1).item())
    return pred, float(prob[0].cpu().numpy()[0]), t  # p_class0 (zwracamy surowo, etykiety w main)


def iter_segments(files, wcz):
    """Generator (subj, session, task, t_start, seg) — 10 s okna z interwałów zadań, overlap 5 s."""
    for csv_path in files:
        raw0 = wcz.load_raw(str(csv_path))
        raw0 = wcz.add_tasks(raw0, wcz.interval_marker_path(str(csv_path)))
        subj, session = wcz.session_label(csv_path)
        for label, onset, dur in wcz.task_intervals(raw0):
            t = onset
            end = min(onset + dur, raw0.times[-1])
            while t + WIN_SEC <= end + 1e-9:
                yield subj, session, label, round(t, 3), raw0.copy().crop(t, t + WIN_SEC)
                t += STEP_SEC


def main():
    ap = argparse.ArgumentParser(description="Benchmark czasu predykcji pojedynczej próbki (BCI_cortex).")
    ap.add_argument("--bci-root", default="/home/luki/Documents/projects/BCI_cortex")
    ap.add_argument("--n", type=int, default=100, help="Liczba próbek do pomiaru.")
    ap.add_argument("--model", default="ot03", choices=list(MODELS), help="Model z rejestru.")
    ap.add_argument("--warmup", type=int, default=3, help="Próbki rozgrzewkowe (nie liczone).")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = ap.parse_args()

    bci_root = Path(args.bci_root)
    sys.path.insert(0, str(bci_root / "analiza"))
    import wczytywanie as wcz

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    mcfg = MODELS[args.model]
    model = get_model("OT").to(device)
    ckpt = torch.load(mcfg["ckpt"], map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    healthy = mcfg["healthy_idx"]
    names = mcfg["class_names"]
    print(f"Device: {device} | model: {args.model} ({mcfg['tag']}) klasy={names} "
          f"| torch threads={torch.get_num_threads()}")
    print(f"Pomiar: {args.n} próbek pojedynczo, pipeline = filtr + ICA(mruganie) + map/ref/resample/zscore + forward\n")

    gen = iter_segments(wcz.find_sessions(str(bci_root / "data")), wcz)

    # Rozgrzewka (CUDA/cudnn/MNE/sklearn) — nie liczona.
    for _ in range(args.warmup):
        _, _, _, _, seg = next(gen)
        predict_one(seg, model, device)

    rows = []
    for i in range(args.n):
        try:
            subj, session, task, t_start, seg = next(gen)
        except StopIteration:
            print(f"Wyczerpano okna po {i} próbkach."); break
        pred, p0, t = predict_one(seg, model, device)
        p_healthy = (1 - p0) if healthy == 1 else p0
        rows.append(dict(idx=i, subject=subj, session=session, task=task, t_start=t_start,
                         pred_label=names[pred], p_healthy=round(p_healthy, 3),
                         t_filter_ms=round(t["filter"], 2), t_ica_ms=round(t["ica"], 2),
                         t_post_ms=round(t["post"], 2), t_infer_ms=round(t["infer"], 2),
                         t_total_ms=round(t["total"], 2)))
        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{args.n} próbek... ostatnia: total={t['total']:.1f} ms")

    df = pd.DataFrame(rows)
    out_dir = PROJECT_ROOT / "results" / "bci_cortex_predict_timing"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"timing_{args.model}_{device.type}.csv", index=False)

    # ── Podsumowanie ──
    stages = [("filter", "filtr+notch"), ("ica", "ICA+mruganie"),
              ("post", "map/ref/resample/zscore"), ("infer", "forward modelu"), ("total", "RAZEM")]
    print(f"\n{'='*72}\nCzas predykcji na próbkę [ms] — N={len(df)}, device={device.type}")
    print(f"{'etap':26s} {'śr.':>9s} {'mediana':>9s} {'p95':>9s} {'min':>9s} {'max':>9s} {'%':>6s}")
    total_mean = df["t_total_ms"].mean()
    for key, lab in stages:
        col = df[f"t_{key}_ms"]
        share = 100 * col.mean() / total_mean if key != "total" else 100.0
        print(f"{lab:26s} {col.mean():9.1f} {col.median():9.1f} "
              f"{col.quantile(0.95):9.1f} {col.min():9.1f} {col.max():9.1f} {share:5.1f}%")
    print(f"\nPrzepustowość: ~{1000/total_mean:.2f} próbek/s (1 wątek sekwencyjnie)")

    # ── Histogram czasu całkowitego ──
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(df["t_total_ms"], bins=30, color="#4C72B0", edgecolor="white")
    ax.axvline(total_mean, color="red", ls="--", label=f"śr. {total_mean:.0f} ms")
    ax.axvline(df["t_total_ms"].median(), color="green", ls="--",
               label=f"mediana {df['t_total_ms'].median():.0f} ms")
    ax.set_xlabel("Czas predykcji na próbkę [ms]")
    ax.set_ylabel("Liczba próbek")
    ax.set_title(f"BCI_cortex — czas predykcji ({mcfg['tag']}, {device.type}, N={len(df)})")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_dir / f"timing_hist_{args.model}_{device.type}.png", dpi=130)
    plt.close()
    print(f"\nZapisano: {out_dir}")


if __name__ == "__main__":
    main()
