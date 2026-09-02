"""
Benchmark czasu klasyfikacji z ROSNĄCYM BUFOREM (BCI_cortex, po QC).

Symuluje tryb online: napływające 5 s próbki akumulują się w jeden bufor. Na CAŁYM buforze
robimy filtr (4-45 Hz) i — gdy bufor ma >=10 próbek (>=50 s) — ICA usuwające mruganie.
Oczyszczony bufor tniemy na okna 10 s (overlap 5 s, jak w treningu) i klasyfikujemy.
Mierzymy czas całego kroku (filtr + ICA + okienkowanie + forward wszystkich okien).

Akumulacja per sesja (sklejone dane ZACHOWANYCH zadań). Metryki per krok zbierane per osoba
i ogółem: średnia, p25, mediana, p75, p90, p95, p99. Tabela LaTeX na końcu.

UWAGA wydajność: ICA fit na całym buforze w każdym kroku >=10 próbek — koszt rośnie z buforem.
~70 kroków/sesję × 40 sesji ≈ 30-40 min. `--stride N` robi co N-tą próbkę (przyspiesza).

Usage:
    python src/benchmark_growing_buffer.py                        # pełny przebieg
    python src/benchmark_growing_buffer.py --subj subj03 --stride 5   # dry-run
"""

import argparse
import sys
import time
import warnings
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from models import get_model                                                  # noqa: E402
from infer_bci_cortex import CANON19, RENAME_TO_ALZ, MODELS, remove_ocular_ica  # noqa: E402

warnings.filterwarnings("ignore")

SAMPLE_SEC = 5.0          # długość pojedynczej "próbki" (kawałka) akumulowanej do bufora
WIN_SEC = 10.0
OVERLAP_SEC = 5.0
TARGET_SFREQ = 500.0
ICA_MIN_SAMPLES = 10      # ICA dopiero gdy bufor ma >= tylu 5 s próbek (>= 50 s)
CANON_IDX = {c: i for i, c in enumerate(CANON19)}


# ── QC (jak infer --qc) ────────────────────────────────────────────────────
def load_qc(bci_root, qc_grade):
    bad = {g.strip() for g in qc_grade.split(",") if g.strip()}
    odp = pd.read_csv(bci_root / "wyniki" / "gestosc" / "odrzucone.csv", encoding="utf-8-sig")
    reject_sessions = {f"{r.subj}/{r.session}" for r in odp.itertuples() if str(r.poziom) == "sesja"}
    tq = pd.read_csv(bci_root / "wyniki" / "_zbiorczo" / "jakosc_zadania.csv", encoding="utf-8-sig")
    reject_tasks = {}
    for r in tq.itertuples():
        if r.grade in bad:
            reject_tasks.setdefault(f"{r.subj}/{r.session}", set()).add(r.task)
    return reject_sessions, reject_tasks


# ── Pociąć sesję na nienakładające się 5 s kawałki (z zachowanych zadań) ────
def session_chunks(csv_path, wcz, drop_tasks):
    raw = wcz.load_raw(str(csv_path))
    wcz.add_tasks(raw, wcz.interval_marker_path(str(csv_path)))
    sf = raw.info["sfreq"]
    n5 = int(round(SAMPLE_SEC * sf))
    chunks = []
    for label, onset, dur in wcz.task_intervals(raw):
        if label in drop_tasks:
            continue
        seg = raw.copy().crop(tmin=onset, tmax=min(onset + dur, raw.times[-1]))
        d = seg.get_data()                       # (14, T)
        for i in range(d.shape[1] // n5):
            chunks.append(d[:, i * n5:(i + 1) * n5].astype(np.float64))
    return chunks, list(raw.ch_names), sf


# ── Jeden krok: pełny pipeline na buforze pierwszych k kawałków ─────────────
def predict_step(chunks, k, info, model, device):
    """Buduje bufor z pierwszych k kawałków, czyści, okienkuje, klasyfikuje. Zwraca (czasy, n_okien)."""
    raw = mne.io.RawArray(np.concatenate(chunks[:k], axis=1), info, verbose="ERROR")
    t = {}
    t0 = time.perf_counter()

    s = time.perf_counter()
    raw.filter(4., 45., verbose=False)
    raw.notch_filter(50, verbose=False)
    t["filter"] = (time.perf_counter() - s) * 1e3

    s = time.perf_counter()
    if k >= ICA_MIN_SAMPLES:
        raw.set_eeg_reference("average", verbose=False)   # avg-ref PRZED ICA
        remove_ocular_ica(raw)
    t["ica"] = (time.perf_counter() - s) * 1e3

    s = time.perf_counter()
    raw.rename_channels({a: b for a, b in RENAME_TO_ALZ.items() if a in raw.ch_names})
    raw.pick([c for c in raw.ch_names if c in CANON19])
    raw.set_eeg_reference("average", verbose=False)
    raw.resample(TARGET_SFREQ, verbose=False)
    rows = [CANON_IDX[c] for c in raw.ch_names]

    if raw.n_times >= int(WIN_SEC * TARGET_SFREQ):       # >= 10 s -> okna 10 s / 5 s
        epochs = mne.make_fixed_length_epochs(raw, duration=WIN_SEC, overlap=OVERLAP_SEC,
                                              preload=True, verbose=False)
        data = epochs.get_data(verbose=False)            # (n, 10, T)
    else:                                                # < 10 s -> całość jako 1 okno
        data = raw.get_data()[None]
    n, _, T = data.shape
    x19 = np.zeros((n, 19, T), dtype=np.float64)
    x19[:, rows, :] = data
    x19 = x19.transpose(0, 2, 1)
    mean = x19.mean(axis=1, keepdims=True)
    std = x19.std(axis=1, keepdims=True) + 1e-8
    x19 = ((x19 - mean) / std).astype(np.float32)

    with torch.no_grad():
        model(torch.from_numpy(x19).to(device))
    if device.type == "cuda":
        torch.cuda.synchronize()
    t["winfwd"] = (time.perf_counter() - s) * 1e3

    t["total"] = (time.perf_counter() - t0) * 1e3
    return t, n


# ── Metryki + LaTeX ─────────────────────────────────────────────────────────
PCTS = [25, 50, 75, 90, 95, 99]

def metrics(times):
    p = np.percentile(times, PCTS)
    return dict(n=len(times), mean=times.mean(),
                **{f"p{d}": v for d, v in zip(PCTS, p)})

def fmt(v):
    return f"{v:.1f}".replace(".", "{,}")

def latex_table(per_osoba_rows):
    cols = ["mean", "p25", "p50", "p75", "p90", "p95", "p99"]
    head = ["śr.", "$p_{25}$", "mediana", "$p_{75}$", "$p_{90}$", "$p_{95}$", "$p_{99}$"]
    out = [r"\begin{table}[ht]", r"\centering",
           r"\caption{Czas klasyfikacji [ms] z rosnącym buforem (filtr 4--45 Hz + ICA od 50~s; "
           r"okna 10~s/5~s), BCI\_cortex po QC. Statystyki po wszystkich krokach osoby.}",
           r"\label{tab:czas_bufor}",
           r"\resizebox{\textwidth}{!}{%",
           r"\begin{tabular}{l" + "c" * len(cols) + "}", r"\toprule",
           "Osoba & " + " & ".join(head) + r" \\", r"\midrule"]
    for r in per_osoba_rows:
        if r["subject"] == "Łącznie":
            out.append(r"\midrule")
            name = r"\textbf{Łącznie}"
        else:
            name = r["subject"]
        out.append(name + " & " + " & ".join(fmt(r[c]) for c in cols) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description="Benchmark czasu klasyfikacji z rosnącym buforem.")
    ap.add_argument("--bci-root", default="/home/luki/Documents/projects/BCI_cortex")
    ap.add_argument("--model", default="ot03", choices=list(MODELS))
    ap.add_argument("--stride", type=int, default=1, help="Co który 5 s krok mierzyć (1 = wszystkie).")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--subj", default=None)
    ap.add_argument("--exclude", default="subj00/sesja_02")
    ap.add_argument("--qc-grade", default="B,C")
    args = ap.parse_args()

    bci_root = Path(args.bci_root)
    sys.path.insert(0, str(bci_root / "analiza"))
    import wczytywanie as wcz

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else "cpu" if args.device != "cuda" else "cuda")
    reject_sessions, reject_tasks = load_qc(bci_root, args.qc_grade)
    excluded = {e.strip() for e in args.exclude.split(",") if e.strip()}
    skip = excluded | reject_sessions

    mcfg = MODELS[args.model]
    model = get_model("OT").to(device)
    ckpt = torch.load(mcfg["ckpt"], map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"]); model.eval()

    files = [f for f in wcz.find_sessions(str(bci_root / "data"), subj=args.subj)
             if f"{wcz.session_label(f)[0]}/{wcz.session_label(f)[1]}" not in skip]
    print(f"Device: {device} | model: {args.model} | stride: {args.stride} | "
          f"sesji: {len(files)} (QC: -{len(reject_sessions)} sesji)")

    # Rozgrzewka (CUDA/cudnn/MNE/sklearn/fastica) — nie liczona.
    ch0, sf0 = None, None
    for f in files:
        c, ch0, sf0 = session_chunks(f, wcz, reject_tasks.get("/".join(wcz.session_label(f)), set()))
        if len(c) >= ICA_MIN_SAMPLES + 1:
            info0 = mne.create_info(ch0, sf0, "eeg")
            for kk in (2, ICA_MIN_SAMPLES + 1):
                predict_step(c, kk, info0, model, device)
            break

    rows = []
    for fi, csv_path in enumerate(files):
        subj, sess = wcz.session_label(csv_path)
        chunks, ch_names, sf = session_chunks(csv_path, wcz, reject_tasks.get(f"{subj}/{sess}", set()))
        if not chunks:
            print(f"  [{fi+1}/{len(files)}] {subj}/{sess}: 0 próbek — pomijam"); continue
        info = mne.create_info(ch_names, sf, "eeg")
        N = len(chunks)
        for k in range(1, N + 1, args.stride):
            t, n_win = predict_step(chunks, k, info, model, device)
            rows.append(dict(subject=subj, session=sess, k=k, buffer_s=round(k * SAMPLE_SEC, 1),
                             n_windows=n_win, ica_on=int(k >= ICA_MIN_SAMPLES),
                             t_filter_ms=round(t["filter"], 2), t_ica_ms=round(t["ica"], 2),
                             t_winfwd_ms=round(t["winfwd"], 2), t_total_ms=round(t["total"], 2)))
        print(f"  [{fi+1}/{len(files)}] {subj}/{sess}: {N} próbek -> {len(range(1,N+1,args.stride))} kroków "
              f"(max bufor {N*SAMPLE_SEC:.0f}s)")

    df = pd.DataFrame(rows)
    out_dir = PROJECT_ROOT / "results" / "bci_cortex_growing_buffer"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "steps.csv", index=False)

    # Per osoba + ogółem.
    per_rows = []
    for subj in sorted(df["subject"].unique()):
        m = metrics(df.loc[df.subject == subj, "t_total_ms"].to_numpy())
        per_rows.append(dict(subject=subj, **m))
    per_rows.append(dict(subject="Łącznie", **metrics(df["t_total_ms"].to_numpy())))
    pd.DataFrame(per_rows).to_csv(out_dir / "per_osoba.csv", index=False)

    tex = latex_table(per_rows)
    (out_dir / "tabela.tex").write_text(tex, encoding="utf-8")

    print(f"\n=== Czas klasyfikacji [ms] per osoba (N kroków, śr / mediana / p90 / p99) ===")
    for r in per_rows:
        print(f"  {r['subject']:8s} | N={r['n']:5d} | śr={r['mean']:8.1f} | "
              f"med={r['p50']:8.1f} | p90={r['p90']:8.1f} | p99={r['p99']:8.1f}")
    print("\n" + tex)
    print(f"\nZapisano: {out_dir}")


if __name__ == "__main__":
    main()
