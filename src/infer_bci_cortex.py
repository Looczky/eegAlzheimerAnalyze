"""
Inferencja modeli OT na zbiorze BCI_cortex (EMOTIV EPOC X) — cross-dataset sanity-check.

Modele trenowano na resting-state eyes-closed (ds004504, 19 kan. 10-20, 500 Hz). BCI_cortex
to zdrowi ochotnicy wykonujący 5 zadań poznawczych (EMOTIV, 14 kan., 128 Hz). Klasyfikujemy
każdą osobę i pokazujemy macierze pomyłek + statystyki % próbek / % sesji uznanych za zdrowe.

Obsługiwane modele (--models):
  ot03 : OT-03_x3/best_model_fold_1.pt  — Zdrowi(0) vs FTD(1)
  otac : OT_AC/best_model_fold_3.pt     — Alzheimer(0) vs Zdrowi(1)   (UWAGA: odwrotny indeks!)

Założenia:
  * KLASA RZECZYWISTA = wszyscy zdrowi  -> w macierzy zapełniony tylko wiersz "zdrowi".
  * SEGMENTY = okna ze wszystkich 5 zadań (rest/music/math/fluency/imagery), bez przerw.
  * OKNA = 10 s, overlap 5 s (jak w treningu).
  * RESAMPLING do 500 Hz (model wymaga 5000 próbek / 10 s).
  * KANAŁY: 10 wspólnych z CANON19; opcjonalnie AF3->Fp1, AF4->Fp2 (--map-af, domyślnie ON)
    daje 12 realnych kanałów. Pozostałe wiersze CANON19 ZEROWANE.

CAVEATY: tylko 10–12/19 realnych kanałów (brak Fz/Cz/Pz, C3/C4); avg-ref po dostępnych
kanałach; zadania poznawcze vs trening eyes-closed. To wskaźnik generalizacji, nie metryka
kliniczna.

Usage:
    python src/infer_bci_cortex.py                       # oba modele, mapowanie AF
    python src/infer_bci_cortex.py --models ot03         # tylko OT-03
    python src/infer_bci_cortex.py --no-map-af           # tylko 10 wspólnych kanałów
    python src/infer_bci_cortex.py --subj subj00         # jedna osoba (dry-run)
"""

import argparse
import sys
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import torch
from scipy.signal import hilbert
from sklearn.metrics import confusion_matrix

PROJECT_ROOT = Path(__file__).parent.parent
SRC = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC))

from models import get_model                                  # noqa: E402
from train_2 import subject_majority_vote, plot_confusion_matrix  # noqa: E402

# ── Stałe odwzorowane z src/preprocess.py ─────────────────────────────────
CANON19 = ['Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2',
           'F7', 'F8', 'T3', 'T4', 'T5', 'T6', 'Fz', 'Cz', 'Pz']
RENAME_TO_ALZ = {'T7': 'T3', 'T8': 'T4', 'P7': 'T5', 'P8': 'T6'}   # nowe -> stare nazwy
RENAME_AF = {'AF3': 'Fp1', 'AF4': 'Fp2'}                           # przybliżenie Fp1/Fp2

# ── Rejestr modeli: checkpoint + nazwy klas (kolejność = indeks) + indeks "zdrowi" ──
MODELS = {
    "ot03": dict(ckpt=PROJECT_ROOT / "results" / "OT-03_x3" / "best_model_fold_1.pt",
                 class_names=["Zdrowi", "FTD"],      healthy_idx=0, tag="OT-03_fold1"),
    "otac": dict(ckpt=PROJECT_ROOT / "results" / "OT_AC"   / "best_model_fold_3.pt",
                 class_names=["Alzheimer", "Zdrowi"], healthy_idx=1, tag="OT_AC_fold3"),
}

WIN_SEC = 10.0
OVERLAP_SEC = 5.0
TARGET_SFREQ = 500.0
BATCH = 256
FILT_LO, FILT_HI = 4.0, 45.0   # high-pass 4 Hz odcina deltę (zdominowaną przez mruganie), LP 45 Hz


def remove_ocular_ica(raw):
    """ICA dopasowane RAZ na całej sesji; usuwa komponenty oczne skorelowane z AF3/AF4.

    Wymaga avg-ref PRZED wywołaniem (lokalizuje komponent czołowo, poprawia zbieżność —
    patrz check_blink_ica.py / test_ica_growing_buffer.py). Próg korelacji bezwzględny 0.6
    (domyślny z-score 3.0 pomijał ~80% mrugań). Zwraca liczbę usuniętych komponentów.
    """
    n_comp = min(40, len(raw.ch_names) - 2)
    ica = mne.preprocessing.ICA(n_components=n_comp, method="fastica",
                                max_iter="auto", random_state=42, verbose=False)
    ica.fit(raw, verbose=False)
    bad = set()
    for ch in [c for c in ("AF3", "AF4") if c in raw.ch_names]:
        idx, _ = ica.find_bads_eog(raw, ch_name=ch, measure="correlation",
                                   threshold=0.6, verbose=False)
        bad.update(idx)
    ica.exclude = sorted(bad)
    ica.apply(raw, verbose=False)
    return len(ica.exclude)


def freq_shift_raw(raw, df):
    """Przesuwa całe widmo każdego kanału o df Hz (SSB przez sygnał analityczny Hilberta).

    df<0 = przesunięcie w dół (kalibracja do wolniejszych rytmów danych treningowych).
    Dla sygnału rzeczywistego: Re{ x_a(t) · exp(j 2π df t) }, gdzie x_a = sygnał analityczny.
    """
    sf = raw.info["sfreq"]

    def _shift(x):
        x = x - np.mean(x)                        # usuń DC (Hilbert na stałej -> artefakt 1.5 Hz)
        t = np.arange(x.shape[-1]) / sf
        return np.real(hilbert(x) * np.exp(2j * np.pi * df * t))

    raw.apply_function(_shift, picks="all", channel_wise=True, verbose=False)


def session_to_windows(csv_path, wcz, map_af, use_ica=False, drop_tasks=frozenset(),
                       band=(FILT_LO, FILT_HI), fshift=0.0, shift_first=False):
    """Jedna sesja CSV -> (X=(n,5000,19), tasks, n_ocular). Pipeline jak w preprocess.py.

    drop_tasks — etykiety zadań do pominięcia (odrzucone przez QC, np. grade C).
    band — pasmo filtra (lo, hi); domyślnie 4-45 Hz (delta odcięta).
    fshift — przesunięcie częstotliwości w Hz (np. -1.5 = kalibracja do danych treningowych).
    shift_first — True: przesuń PRZED filtrem (wtedy band np. 2.5,45); False (domyślnie): po filtrze.
    """
    raw = wcz.load_raw(str(csv_path))
    raw = wcz.add_tasks(raw, wcz.interval_marker_path(str(csv_path)))
    intervals = [iv for iv in wcz.task_intervals(raw) if iv[0] not in drop_tasks]

    if fshift and shift_first:                    # kalibracja PRZED filtrem
        freq_shift_raw(raw, fshift)
    if band[0] > 0 or band[1] > 0:                # band=(0,0) -> SUROWE (bez filtra/notcha)
        raw.filter(band[0], band[1], verbose=False)
        raw.notch_filter(50, verbose=False)       # sieć PL = 50 Hz (zapas; LP 45 i tak tłumi)
    if fshift and not shift_first:                # kalibracja PO filtrze (domyślnie)
        freq_shift_raw(raw, fshift)

    n_ocular = 0
    if use_ica:
        # avg-ref PRZED ICA (na 14 kan.) + usunięcie mrugań; potem mapowanie i avg-ref(10).
        raw.set_eeg_reference("average", verbose=False)
        n_ocular = remove_ocular_ica(raw)

    rename = dict(RENAME_TO_ALZ)
    if map_af:
        rename.update(RENAME_AF)
    raw.rename_channels({k: v for k, v in rename.items() if k in raw.ch_names})
    present = [ch for ch in raw.ch_names if ch in CANON19]
    raw.pick(present)
    raw.set_eeg_reference("average", verbose=False)   # finalna referencja na zbiorze CANON19
    raw.resample(TARGET_SFREQ, verbose=False)

    canon_idx = {ch: i for i, ch in enumerate(CANON19)}
    rows = [canon_idx[ch] for ch in raw.ch_names]
    X_parts, task_parts = [], []
    for label, onset, dur in intervals:
        tmax = min(onset + dur, raw.times[-1])
        if tmax - onset < WIN_SEC:
            continue
        seg = raw.copy().crop(tmin=onset, tmax=tmax)
        epochs = mne.make_fixed_length_epochs(
            seg, duration=WIN_SEC, overlap=OVERLAP_SEC, preload=True, verbose=False)
        if len(epochs) == 0:
            continue
        data = epochs.get_data(verbose=False)     # (n, n_present, t)
        n, _, t = data.shape
        x19 = np.zeros((n, 19, t), dtype=np.float64)
        x19[:, rows, :] = data
        x19 = x19.transpose(0, 2, 1)              # (n, t, 19)
        mean = x19.mean(axis=1, keepdims=True)
        std = x19.std(axis=1, keepdims=True) + 1e-8
        x19 = (x19 - mean) / std                  # z-score per okno per kanał
        X_parts.append(x19.astype(np.float32))
        task_parts.extend([label] * n)

    if not X_parts:
        return np.empty((0, int(WIN_SEC * TARGET_SFREQ), 19), np.float32), [], n_ocular
    return np.concatenate(X_parts, axis=0), task_parts, n_ocular


@torch.no_grad()
def predict(models, X, device):
    """Ensemble: uśrednia softmax po liście modeli (foldy CV). Zwraca (pred=(n,), probs=(n,2))."""
    probs = []
    for i in range(0, len(X), BATCH):
        xb = torch.from_numpy(X[i:i + BATCH]).to(device)
        p = torch.stack([torch.softmax(m(xb), dim=1) for m in models]).mean(0)
        probs.append(p.cpu().numpy())
    probs = np.concatenate(probs)
    return probs.argmax(axis=1), probs


def summarize_model(df, mcfg, out_dir, run_tag):
    """Buduje statystyki (per sesja / per osoba), macierze pomyłek i CSV dla jednego modelu."""
    healthy = mcfg["healthy_idx"]
    names = mcfg["class_names"]
    out_dir.mkdir(parents=True, exist_ok=True)

    df = df.copy()
    df["is_healthy"] = (df["pred"] == healthy).astype(int)
    df.to_csv(out_dir / "predictions_samples.csv", index=False)

    # ── Per sesja (głosowanie większościowe okien) ──
    sess_rows = []
    for (subj, sess), g in df.groupby(["subject", "session"]):
        pct_h = 100 * g["is_healthy"].mean()
        sess_healthy = int(pct_h >= 50.0)
        sess_rows.append(dict(subject=subj, session=sess, n_windows=len(g),
                              pct_samples_healthy=round(pct_h, 1),
                              mean_p_healthy=round(g["p_healthy"].mean(), 3),
                              is_healthy_session=sess_healthy,
                              pred_majority=names[healthy if sess_healthy else 1 - healthy]))
    sess_df = pd.DataFrame(sess_rows)
    sess_df.to_csv(out_dir / "predictions_sessions.csv", index=False)

    # ── Per osoba ──
    subj_rows = []
    for subj, g in df.groupby("subject"):
        sg = sess_df[sess_df["subject"] == subj]
        pct_samp_h = 100 * g["is_healthy"].mean()
        pct_sess_h = 100 * sg["is_healthy_session"].mean()
        subj_rows.append(dict(subject=subj, n_windows=len(g), n_sessions=len(sg),
                              pct_samples_healthy=round(pct_samp_h, 1),
                              pct_sessions_healthy=round(pct_sess_h, 1),
                              n_sessions_healthy=int(sg["is_healthy_session"].sum()),
                              mean_p_healthy=round(g["p_healthy"].mean(), 3),
                              pred_majority=names[healthy if pct_samp_h >= 50 else 1 - healthy]))
    subj_df = pd.DataFrame(subj_rows)
    subj_df.to_csv(out_dir / "predictions_subjects.csv", index=False)

    # ── Macierze pomyłek (klasa rzeczywista = zdrowi dla wszystkich) ──
    def cm_plot(y_true, y_pred, title, fname):
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        plot_confusion_matrix(out_dir, cm, title=title, filename=fname,
                              class_names=names, normalize=True)

    n_win = len(df)
    cm_plot(np.full(n_win, healthy), df["pred"].to_numpy(),
            f"BCI_cortex — {run_tag}, per okno (N={n_win})", "confusion_matrix_samples.png")

    # per sesja: pred = większość okien w sesji
    sess_pred = np.where(sess_df["is_healthy_session"].to_numpy() == 1, healthy, 1 - healthy)
    cm_plot(np.full(len(sess_df), healthy), sess_pred,
            f"BCI_cortex — {run_tag}, per sesja (N={len(sess_df)})",
            "confusion_matrix_sessions.png")

    # per osoba: głosowanie większościowe (reużycie subject_majority_vote)
    y_true = np.full(n_win, healthy)
    probs2 = np.stack([df["p_class0"].to_numpy(), df["p_class1"].to_numpy()], axis=1)
    s_true, s_pred, _ = subject_majority_vote(y_true, df["pred"].to_numpy(), probs2,
                                              df["subject"].to_numpy())
    cm_plot(s_true, s_pred,
            f"BCI_cortex — {run_tag}, per osoba (N={len(s_true)})",
            "confusion_matrix_subjects.png")

    return sess_df, subj_df


def main():
    ap = argparse.ArgumentParser(description="Inferencja modeli OT na BCI_cortex.")
    ap.add_argument("--bci-root", default="/home/luki/Documents/projects/BCI_cortex")
    ap.add_argument("--models", default="ot03,otac",
                    help="Lista modeli po przecinku z rejestru MODELS (ot03,otac).")
    ap.add_argument("--subj", default=None, help="Tylko jedna osoba, np. subj00.")
    ap.add_argument("--no-map-af", dest="map_af", action="store_false",
                    help="Nie mapuj AF3/AF4 na Fp1/Fp2 (użyj tylko 10 wspólnych kanałów).")
    ap.add_argument("--ica", action="store_true",
                    help="Usuń artefakty oczne (ICA raz na sesję, avg-ref przed ICA, próg korelacji 0.6).")
    ap.add_argument("--folds", default="0,1,2,3,4",
                    help="Foldy CV do ensemble (uśrednianie softmax). Domyślnie wszystkie 5.")
    ap.add_argument("--exclude", default="subj00/sesja_02",
                    help="Sesje do pominięcia, format subj/ses po przecinku (np. subj00/sesja_02).")
    ap.add_argument("--qc", action="store_true",
                    help="Odrzuć całe sesje i zadania ocenione na grade C (jakosc.py / jakosc_zadania.py).")
    ap.add_argument("--qc-grade", default="B,C",
                    help="Które oceny odrzucać (domyślnie 'B,C'; można 'C'). Wymaga --qc.")
    ap.add_argument("--band", default="4,45",
                    help="Pasmo filtra 'lo,hi' Hz (domyślnie 4,45 — delta odcięta).")
    ap.add_argument("--fshift", type=float, default=0.0,
                    help="Przesunięcie widma w Hz (np. -1.5 = kalibracja do danych treningowych).")
    ap.add_argument("--shift-first", action="store_true",
                    help="Przesuń widmo PRZED filtrem (użyj z --band 2.5,45). Domyślnie: po filtrze.")
    ap.set_defaults(map_af=True)
    args = ap.parse_args()

    bci_root = Path(args.bci_root)
    sys.path.insert(0, str(bci_root / "analiza"))
    import wczytywanie as wcz

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    keys = [k.strip() for k in args.models.split(",") if k.strip()]
    folds = [int(x) for x in args.folds.split(",") if x.strip() != ""]
    band = tuple(float(x) for x in args.band.split(","))
    band_suffix = ("" if band == (4.0, 45.0)
                   else "_raw" if band == (0.0, 0.0)
                   else f"_b{int(band[0])}-{int(band[1])}")
    fs_suffix = (f"_fs{args.fshift:+g}" + ("_sf" if args.shift_first else "")) if args.fshift else ""
    chan_suffix = (("af12" if args.map_af else "10ch") + ("_ica" if args.ica else "")
                   + ("_qc" if args.qc else "") + band_suffix + fs_suffix)
    print(f"Device: {device} | kanały: {'AF3->Fp1, AF4->Fp2 (12 realnych)' if args.map_af else '10 wspólnych'} "
          f"| filtr: {band[0]:g}-{band[1]:g} Hz | f-shift: {args.fshift:+g} Hz "
          f"| ICA: {'TAK' if args.ica else 'nie'} | QC: {args.qc_grade if args.qc else 'nie'} "
          f"| ensemble foldy: {folds} | modele: {keys}")

    # QC (zgodnie z pipeline BCI_cortex):
    #   * CAŁE SESJE odrzuca gestosc.py — grzebień widmowy (comb_score>=8) lub skrajne RMS
    #     (theta > 4× mediany osoby); lista w wyniki/gestosc/odrzucone.csv (poziom=='sesja').
    #   * ZADANIA odrzuca grade B/C z jakosc_zadania.py (jako odcinki czasu).
    reject_sessions, reject_tasks = set(), {}
    if args.qc:
        bad_grades = {g.strip() for g in args.qc_grade.split(",") if g.strip()}
        odp = pd.read_csv(bci_root / "wyniki" / "gestosc" / "odrzucone.csv",
                          encoding="utf-8-sig")
        reject_sessions = {f"{r.subj}/{r.session}" for r in odp.itertuples()
                           if str(r.poziom) == "sesja"}
        task_q = pd.read_csv(bci_root / "wyniki" / "_zbiorczo" / "jakosc_zadania.csv",
                             encoding="utf-8-sig")
        for r in task_q.itertuples():
            if r.grade in bad_grades:
                reject_tasks.setdefault(f"{r.subj}/{r.session}", set()).add(r.task)
        n_tasks = sum(len(v) for v in reject_tasks.values())
        print(f"QC: odrzucam {len(reject_sessions)} sesji (grzebień/RMS) {sorted(reject_sessions)} "
              f"| {n_tasks} zadań (grade {sorted(bad_grades)}) {dict(reject_tasks)}")

    # Wczytaj wszystkie foldy każdego modelu (ensemble = uśrednianie softmax).
    loaded, run_tags = {}, {}
    for k in keys:
        mcfg = MODELS[k]
        run_dir = mcfg["ckpt"].parent
        models = []
        for fold in folds:
            ckpt_path = run_dir / f"best_model_fold_{fold}.pt"
            model = get_model("OT").to(device)
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()
            models.append(model)
        loaded[k] = (models, mcfg)
        base = mcfg["tag"].rsplit("_fold", 1)[0]          # "OT-03_fold1" -> "OT-03"
        run_tags[k] = f"{base}_ens{len(models)}"
        print(f"  wczytano {k}: {len(models)} foldów z {run_dir.name} | klasy={mcfg['class_names']} "
              f"(zdrowi=idx {mcfg['healthy_idx']})")

    excluded = {e.strip() for e in args.exclude.split(",") if e.strip()}
    skip_sessions = excluded | reject_sessions
    files = wcz.find_sessions(str(bci_root / "data"), subj=args.subj)
    files = [f for f in files
             if f"{wcz.session_label(f)[0]}/{wcz.session_label(f)[1]}" not in skip_sessions]
    print(f"Sesji: {len(files)}{f' (subj={args.subj})' if args.subj else ''}"
          f"{f' | wykluczone ręcznie: {sorted(excluded)}' if excluded else ''}\n")

    # Przetwarzaj każdą sesję raz, oba modele na tym samym X.
    rows = {k: [] for k in keys}
    for csv_path in files:
        subj, session = wcz.session_label(csv_path)
        drop_tasks = reject_tasks.get(f"{subj}/{session}", frozenset())
        X, tasks, n_ocular = session_to_windows(csv_path, wcz, args.map_af, args.ica,
                                                drop_tasks, band, args.fshift, args.shift_first)
        if len(X) == 0:
            print(f"  {subj}/{session}: 0 okien — pomijam"); continue
        assert not np.isnan(X).any() and not np.isinf(X).any(), f"NaN/Inf w {subj}/{session}"
        msg = [f"{subj}/{session}: {len(X)} okien" + (f" (ICA-{n_ocular})" if args.ica else "")]
        for k, (models, mcfg) in loaded.items():
            pred, probs = predict(models, X, device)
            h = mcfg["healthy_idx"]
            for i in range(len(X)):
                rows[k].append((subj, session, tasks[i], i, int(pred[i]),
                                float(probs[i, 0]), float(probs[i, 1]), float(probs[i, h])))
            msg.append(f"{k} %zdrowe={100*(pred == h).mean():.0f}")
        print("  " + " | ".join(msg))

    # Podsumuj każdy model.
    for k, (_, mcfg) in loaded.items():
        if not rows[k]:
            print(f"\n[{k}] brak okien."); continue
        run_tag = run_tags[k]
        df = pd.DataFrame(rows[k], columns=["subject", "session", "task", "win_idx",
                                            "pred", "p_class0", "p_class1", "p_healthy"])
        out_dir = PROJECT_ROOT / "results" / f"bci_cortex_{run_tag}_{chan_suffix}"
        sess_df, subj_df = summarize_model(df, mcfg, out_dir, run_tag)

        print(f"\n{'='*70}\n[{k}] {run_tag} — klasy {mcfg['class_names']} "
              f"(zdrowi='{mcfg['class_names'][mcfg['healthy_idx']]}')")
        print(f"{'osoba':8s} | {'% próbek zdrowe':>16s} | {'% sesji zdrowe':>15s} | "
              f"{'sesje':>7s} | {'śr.P(zdr)':>9s} | decyzja")
        for r in subj_df.itertuples(index=False):
            print(f"{r.subject:8s} | {r.pct_samples_healthy:15.1f}% | {r.pct_sessions_healthy:14.1f}% | "
                  f"{r.n_sessions_healthy:2d}/{r.n_sessions:<4d} | {r.mean_p_healthy:9.3f} | {r.pred_majority}")
        tot_h = 100 * (df['pred'] == mcfg['healthy_idx']).mean()
        print(f"RAZEM: {len(df)} okien | %próbek zdrowe={tot_h:.1f} | "
              f"sesji zdrowych={int(sess_df['is_healthy_session'].sum())}/{len(sess_df)} | "
              f"osób zdrowych={int((subj_df['pred_majority'] == mcfg['class_names'][mcfg['healthy_idx']]).sum())}/{len(subj_df)}")
        print(f"Zapisano: {out_dir}")


if __name__ == "__main__":
    main()
