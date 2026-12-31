# -*- coding: utf-8 -*-
"""Background tasks for the quick-check GUI.

All heavy work (1 kHz decimation, metrics, spectrogram, REST inference,
iFLiP3 analysis, dataset intake) runs in ``Worker`` QThreads; the widgets only
receive signals. The functions below are plain callables taking ``log`` /
``progress`` / ``cancel``, so they can also be invoked from a script.

Figures come from ``staging_plot.py`` (the notebook's own renderer) and the
iFLiP3 maths from ``pka_infer.py``, so a GUI run and a notebook run write the
same PNG/PDF/CSV.
"""
import json
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import numpy as np
from PySide6 import QtCore

from gui import cache as C
from gui import channel_metrics as M
import staging_plot as SP
import pka_infer as P

STATE_COLORS = {1: "#DC267F", 2: "#648FFF", 3: "#FFB000", 4: "#969696"}
STATE_NAMES = {1: "Wake", 2: "NREM", 3: "REM", 4: "Artifact"}
EPOCH = 4.0


class Worker(QtCore.QThread):
    """Run ``fn(*args, log=..., progress=..., cancel=..., **kw)`` off the UI thread."""

    sig_log = QtCore.Signal(str)
    sig_progress = QtCore.Signal(int, int, str)
    sig_done = QtCore.Signal(object)
    sig_error = QtCore.Signal(str)

    def __init__(self, fn, *args, **kwargs):
        super().__init__()
        self.fn, self.args, self.kwargs = fn, args, kwargs
        self._cancel = threading.Event()

    def cancel(self):
        self._cancel.set()

    def _progress(self, i, total, label):
        if isinstance(label, str):
            text = label
        elif label is None:
            text = ""
        else:   # cache.Channel
            text = f"{getattr(label, 'label', label)} ({getattr(label, 'stem', '')})"
        self.sig_progress.emit(int(i), int(total), text)

    def run(self):
        try:
            out = self.fn(*self.args, log=self.sig_log.emit, progress=self._progress,
                          cancel=self._cancel, **self.kwargs)
            self.sig_done.emit(out)
        except Exception as exc:  # noqa: BLE001 - surfaced in the GUI log
            self.sig_error.emit(f"{exc}\n{traceback.format_exc()}")


def _close(fig):
    import matplotlib.pyplot as plt
    plt.close(fig)


def _mapped(vec):
    """REST 1..4 -> notebook states 1/2/3 with artifact/unknown -> 0."""
    return np.array([{1: 1, 2: 2, 3: 3}.get(int(x), 0) for x in np.asarray(vec).ravel()],
                    dtype=int)


# --------------------------------------------------------------------- prepare
def _envelopes(caches, fs=C.FS_OUT):
    return {label: C.envelope(path, fs) for label, path in caches.items()}


def task_prepare(rec_dir, log=print, progress=None, cancel=None):
    """Detect channels, build/reuse 1 kHz caches, envelopes and §2.1 metrics."""
    rec_dir = Path(rec_dir)
    channels = C.detect_channels(rec_dir)
    if not channels:
        raise RuntimeError(f"no amp-A-00*.dat in {rec_dir}")
    if not C.is_intan_dir(rec_dir):
        raise RuntimeError(f"not an Intan one-file-per-channel folder (no time.dat): {rec_dir}")
    log(f"Channels: {', '.join(c.short for c in channels)}  Missing: {', '.join(C.missing_roles(channels)) or 'none'}")
    work = C.work_dir_for(rec_dir)
    caches = C.ensure_cache(channels, work, log=log, progress=progress, cancel=cancel)
    log("Computing 1 s envelopes ...")
    env = _envelopes(caches)
    bands, summary, pairs = M.compute_metrics(caches, channels, work, log=log,
                                             progress=progress, cancel=cancel)
    noise = {}
    for (a, b, r) in pairs:
        noise[f"{a}/{b}"] = r
    log("Metrics ready")
    return {"rec_dir": str(rec_dir), "channels": channels, "caches": caches, "env": env,
            "bands": bands, "summary": summary, "pairs": pairs, "corr": noise,
            "duration": C.duration_from_channels(channels),
            "start_folder": C.guess_start(rec_dir), "start_mtime": C.start_from_mtime(rec_dir, channels)}


def task_spectrogram(cache_path, label, log=print, progress=None, cancel=None):
    from gui.viewer import spectrogram
    arr, freqs, times = spectrogram(cache_path, log=log)
    return {"label": label, "spec": arr, "freqs": freqs, "times": times}


# ------------------------------------------------------------------ REST quick
def _write_sleep_stats(run_dir, vec):
    """Notebook §6 `sleep_stats_summary.csv` for the REST-only quick run."""
    import pandas as pd

    tot = max(int((vec > 0).sum()), 1)
    rows = {"REST": {**{STATE_NAMES[s]: 100 * (vec == s).sum() / tot for s in (1, 2, 3)},
                     "un-scored epochs": int((vec == 0).sum())}}
    summary = pd.DataFrame(rows).T.round(2)
    summary.index.name = "method"
    path = Path(run_dir) / "sleep_stats_summary.csv"
    summary.to_csv(path, encoding="utf-8-sig")
    return path


def task_rest(rec_dir, channels, caches, eeg_label, emg_label, start, time_clip,
              rec_name, log=print, progress=None, cancel=None):
    """Build the EDF, run REST, write the run folder (mat/stats/figure/run.json)."""
    from rest_infer import run_rest

    tag = C.tag_for(time_clip)
    run_dir = C.run_dir_for(rec_name, tag)
    run_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{rec_name}{tag}"
    edf = run_dir / f"{stem}.edf"
    mat = run_dir / f"{stem}_REST_V2.0.mat"

    if cancel is not None and cancel.is_set():
        raise RuntimeError("cancelled")
    log(f"run dir: {run_dir}")
    duration, start_dt, sigs = C.build_edf(caches, channels, edf, start, eeg_label, emg_label,
                                           time_clip=time_clip, log=log, progress=progress,
                                           return_signals=True)
    log(f"EDF duration {duration / 3600:.2f} h; start {start_dt}")
    if cancel is not None and cancel.is_set():
        raise RuntimeError("cancelled")

    res = run_rest(edf, mat, log=log)
    score = np.asarray(res["score"], np.int64).ravel()
    n = len(score)
    vec = _mapped(score)
    frac = {c: float((score == c).mean()) for c in (1, 2, 3, 4)}
    log("REST state fractions: " + ", ".join(f"{STATE_NAMES[c]} {100 * frac[c]:.1f}%" for c in (1, 2, 3)))

    stats_csv = run_dir / "rest_stats.csv"
    with open(stats_csv, "w", encoding="utf-8") as fh:
        fh.write("metric,value\n")
        rows = [("method", "REST quick (gui)"), ("rec_name", rec_name), ("tag", tag),
                ("eeg_ch", eeg_label), ("emg_ch", emg_label),
                ("rec_dir", str(rec_dir)), ("edf", str(edf)), ("mat", str(mat)),
                ("epochs", n), ("seconds", n * 4), ("hours", round(n * 4 / 3600, 2)),
                ("wake_epochs", int((score == 1).sum())), ("nrem_epochs", int((score == 2).sum())),
                ("rem_epochs", int((score == 3).sum())),
                ("artifact_epochs", int((score == 4).sum())),
                ("wake_pct", round(100 * frac[1], 2)), ("nrem_pct", round(100 * frac[2], 2)),
                ("rem_pct", round(100 * frac[3], 2)), ("artifact_pct", round(100 * frac[4], 2))]
        for k, v in rows:
            fh.write(f"{k},{v}\n")
    sleep_csv = _write_sleep_stats(run_dir, vec)

    # Notebook-identical 4-panel figure, plotted from the notched arrays (the
    # EDF's physical range clips the largest peaks, so do not plot the EDF).
    # A clipped run keeps its absolute position: hours and fig_data start at the
    # clip's t0 (notebook FIG_CLIPS convention), and the figure's wall-clock
    # axis uses the recording start, not the clip start.
    eeg = np.asarray(sigs[eeg_label])[:n * int(C.FS_OUT * EPOCH)]
    emg = np.asarray(sigs[emg_label])[:n * int(C.FS_OUT * EPOCH)]
    t0 = float(time_clip[0]) if time_clip else 0.0
    hours = (t0 + np.arange(n) * EPOCH) / 3600.0
    fd = SP.fig_data(eeg, emg, t0)
    fig = SP.render_method_figure("REST", vec, hours, fd, start, run_dir,
                                  eeg_label=eeg_label, emg_label=emg_label)
    _close(fig)
    log(f"Spectrogram {fd['S'].shape} (0.5-{fd['freqs'][-1]:.0f} Hz), EEG ±{fd['eeg_ylim']:.0f} µV, "
        f"EMG ±{fd['emg_ylim']:.0f} µV, scale p2-p98")

    # EDF channel names are the notebook §2 contract (primary EEG -> RF_EEG,
    # primary EMG -> EMG, the other channel of each kind -> EEG2/EMG2).
    edf_labels = C.edf_channel_names(eeg_label, emg_label, channels)
    eegs = [c.label for c in channels if c.kind == "eeg"]
    emgs = [c.label for c in channels if c.kind == "emg"]
    primary_eeg = eeg_label if eeg_label in eegs else (eegs[0] if eegs else None)
    primary_emg = emg_label if emg_label in emgs else (emgs[0] if emgs else None)
    name_of = {}
    for lab in eegs:
        name_of[lab] = "RF_EEG" if lab == primary_eeg else "EEG2"
    for lab in emgs:
        name_of[lab] = "EMG" if lab == primary_emg else "EMG2"
    edf_names = [name_of[l] for l in edf_labels]

    run_json = run_dir / "run.json"
    run_json.write_text(json.dumps({
        "mode": "rest_quick",
        "tool": "eeg-emg/gui/pipeline_gui.py",
        "rec_dir": str(rec_dir), "rec_name": rec_name, "tag": tag,
        "start": start_dt.isoformat() if start_dt is not None else None,
        "eeg_ch": eeg_label, "emg_ch": emg_label, "time_clip": list(time_clip) if time_clip else None,
        "channels": [c.fname for c in channels],
        "edf_channels": edf_names, "edf_channel_labels": edf_labels,
        "edf": str(edf), "mat": str(mat),
        "epochs": int(n), "seconds": float(n * 4),
        "python": sys.executable,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    log(f"Wrote: {mat}")
    log(f"      {stats_csv}")
    log(f"      {sleep_csv}")
    log(f"      fig_staging_REST.png/.pdf")
    log(f"      {run_json}")
    return {"run_dir": str(run_dir), "edf": str(edf), "mat": str(mat),
            "raw_score": score, "state_vec": vec, "mode": "rest_quick",
            "fig": str(run_dir / "fig_staging_REST.png"),
            "duration": float(n * 4), "start": start_dt.isoformat() if start_dt is not None else None,
            "time_clip": list(time_clip) if time_clip else None,
            "eeg_ch": eeg_label, "emg_ch": emg_label, "rec_name": rec_name, "tag": tag,
            "edf_names": edf_names, "edf_labels": edf_labels,
            "frac": frac}


# ------------------------------------------------------------------ iFLiP3
def task_discover_pka(rec_dir, start, log=print, progress=None, cancel=None):
    """Scan the session's sibling folders and auto-match gates (read-only)."""
    series = P.discover_series(rec_dir, resolve_gates=True, start=start,
                               log=log, progress=progress, cancel=cancel)
    return {"series": series, "rec_dir": str(rec_dir)}


def task_pka(run_dir, mat, caches, series, start, eeg_label, emg_label,
             rec_dir=None, time_clip=None, log=print, progress=None, cancel=None):
    """Run the notebook §9 iFLiP3 analysis for a finished REST run.

    ``series`` is the user's manually chosen list of dicts with ``label``,
    ``file``, optional ``bgfile``/``gate``, ``align``, ``apr`` and ``color``.
    Writes fig_pka_overlay_REST / fig_pka_qa_<label> / pka_mpet_<label>.csv into
    the run folder and records the configuration in run.json.

    The EEG/EMG spans come from the same notched 1 kHz caches the notebook
    plots (not from the EDF: its ±6.388 mV range clips the largest peaks).
    """
    from scipy.io import loadmat

    run_dir = Path(run_dir)
    if eeg_label not in caches or emg_label not in caches:
        raise RuntimeError(f"caches missing {eeg_label}/{emg_label}")
    log(f"notch {eeg_label}/{emg_label} spectrum input ...")
    eeg = C.notch50(np.load(caches[eeg_label], mmap_mode="r"))
    emg = C.notch50(np.load(caches[emg_label], mmap_mode="r"))
    n = min(len(eeg), len(emg))
    if time_clip is not None:      # GUI only clips from the start
        a = int((time_clip[0] or 0.0) * C.FS_OUT)
        b = n if time_clip[1] is None else min(int(time_clip[1] * C.FS_OUT), n)
        eeg, emg = eeg[a:b], emg[a:b]
        n = b - a

    score = loadmat(mat)["score"].flatten().astype(int)
    n_ep = len(score)
    vec = _mapped(score)
    hours = np.arange(n_ep) * EPOCH / 3600.0
    rec_s = len(eeg) / C.FS_OUT
    fd = SP.fig_data(eeg[:n_ep * int(C.FS_OUT * EPOCH)],
                     emg[:n_ep * int(C.FS_OUT * EPOCH)], 0.0)
    log(f"REST: {n_ep} epochs, {rec_s / 3600:.2f} h; spectrogram {fd['S'].shape}")

    pka_data = {}
    used = []
    for spec in series:
        if cancel is not None and cancel.is_set():
            raise RuntimeError("cancelled")
        if not spec.get("file"):
            log(f"[skip] {spec.get('label', '?')}: no iFLiP3 file selected")
            continue
        spec = dict(spec)
        if spec.get("align", "gate_window") == "gate_window" and not spec.get("gate"):
            if spec.get("gate_auto", True) and rec_dir:
                gate, match = P.choose_gate(spec["file"], rec_dir, start=start,
                                            log=log, cancel=cancel)
                if gate is not None:
                    spec["gate"] = str(gate)
                    spec["gate_match"] = match
            if not spec.get("gate"):
                log(f"[skip] {spec.get('label', '?')}: no alignment gate")
                continue
        d = P.load_series(spec, start, rec_s, log=log)
        if d is not None:
            pka_data[d["label"]] = d
            used.append(spec)
    if not pka_data:
        raise RuntimeError("No alignable iFLiP3 series (check file paths, BG header fields and gate dat)")

    for label, d in pka_data.items():
        P.bin_epochs(d, n_ep, EPOCH)

    # PKA artifacts go into their own timestamped subfolder: a manual re-run
    # (new files/apr) must never overwrite the previous analysis in this run.
    pka_dir = run_dir / f"pka_{time.strftime('%Y%m%d_%H%M%S')}"
    pka_dir.mkdir(parents=True, exist_ok=False)
    fig = SP.render_pka_overlay("REST", vec, hours, fd, pka_data, start, pka_dir,
                                eeg_label=eeg_label, emg_label=emg_label)
    _close(fig)
    log(f"Wrote: {pka_dir / 'fig_pka_overlay_REST.png'} / .pdf")

    outputs = {"dir": str(pka_dir), "overlay": str(pka_dir / "fig_pka_overlay_REST.png"),
               "qa": [], "csv": []}
    stats = {}
    for label, d in pka_data.items():
        csv = P.write_mpet_csv(pka_dir / f"pka_mpet_{label}.csv", label, d,
                               {"REST": vec}, n_ep, start, EPOCH)
        fig = SP.render_pka_qa(label, d, vec, pka_dir)
        _close(fig)
        st = P.state_stats(d, vec)
        # Only states that actually have epochs: keeps run.json valid JSON
        # (empty REM would otherwise serialise as NaN).
        stats[label] = {STATE_NAMES[int(s)]: v for s, v in st.items() if v["n"]}
        outputs["csv"].append(str(csv))
        outputs["qa"].append(str(pka_dir / f"fig_pka_qa_{label}.png"))
        log(f"  {label}: MPET 4s epoch median " +
            ", ".join(f"{STATE_NAMES[int(s)]} {v['median']:.3f} ns (n={v['n']})"
                      for s, v in st.items() if v["n"]))

    run_json = run_dir / "run.json"
    record = {}
    if run_json.exists():
        try:
            record = json.loads(run_json.read_text(encoding="utf-8"))
        except ValueError:
            record = {}
    record["pka"] = {
        "dir": pka_dir.name,
        "series": [{k: (str(v) if isinstance(v, Path) else v) for k, v in spec.items()}
                   for spec in used],
        "outputs": outputs,
        "stats": stats,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    run_json.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")

    return {"run_dir": str(run_dir), "overlay": outputs["overlay"],
            "qa": outputs["qa"], "csv": outputs["csv"], "stats": stats,
            "series": record["pka"]["series"]}


# ----------------------------------------------------------------- batch REST
def task_batch_rest(items, log=print, progress=None, cancel=None):
    """Run prepare + REST quick-check for several recordings sequentially.

    ``items``: list of dicts with keys ``rec_dir`` (required), and optional
    ``rec_name`` / ``start`` (ISO text) / ``time_clip`` / ``eeg`` / ``emg``
    (empty label -> auto-recommend from the §2.1 metrics). Each item reuses
    ``task_prepare`` / ``task_rest`` unchanged, so batch runs write exactly the
    same results folders as single runs. One failed item never stops the batch.
    """
    out = []
    total = len(items)
    for i, item in enumerate(items, 1):
        rec_dir = Path(item["rec_dir"])
        rec_name = item.get("rec_name") or rec_dir.name.split("_")[0]
        if cancel is not None and cancel.is_set():
            log(f"[batch] cancelled ({total - i + 1} remaining)")
            break
        progress(i, total, f"{rec_name}: preparing channels/cache")
        try:
            prep = task_prepare(rec_dir, log=log, cancel=cancel)
            channels, caches = prep["channels"], prep["caches"]
            eeg, emg = item.get("eeg") or "", item.get("emg") or ""
            if not eeg or not emg:
                rec = M.recommend(prep["summary"], channels)
                eeg, emg = rec.get("eeg") or "", rec.get("emg") or ""
                log(f"[batch] {rec_name}: channels not specified, auto-recommend EEG={eeg} EMG={emg}")
            start = None
            if item.get("start"):
                try:
                    start = datetime.fromisoformat(item["start"])
                except ValueError:
                    log(f"[batch] {rec_name}: START is not ISO, treating as no START")
            progress(i, total, f"{rec_name}: REST inference")
            run = task_rest(rec_dir, channels, caches, eeg, emg, start,
                            item.get("time_clip"), rec_name, log=log, cancel=cancel)
            out.append({"ok": True, "rec_dir": str(rec_dir), "rec_name": rec_name,
                        "prep": prep, "run": run})
            log(f"[batch] {rec_name} done: {run['run_dir']}")
        except Exception as exc:  # noqa: BLE001 - one bad recording must not stop the batch
            traceback.print_exc()
            out.append({"ok": False, "rec_dir": str(rec_dir), "rec_name": rec_name,
                        "error": f"{exc}"})
            log(f"[batch] {rec_name} failed: {exc}")
    return out


# ---------------------------------------------------------------------- intake
def task_intake(req, dataset_root, rest_ft_root, dry_run, log=print, progress=None, cancel=None):
    from gui import intake
    return intake.apply(req, dataset_root=dataset_root, rest_ft_root=rest_ft_root,
                        dry_run=dry_run, build=True, log=log)
