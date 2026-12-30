# -*- coding: utf-8 -*-
"""Notebook-identical staging figures (single implementation).

This module holds the plotting code of notebook section 7 (one figure per
method, comparison) and section 9.2/9.3 (iFLiP3 overlays and QA). The
generated notebook imports it, and ``gui/workers.py`` calls it too, so a GUI
quick run writes exactly the figure the notebook would have written.

Layout constants, colours, figure sizes and file names are the notebook's own;
do not fork them. ``fig_data`` computes the same per-frame Welch spectrogram,
but in 600 s chunks so an 11 h recording does not need a ~1.3 GB temporary
array. The spectrogram band is 0.5-20 Hz and the colour scale is the
notebook's own p2-p98 auto-limit (per figure).

The module deliberately does not import ``matplotlib.pyplot`` at import time:
the notebook uses the inline backend while the GUI sets Agg first, and
importing pyplot here would freeze whichever backend happened to be active.
"""
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
from scipy import signal

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
from matplotlib.colors import LinearSegmentedColormap

from convert_intan_to_edf import hampel_despike

FS = 1000
EPOCH = 4.0
STATE_NAMES = {0: "Unknown", 1: "Wake", 2: "NREM", 3: "REM"}
STATE_COLORS = {1: "#DC267F", 2: "#648FFF", 3: "#FFB000"}
SPEC_CMAP = LinearSegmentedColormap.from_list(
    "eeg_blue", ["#04072E", "#0B2FA6", "#1E78E0", "#35C8F0", "#F2EE5C"])
SPEC_FMAX = 20.0              # spectrogram frequency cap (Hz)
WAVE_GRAY_EEG, WAVE_GRAY_EMG = "#696969", "#8C8C8C"
STATE_TEXT = {1: "#B02163", 2: "#3D6BD6", 3: "#B87F00"}


def apply_style():
    """The notebook's global rcParams (idempotent)."""
    matplotlib.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8, "axes.labelsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    })


def _plt():
    """Import pyplot lazily and apply the notebook style."""
    import matplotlib.pyplot as plt
    apply_style()
    return plt


def _color_state_labels(ax):
    """Tint the hypnogram row labels (bottom->top: REM, NREM, Wake) with their state colors."""
    for tick, s in zip(ax.get_yticklabels(), (3, 2, 1)):
        tick.set_color(STATE_TEXT[s])


def _welch_chunks(x, fs=FS, nwin=2 * FS, hop=FS // 2, chunk_frames=1200):
    """Per-frame Welch over a long 1 kHz span without materialising all frames.

    Equivalent to ``signal.welch(x[idx], fs=fs, nperseg=nwin, axis=1)`` with
    ``idx`` stepping by ``hop``; frames are independent, so chunking changes
    only peak memory.
    """
    nframes = (len(x) - nwin) // hop + 1
    if nframes <= 0:
        raise ValueError(f"signal too short for a {nwin}-sample Welch window "
                         f"({len(x)} samples)")
    freqs = None
    parts = []
    for f0 in range(0, nframes, chunk_frames):
        f1 = min(f0 + chunk_frames, nframes)
        idx = np.arange(nwin)[None, :] + hop * np.arange(f0, f1)[:, None]
        f, pxx = signal.welch(x[idx], fs=fs, nperseg=nwin, axis=1)
        if freqs is None:
            freqs = f
        parts.append(pxx)
    return freqs, np.concatenate(parts, axis=0)


def fig_data(eeg_span, emg_span, t0_s, fs=FS):
    """Spectrogram (2 s window / 0.5 s hop, 0.5-20 Hz, log10) + 1 s min/max envelopes.

    eeg_span/emg_span start at recording second t0_s, so every time axis comes
    back in absolute recording hours and clipped windows keep their position.
    Display processing: the EEG span is Hampel-despiked (sparse electrode-pop
    artifacts would otherwise set the y-limit); the EMG span is shown raw.
    Colour scale is the notebook's p2-p98 auto-limit.
    """
    eeg_span = np.asarray(eeg_span, dtype=np.float64)
    emg_span = np.asarray(emg_span, dtype=np.float64)
    eeg_span = hampel_despike(eeg_span, fs)
    nwin, hop = 2 * fs, fs // 2
    freqs, Pxx = _welch_chunks(eeg_span, fs=fs, nwin=nwin, hop=hop)
    fmask = (freqs >= 0.5) & (freqs <= SPEC_FMAX)
    S = np.log10(Pxx[:, fmask].T)
    vmin = float(np.percentile(S, 2))
    vmax = float(np.percentile(S, 98))
    w = fs
    m_env = len(eeg_span) // w * w
    E_env = eeg_span[:m_env].reshape(-1, w)
    M_env = emg_span[:m_env].reshape(-1, w)
    eeg_lo, eeg_hi = E_env.min(1), E_env.max(1)
    emg_lo, emg_hi = M_env.min(1), M_env.max(1)
    return {"S": S, "freqs": freqs[fmask], "vmin": vmin, "vmax": vmax,
            "t_env": t0_s / 3600.0 + np.arange(m_env // w) / 3600.0,
            "eeg_lo": eeg_lo, "eeg_hi": eeg_hi,
            "eeg_ylim": float(np.percentile(np.maximum(np.abs(eeg_lo), np.abs(eeg_hi)), 95) * 1.2),
            "emg_lo": emg_lo, "emg_hi": emg_hi,
            "emg_ylim": float(np.percentile(np.maximum(np.abs(emg_lo), np.abs(emg_hi)), 99) * 1.3)}


def _clock_axis(ax, x0, x1, start_dt):
    """Secondary top axis: wall-clock labels when START is known, else elapsed hours."""
    sec = ax.secondary_xaxis("top", functions=(lambda h: h, lambda h: h))
    step = 0.5 if (x1 - x0) > 4 else (0.25 if (x1 - x0) > 1.5 else 0.1)
    tk = np.arange(x0, x1, step)
    sec.set_xticks(tk)
    if start_dt is not None:
        sec.set_xticklabels([(start_dt + timedelta(hours=float(t))).strftime("%H:%M") for t in tk],
                            fontsize=6.5)
    else:
        sec.set_xticklabels([f"{t:.1f}" for t in tk], fontsize=6.5)
    sec.tick_params(length=2, width=0.5, pad=1)
    sec.spines["top"].set_visible(False)


def render_method_figure(tool, vec, hours, fd, start_dt, out_dir, suffix="",
                         eeg_label="EEG1", emg_label="EMG1"):
    """One figure per method: hypnogram + EEG spectrogram + EEG/EMG envelopes.

    hours are the per-epoch absolute recording hours aligned to vec, fd comes
    from fig_data(); suffix (e.g. "_clip0-1800") is appended to the file names.
    eeg_label/emg_label are the channel roles printed on panels c/d.
    """
    plt = _plt()
    out_dir = Path(out_dir)
    vec = np.asarray(vec)
    x0, x1 = float(hours[0]), float(hours[-1])
    fig = plt.figure(figsize=(7.09, 5.6))
    gs = fig.add_gridspec(4, 1, height_ratios=[1.0, 2.3, 1.05, 1.05],
                          hspace=0.24, left=0.095, right=0.895, top=0.895, bottom=0.09)

    # a: hypnogram (state raster)
    axH = fig.add_subplot(gs[0])
    for s, ypos in [(3, 0), (2, 1), (1, 2)]:
        axH.fill_between(hours, ypos, ypos + 0.92, where=(vec == s),
                         step="mid", color=STATE_COLORS[s], lw=0, edgecolor="face")
    axH.set_yticks([0.46, 1.46, 2.46])
    axH.set_yticklabels(["REM", "NREM", "Wake"])
    _color_state_labels(axH)
    axH.set_ylim(-0.15, 3.4)
    axH.set_xlim(x0, x1)
    axH.set_xticklabels([])
    for sp in ["left", "bottom"]:
        axH.spines[sp].set_visible(False)
    axH.tick_params(length=0)

    # b: EEG spectrogram
    axS = fig.add_subplot(gs[1])
    im = axS.imshow(fd["S"], aspect="auto", origin="lower", cmap=SPEC_CMAP,
                    extent=[x0, x1, fd["freqs"][0], fd["freqs"][-1]],
                    vmin=fd["vmin"], vmax=fd["vmax"], interpolation="nearest")
    axS.set_ylabel("Frequency (Hz)")
    axS.set_yticks([1, 5, 10, 20])
    axS.set_xlim(x0, x1)
    axS.set_xticklabels([])
    cax = axS.inset_axes([1.012, 0.0, 0.022, 1.0])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(r"log$_{10}$ EEG power ($\mu$V$^2$/Hz)", fontsize=7)
    cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(labelsize=6.5, width=0.5, length=2)

    # c: raw EEG envelope (1 s min/max), NREM + REM shading
    axD = fig.add_subplot(gs[2])
    axD.fill_between(hours, -fd["eeg_ylim"], fd["eeg_ylim"], where=(vec == 2), step="mid",
                     color="#648FFF", alpha=0.12, lw=0)
    axD.fill_between(hours, -fd["eeg_ylim"], fd["eeg_ylim"], where=(vec == 3), step="mid",
                     color=STATE_COLORS[3], alpha=0.15, lw=0)
    axD.fill_between(fd["t_env"], fd["eeg_lo"], fd["eeg_hi"], color=WAVE_GRAY_EEG, lw=0)
    axD.set_ylim(-fd["eeg_ylim"], fd["eeg_ylim"])
    axD.set_xlim(x0, x1)
    axD.set_ylabel(f"EEG ($\\mu$V)\n{eeg_label}")
    eeg_yt = int(round(fd["eeg_ylim"] * 2 / 3 / 100) * 100)
    axD.set_yticks([-eeg_yt, 0, eeg_yt])
    axD.set_xticklabels([])

    # d: raw EMG envelope (mV), Wake shading
    axE = fig.add_subplot(gs[3])
    emg_mv = 1e-3
    axE.fill_between(hours, -fd["emg_ylim"] * emg_mv, fd["emg_ylim"] * emg_mv, where=(vec == 1), step="mid",
                     color="#DC267F", alpha=0.12, lw=0)
    axE.fill_between(fd["t_env"], fd["emg_lo"] * emg_mv, fd["emg_hi"] * emg_mv, color=WAVE_GRAY_EMG, lw=0)
    axE.set_ylim(-fd["emg_ylim"] * emg_mv, fd["emg_ylim"] * emg_mv)
    axE.set_xlim(x0, x1)
    axE.set_ylabel(f"EMG (mV)\n{emg_label}")
    axE.set_xlabel("Time since recording start (h)")
    emg_yt = round(fd["emg_ylim"] * 2 / 3 * emg_mv, 1)
    axE.set_yticks([-emg_yt, 0, emg_yt])

    _clock_axis(axH, x0, x1, start_dt)

    for ax, letter in [(axH, "a"), (axS, "b"), (axD, "c"), (axE, "d")]:
        ax.text(-0.078, 1.02, letter, transform=ax.transAxes,
                fontsize=10, fontweight="bold", va="bottom", ha="left")

    tot = max((vec > 0).sum(), 1)
    txt = ", ".join(f"{STATE_NAMES[s]} {100 * (vec == s).sum() / tot:.1f}%"
                    for s in (1, 2, 3) if (vec == s).any())
    fig.suptitle(f"Sleep staging — {tool}  ({txt})", fontsize=10, y=0.99)
    fig.savefig(out_dir / f"fig_staging_{tool}{suffix}.png", dpi=350)
    fig.savefig(out_dir / f"fig_staging_{tool}{suffix}.pdf")
    return fig


def render_comparison(vecs_plot, hours, start_dt, out_dir, suffix=""):
    """Comparison figure: one hypnogram row per method + consensus row (gray = disagree)."""
    plt = _plt()
    out_dir = Path(out_dir)
    fig = plt.figure(figsize=(7.09, 4.8))
    gs = fig.add_gridspec(len(vecs_plot) + 1, 1, height_ratios=[1] * len(vecs_plot) + [0.55],
                          hspace=0.42, left=0.06, right=0.985, top=0.9, bottom=0.1)
    x0, x1 = float(hours[0]), float(hours[-1])
    ref = next(iter(vecs_plot.values()))
    for i, (tool, vec) in enumerate(vecs_plot.items()):
        ax = fig.add_subplot(gs[i])
        for s, ypos in [(3, 0), (2, 1), (1, 2)]:
            ax.fill_between(hours, ypos, ypos + 0.92, where=(vec == s),
                            step="mid", color=STATE_COLORS[s], lw=0, edgecolor="face")
        ax.set_yticks([0.46, 1.46, 2.46])
        ax.set_yticklabels(["REM", "NREM", "Wake"], fontsize=6.5)
        _color_state_labels(ax)
        ax.set_ylim(-0.15, 3.4)
        ax.set_xlim(x0, x1)
        ax.text(0.012, 0.9, tool, transform=ax.transAxes, fontsize=8,
                fontweight="bold", va="top", ha="left",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=1.2))
        ax.set_xticklabels([])
        for sp in ["left", "bottom"]:
            ax.spines[sp].set_visible(False)
        ax.tick_params(length=0)
        if i == 0:
            _clock_axis(ax, x0, x1, start_dt)

    # bottom row: unanimous consensus (colored by state) vs disagreement (gray)
    axA = fig.add_subplot(gs[len(vecs_plot)])
    same = np.logical_and.reduce([v == ref for v in vecs_plot.values()])   # all methods equal
    for s in (1, 2, 3):
        axA.fill_between(hours, 0, 1, where=(ref == s) & same, step="mid",
                         color=STATE_COLORS[s], lw=0, edgecolor="face")
    axA.fill_between(hours, 0, 1, where=~same, step="mid", color="#D9D9D9", lw=0,
                     edgecolor="face")
    axA.set_ylim(0, 1)
    axA.set_xlim(x0, x1)
    axA.set_yticks([])
    axA.text(0.012, 0.9, "Consensus", transform=axA.transAxes, fontsize=7.5,
             fontweight="bold", va="top", ha="left",
             bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=1.2))
    axA.set_xlabel("Time since recording start (h)")
    for sp in ["left", "bottom"]:
        axA.spines[sp].set_visible(False)
    axA.tick_params(length=2, width=0.6)

    fig.suptitle("Sleep staging comparison — gray = methods disagree", fontsize=10, y=0.985)
    fig.savefig(out_dir / f"fig_methods_comparison{suffix}.png", dpi=350)
    fig.savefig(out_dir / f"fig_methods_comparison{suffix}.pdf")
    return fig


def render_pka_overlay(method, vec, hours, fd, pka_data, start_dt, out_dir,
                       eeg_label="EEG1", emg_label="EMG1"):
    """One overlay figure: hypnogram + spectrogram + EEG/EMG + one MPET panel per sensor.

    ``len(hours)`` is the plotted epoch count (already trimmed to the shortest
    staging vector); ``pka_data`` entries must carry ``mpet``, ``hours``, ``ep``
    and ``ylim`` (see pka_infer.bin_epochs).
    """
    plt = _plt()
    out_dir = Path(out_dir)
    vec = np.asarray(vec)[:len(hours)]
    n_series = len(pka_data)
    if n_series == 0:
        raise ValueError("pka_data is empty")
    x0, x1 = 0.0, float(hours[-1])
    ratios = [1.0, 2.1, 0.95, 0.95] + [1.25] * n_series   # a,b,c,d + one panel per sensor
    fig_h = 6.4 + 1.25 * (n_series - 1)                   # single sensor keeps the old 6.4 in
    tot = max((vec > 0).sum(), 1)
    txt = ", ".join(f"{STATE_NAMES[s]} {100 * (vec == s).sum() / tot:.1f}%" for s in (1, 2, 3))
    fig = plt.figure(figsize=(7.09, fig_h))
    gs = fig.add_gridspec(len(ratios), 1, height_ratios=ratios,
                          hspace=0.24, left=0.095, right=0.9, top=0.93, bottom=0.075)

    # a: hypnogram (this staging method)
    axH = fig.add_subplot(gs[0])
    for s, ypos in [(3, 0), (2, 1), (1, 2)]:
        axH.fill_between(hours, ypos, ypos + 0.92, where=(vec == s),
                         step="mid", color=STATE_COLORS[s], lw=0, edgecolor="face")
    axH.set_yticks([0.46, 1.46, 2.46])
    axH.set_yticklabels(["REM", "NREM", "Wake"])
    _color_state_labels(axH)
    axH.set_ylim(-0.15, 3.4)
    axH.set_xlim(x0, x1)
    axH.set_xticklabels([])
    for sp in ["left", "bottom"]:
        axH.spines[sp].set_visible(False)
    axH.tick_params(length=0)

    # b: EEG spectrogram (identical in every figure)
    axS = fig.add_subplot(gs[1])
    im = axS.imshow(fd["S"], aspect="auto", origin="lower", cmap=SPEC_CMAP,
                    extent=[x0, x1, fd["freqs"][0], fd["freqs"][-1]],
                    vmin=fd["vmin"], vmax=fd["vmax"], interpolation="nearest")
    axS.set_ylabel("Frequency (Hz)")
    axS.set_yticks([1, 5, 10, 20])
    axS.set_xlim(x0, x1)
    axS.set_xticklabels([])
    cb = fig.colorbar(im, cax=axS.inset_axes([1.012, 0.0, 0.022, 1.0]))
    cb.set_label(r"log$_{10}$ EEG power ($\mu$V$^2$/Hz)", fontsize=7)
    cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(labelsize=6.5, width=0.5, length=2)

    # c: EEG envelope
    axD = fig.add_subplot(gs[2])
    axD.fill_between(hours, -fd["eeg_ylim"], fd["eeg_ylim"], where=(vec == 2),
                     step="mid", color="#648FFF", alpha=0.12, lw=0)
    axD.fill_between(hours, -fd["eeg_ylim"], fd["eeg_ylim"], where=(vec == 3),
                     step="mid", color=STATE_COLORS[3], alpha=0.15, lw=0)
    axD.fill_between(fd["t_env"], fd["eeg_lo"], fd["eeg_hi"], color=WAVE_GRAY_EEG, lw=0)
    axD.set_ylim(-fd["eeg_ylim"], fd["eeg_ylim"])
    axD.set_xlim(x0, x1)
    axD.set_ylabel(f"EEG ($\\mu$V)\n{eeg_label}")
    axD.set_xticklabels([])
    eeg_yt = int(round(fd["eeg_ylim"] * 2 / 3 / 100) * 100)
    axD.set_yticks([-eeg_yt, 0, eeg_yt])

    # d: EMG envelope
    axE = fig.add_subplot(gs[3])
    axE.fill_between(hours, -fd["emg_ylim"] * 1e-3, fd["emg_ylim"] * 1e-3, where=(vec == 1),
                     step="mid", color="#DC267F", alpha=0.12, lw=0)
    axE.fill_between(fd["t_env"], fd["emg_lo"] * 1e-3, fd["emg_hi"] * 1e-3, color=WAVE_GRAY_EMG, lw=0)
    axE.set_ylim(-fd["emg_ylim"] * 1e-3, fd["emg_ylim"] * 1e-3)
    axE.set_xlim(x0, x1)
    axE.set_ylabel(f"EMG (mV)\n{emg_label}")
    axE.set_xticklabels([])
    emg_yt = round(fd["emg_ylim"] * 2 / 3 * 1e-3, 1)
    axE.set_yticks([-emg_yt, 0, emg_yt])

    # e, f, ...: one MPET panel per sensor (independent y-ranges)
    axP = []
    for i, (label, d) in enumerate(pka_data.items()):
        ylo, yhi = d["ylim"]
        ax = fig.add_subplot(gs[4 + i])
        ax.fill_between(hours, ylo, yhi, where=(vec == 2), step="mid",
                        color="#648FFF", alpha=0.10, lw=0)
        ax.fill_between(hours, ylo, yhi, where=(vec == 3), step="mid",
                        color=STATE_COLORS[3], alpha=0.12, lw=0)
        ax.plot(d["hours"], d["mpet"], lw=0.15, color=d["color"], alpha=0.35)
        ax.plot(hours, d["ep"], lw=0.8, color=d["color"])
        ax.set_xlim(x0, x1)
        ax.set_ylim(ylo, yhi)
        ax.set_ylabel(f"{label} MPET (ns)", color=d["color"])
        ax.tick_params(axis="y", labelcolor=d["color"])
        if i == n_series - 1:
            ax.set_xlabel("Time since recording start (h)")
        else:
            ax.set_xticklabels([])
        axP.append(ax)

    _clock_axis(axH, x0, x1, start_dt)
    panels = [(axH, "a"), (axS, "b"), (axD, "c"), (axE, "d")] + \
             [(ax, chr(ord("e") + i)) for i, ax in enumerate(axP)]
    for ax, letter in panels:
        ax.text(-0.078, 1.02, letter, transform=ax.transAxes,
                fontsize=10, fontweight="bold", va="bottom", ha="left")
    fig.suptitle(f"{method} staging ({txt}) — {' + '.join(pka_data)} iFLiP3 MPET",
                 fontsize=10, y=0.995)
    fig.savefig(out_dir / f"fig_pka_overlay_{method}.png", dpi=350)
    fig.savefig(out_dir / f"fig_pka_overlay_{method}.pdf")
    return fig


def render_pka_qa(label, d, vec, out_dir):
    """Per-series QA: background curve, raw vs corrected decay, MPET boxplot by state.

    ``vec`` is the staging vector used for the state split (REST in the
    notebook); ``d`` must carry ``res``, ``corr``, ``bg_curve``, ``ep`` and
    ``color``.
    """
    plt = _plt()
    out_dir = Path(out_dir)
    pka_res, pka_corr, bg_curve = d["res"], d["corr"], d["bg_curve"]
    mpet_ep = np.asarray(d["ep"], dtype=np.float64)
    lt = pka_res["LTTime"]
    bgc = bg_curve if bg_curve is not None else np.zeros(len(lt))
    dead = float(pka_res["header"].get("init.deadTime", 25.0)) / 1e9
    bg_eff = 1.0 - bgc.sum() * pka_res["fs"] * dead
    fig = plt.figure(figsize=(7.09, 4.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1.0], hspace=0.42, wspace=0.3,
                          left=0.09, right=0.985, top=0.9, bottom=0.12)

    # a: background lifetime curve (measured + dead-time corrected)
    axB = fig.add_subplot(gs[0, 0])
    axB.plot(lt, bgc, color="#696969", lw=0.9, label="measured BG")
    axB.plot(lt, bgc / bg_eff, color=d["color"], lw=0.9, ls="--", label="dead-time corrected")
    axB.set_xlabel("LTTime (ns)")
    axB.set_ylabel("Counts / 0.1 s")
    axB.set_title(f"Background curve (Σ = {bgc.sum():.0f} counts/0.1 s)"
                  + ("" if bg_curve is not None else " — none measured"), fontsize=8)
    axB.legend(fontsize=6.5, frameon=False)

    # b: session-mean decay, raw vs background-corrected (log scale)
    axC = fig.add_subplot(gs[1, 0])
    axC.plot(lt, pka_res["data"].mean(axis=1), color="#696969", lw=0.9, label="raw")
    axC.plot(lt, pka_corr.mean(axis=1), color=d["color"], lw=0.9, label="BG-corrected")
    axC.set_yscale("log")
    axC.set_xlabel("LTTime (ns)")
    axC.set_ylabel("Counts / 0.1 s (mean)")
    axC.legend(fontsize=6.5, frameon=False)

    # c: MPET per sleep state (4 s epoch means)
    axM = fig.add_subplot(gs[:, 1])
    vec = np.asarray(vec)[:mpet_ep.size]
    states = [s for s in (1, 2, 3) if np.isfinite(mpet_ep[vec == s]).any()]
    data_box = [mpet_ep[(vec == s) & np.isfinite(mpet_ep)] for s in states]
    labels = [f"{STATE_NAMES[s]}\n(n={a.size})" for s, a in zip(states, data_box)]
    try:
        bp = axM.boxplot(data_box, tick_labels=labels, showfliers=False, widths=0.55,
                         patch_artist=True, medianprops=dict(color="k", lw=1.0))
    except TypeError:      # matplotlib < 3.9
        bp = axM.boxplot(data_box, labels=labels, showfliers=False, widths=0.55,
                         patch_artist=True, medianprops=dict(color="k", lw=1.0))
    for patch, s in zip(bp["boxes"], states):
        patch.set_facecolor(STATE_COLORS[s])
        patch.set_alpha(0.55)
        patch.set_edgecolor("#444444")
        patch.set_linewidth(0.6)
    for i, a in enumerate(data_box):
        axM.text(i + 1, np.median(a), f"{np.median(a):.3f}", fontsize=6.5,
                 va="bottom", ha="center")
    axM.set_ylabel(f"{label} MPET per 4 s epoch (ns)")
    axM.set_title("state assignment: REST", fontsize=7.5, loc="right", color="#555555")

    fig.suptitle(f"{label} (iFLiP3) QA — background subtraction and state dependence",
                 fontsize=10, y=0.98)
    fig.savefig(out_dir / f"fig_pka_qa_{label}.png", dpi=350)
    fig.savefig(out_dir / f"fig_pka_qa_{label}.pdf")
    return fig


# ------------------------------------------------------------------- self-test
def _load_existing_png(path):
    plt = _plt()
    return plt.imread(str(path))


def self_test(log=print):
    """Regenerate the stored 7034emg2 REST figure and compare it pixel-wise."""
    import matplotlib
    matplotlib.use("Agg")
    from datetime import datetime
    from scipy.io import loadmat
    from gui.cache import notch50

    eeg_cache = ROOT / "edf" / "cache" / "7034emg2_amp-A-003_1000.npy"
    emg_cache = ROOT / "edf" / "cache" / "7034emg2_amp-A-002_1000.npy"
    mat = ROOT / "results" / "7034emg2_20261117_104622" / "7034emg2_REST_V2.0.mat"
    ref = ROOT / "results" / "7034emg2_20261117_104622" / "fig_staging_REST.png"
    for p in (eeg_cache, emg_cache, mat, ref):
        if not p.exists():
            raise FileNotFoundError(p)
    start = datetime(2026, 11, 11, 9, 59, 34)

    raw = loadmat(mat)["score"].flatten().astype(int)
    vec = np.array([{1: 1, 2: 2, 3: 3}.get(int(x), 0) for x in raw], dtype=int)
    n_ep = len(vec)
    # The stored figure used the notebook's notched 1 kHz cache (not the EDF:
    # the EDF's ±6.388 mV physical range clips the largest EMG samples).
    eeg = notch50(np.load(eeg_cache, mmap_mode="r"))[:n_ep * int(FS * EPOCH)]
    emg = notch50(np.load(emg_cache, mmap_mode="r"))[:n_ep * int(FS * EPOCH)]
    hours = np.arange(n_ep) * EPOCH / 3600.0

    # Historical p98 colour scale — the stored PNG was rendered with it; the
    # figure itself now covers 0.5-20 Hz, so re-bless the reference below.
    fd_ref = fig_data(eeg, emg, 0.0)
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        render_method_figure("REST", vec, hours, fd_ref, start, td,
                             eeg_label="EEG1", emg_label="EMG2")
        got = _load_existing_png(Path(td) / "fig_staging_REST.png")
    want = _load_existing_png(ref)
    assert got.shape == want.shape, (got.shape, want.shape)
    diff = np.abs(got.astype(np.float64) - want.astype(np.float64))
    mean_diff = float(diff.mean())
    max_diff = float(diff.max())
    log(f"pixel diff: mean {mean_diff:.4f}, max {max_diff:.4f} (0..1 scale)")
    assert mean_diff < 0.005 and max_diff < 10.0 / 255.0, (mean_diff, max_diff)

    assert abs(fd_ref["freqs"][-1] - SPEC_FMAX) < 1e-9, fd_ref["freqs"][-1]
    assert fd_ref["vmax"] == float(np.percentile(fd_ref["S"], 98)), fd_ref["vmax"]
    log("PASS staging_plot: 7034emg2 figure parity + 0.5-20 Hz band + p98 colour scale")
    return 0


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if not args.self_test:
        ap.error("only --self-test is implemented in this CLI")
    return self_test()


if __name__ == "__main__":
    sys.exit(main())
