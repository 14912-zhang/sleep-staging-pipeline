# -*- coding: utf-8 -*-
"""iFLiP3 reading, background correction, MPET and gate alignment.

Single implementation of notebook section 9.1 (and the 4 s binning / CSV of
section 9.2), imported by the generated notebook and by ``gui/workers.py``.
The GUI never re-implements the maths: it only collects the user's file paths
and apr values and calls ``load_series``.

File format (reverse-engineered from ``iFLiP3_readData.m``): an ASCII header of
``header.xxx = value;`` lines up to ``header_end``, then little-endian uint32
words ordered *nBins lifetime bins + 1 TTL-marks row* per 10 Hz sample per
detector channel (bin index fastest). Only detector channel 1 (index 0) is
used.

Alignment (``align``):
    ``"gate_window"``  the two-level gate dat brackets the acquisition; the
                       first/last iFLiP samples are mapped linearly onto the
                       gate's longest high plateau (absorbs clock drift).
    ``"start_time"``   map iFLiP t=0 with the header ``startTime`` relative to
                       the recording ``START`` (needs roughly synced PCs).
"""
import os
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EPOCH = 4.0
PKA_SPC = (0.4, 12.3)   # ns lifetime window used for MPET
PKA_T0 = None           # ns offset subtracted from MPET; None = header state.t0.Value
PKA_APR = 0.03          # default afterpulse ratio (per-series "apr" overrides)
FS_RAW = 30000          # Intan gate dat sampling rate
BG_MAX_BYTES = 1_000_000   # BG acquisitions are ~53 KB; real mains are >=55 MB

# Display metadata for the GUI auto-discovery. Folder names are NOT required to
# be one of these: an unknown folder (NE/GABA/...) keeps its own name and its
# apr must then be entered by the user.
NT_LABELS = {"PKA": "PKA", "5HT": "5HT", "5-HT": "5HT", "ACH": "ACh", "DA": "DA"}
NT_COLORS = {"PKA": "#B02163", "5HT": "#1B7F5A", "ACh": "#1B7F5A", "DA": "#7B4FA0"}
NT_APR = {"PKA": 0.03, "5HT": 0.078, "ACh": 0.078, "DA": 0.078}
NT_PALETTE = ["#B02163", "#1B7F5A", "#7B4FA0", "#C55A11", "#2E6FBF", "#8C564B", "#E377C2"]


def _parse_header_stream(f, path=None):
    """Parse the ASCII header of an open binary iFLiP3 file.

    Returns ``(header_dict, data_offset)`` where data_offset is the byte
    position of the first uint32 word. Pure text parsing, no payload read.
    """
    hdr = {}
    while True:
        line = f.readline()
        if not line:
            raise ValueError(f"header_end not found in {path}")
        txt = line.decode("ascii", errors="replace").strip()
        if txt == "header_end":
            break
        m = re.match(r"header\.([A-Za-z0-9_.]+)\s*=\s*(.+?);\s*$", txt)
        if not m:
            continue
        key, val = m.group(1), m.group(2).strip()
        if len(val) >= 2 and val[0] == "'" and val[-1] == "'":
            val = val[1:-1]
        else:
            try:
                val = float(val) if any(c in val for c in ".eE") else int(val)
            except ValueError:
                pass
        hdr[key] = val
    return hdr, f.tell()


def _parse_start_time(hdr):
    """iFLiP3 header startTime -> datetime (or None)."""
    txt = str(hdr.get("startTime", ""))
    for fmt in ("%d-%b-%Y %H:%M:%S.%f", "%d-%b-%Y %H:%M:%S"):
        try:
            return datetime.strptime(txt, fmt)
        except ValueError:
            continue
    return None


def read_iflip3(path):
    """Read an iFLiP3 file: ASCII header until 'header_end', then raw
    little-endian uint32 words ordered (bin fastest, channel, sample).

    Returns dict with header, data [nBins x nTime] float64 counts (detector
    channel 1), marks [nTime] (TTL row), LTTime [nBins] (ns), sample_time
    [nTime] (s, bin midpoints) and fs (Hz)."""
    with open(path, "rb") as f:
        hdr, offset = _parse_header_stream(f, path)
        words = np.fromfile(f, dtype="<u4")
    nch, nbins = int(hdr["acq.nChannels"]), int(hdr["acq.LTCurveLength"])
    row = nbins + 1                                        # + TTL marks row
    if words.size % (row * nch):
        raise ValueError(f"{path}: {words.size} words not divisible by {row} x {nch}")
    T = words.size // (row * nch)
    arr = words.reshape(T, nch, row).transpose(2, 0, 1)    # [row, T, nch]
    fs = float(hdr["state.samplingFreq.Value"])
    return {"header": hdr, "data": arr[:nbins, :, 0].astype(np.float64),
            "marks": arr[nbins, :, 0].copy(),
            "LTTime": np.arange(nbins) * float(hdr["acq.LTResolution"]),
            "sample_time": (np.arange(T) + 0.5) / fs, "fs": fs}


def read_iflip3_header(path):
    """Header-only iFLiP3 parse (no 55-200 MB payload read).

    Duration is derived from the file size: ``T = (size - data_offset) / 4 /
    ((nBins+1) * nChannels)`` because the header's ``state.acqTime.Value`` is
    unreliable (100000 s in most files, 14400 in one animal, 10 for BG).
    """
    with open(path, "rb") as f:
        hdr, offset = _parse_header_stream(f, path)
    nch, nbins = int(hdr["acq.nChannels"]), int(hdr["acq.LTCurveLength"])
    row = nbins + 1
    payload = os.path.getsize(path) - offset
    if payload <= 0 or payload % (4 * row * nch):
        raise ValueError(f"{path}: {payload} data bytes not divisible by "
                         f"4 x {row} x {nch}")
    words = payload // 4
    T = words // (row * nch)
    fs = float(hdr["state.samplingFreq.Value"])
    return {"path": Path(path), "header": hdr, "fs": fs, "n_bins": nbins,
            "n_channels": nch, "n_samples": T,
            "duration_s": max(T - 1, 0) / fs,       # sample_time[-1] - sample_time[0]
            "start_dt": _parse_start_time(hdr),
            "header_apr": hdr.get("state.afterpulseRatio.Value")}


def iflip3_mpet(res, bg_curve, spc_range, t0, afterpulse_ratio):
    """Replicate iFLiP3_calculateMPET.m: dead-time-corrected background
    subtraction over the full bin range, then MPET = sum(I*t)/sum(I) - t0 (ns)
    over the SPC window; NaN where the corrected total is not positive.
    Returns (mpet [nTime], corrected [nBins x nTime])."""
    data, lt, fs = res["data"], res["LTTime"], res["fs"]
    dead = float(res["header"].get("init.deadTime", 25.0)) / 1e9
    if t0 is None:
        t0 = float(res["header"].get("state.t0.Value", 0.0))
    bg = np.zeros(len(lt)) if bg_curve is None else np.asarray(bg_curve, np.float64)
    bg_count_eff = 1.0 - bg.sum() * fs * dead
    true_bg = bg / bg_count_eff
    raw_rate = data.sum(axis=0) * fs                       # counts/s per sample [nTime]
    count_eff = 1.0 - raw_rate * dead                      # per-sample dead-time efficiency
    eff_bg = true_bg[:, None] * count_eff[None, :]
    ap_bg = (raw_rate - true_bg.sum() * count_eff * fs) * afterpulse_ratio / (fs * data.shape[0])
    corrected = data - eff_bg - ap_bg[None, :]
    idx = (lt >= spc_range[0]) & (lt <= spc_range[1])
    tot = corrected[idx].sum(axis=0)
    wsum = (corrected[idx] * lt[idx][:, None]).sum(axis=0)
    mpet = np.full(data.shape[1], np.nan)
    v = tot > 0
    mpet[v] = wsum[v] / tot[v] - t0
    return mpet, corrected


def find_gate_window(path, fs, chunk_s=60, n_probe=16,
                     bridge_s=0.1, min_high_s=0.05, red_s=0.1):
    """Longest high run of a two-level gate (chunked single pass, spike-immune).

    Levels are estimated from n_probe one-second blocks spread across the
    file, so single-sample +32k glitches on an analog input cannot be mistaken
    for the gate. The raw samples are then reduced to red_s block medians
    (0.1 s = 3000 samples @30 kHz) before run detection: impulsive
    interference that repeatedly pulls samples across the threshold never
    dominates a median block, so it cannot chop the plateau into runs.
    High runs shorter than min_high_s are discarded as noise, then runs
    separated by low gaps of at most bridge_s are merged.
    Returns (rise_s, fall_s, info) where fall is the *last* active sample
    (legacy convention, on the red_s grid) and info carries the threshold,
    the reduction resolution and raw/substantive/merged run counts."""
    n = os.path.getsize(path) // 2
    means = []
    for i in range(n_probe):
        off = (n // n_probe) * i
        means.append(np.fromfile(path, dtype=np.int16, count=min(fs, n - off),
                                 offset=off * 2).astype(np.float64).mean())
    means = np.asarray(means)
    lo, hi = float(means.min()), float(means.max())
    if hi - lo < 1.0:
        raise RuntimeError(f"{path}: no two-level gate (probe means {lo:.0f}..{hi:.0f})")
    thr = (lo + hi) / 2.0
    upper = hi > lo                              # active level is the larger value

    red = max(1, int(round(red_s * fs)))         # reduction block, in samples
    if n < 4 * red:                              # tiny file: weaker reduction
        red = max(1, n // 4)
    y = []                                       # per-block medians
    for s in range(0, n, chunk_s * fs):
        x = np.fromfile(path, dtype=np.int16, count=min(chunk_s * fs, n - s),
                        offset=s * 2).astype(np.float64)
        if x.size == 0:
            break
        m = (x.size // red) * red
        if m:
            y.append(np.median(x[:m].reshape(-1, red), axis=1))
        if x.size > m:                           # ragged tail -> one mean block
            y.append(np.array([x[m:].mean()]))
    y = np.concatenate(y)
    b = (y > thr) if upper else (y < thr)        # gate-high blocks

    bp = np.concatenate(([0], b.astype(np.int8), [0]))
    d = np.diff(bp)
    starts = np.flatnonzero(d == 1)              # first block of each high run
    ends = np.flatnonzero(d == -1)               # exclusive end, same units
    if not starts.size:
        raise RuntimeError(f"{path}: no gate run found (lo {lo:.0f}, hi {hi:.0f}, thr {thr:.0f})")

    min_high = max(1, int(round(min_high_s * fs / red)))    # in blocks
    bridge = max(1, int(round(bridge_s * fs / red)))        # in blocks
    substantive = [(a, e) for a, e in zip(starts, ends) if e - a >= min_high]
    substantive = substantive or list(zip(starts, ends))
    merged = []
    for a, e in substantive:
        if merged and a - merged[-1][1] <= bridge:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((a, e))
    best = max(merged, key=lambda r: r[1] - r[0])
    info = dict(lo=lo, hi=hi, thr=thr, red_s=red / fs, n_blocks=int(y.size),
                n_runs=int(starts.size), n_substantive=len(substantive),
                n_merged=len(merged), span_s=(best[1] - best[0]) * red / fs)
    return best[0] * red / fs, (best[1] * red - 1) / fs, info


def find_gate_edges(path, fs):
    """Backward-compatible wrapper: (rise, fall) of the longest gate run."""
    rise, fall, _ = find_gate_window(path, fs)
    return rise, fall


# ------------------------------------------------------------------ discovery
_GATE_CACHE = {}


def gate_window_cached(path, fs=FS_RAW, log=None):
    """`find_gate_window` with a per-process cache (keyed path+size+mtime).

    The discovery pass and the analysis pass share the cache, so a 4-11 h gate
    dat is scanned at most once per GUI session.
    """
    path = Path(path)
    try:
        st = path.stat()
        key = (str(path), st.st_size, st.st_mtime_ns)
    except OSError:
        key = (str(path), None, None)
    if key not in _GATE_CACHE:
        if log:
            log(f"[gate] {path.name}: scanning two-level plateau ...")
        try:
            _GATE_CACHE[key] = find_gate_window(path, fs)
        except Exception as exc:  # noqa: BLE001 - reported to the GUI log
            if log:
                log(f"[gate] {path.name}: {exc}")
            _GATE_CACHE[key] = None
    elif log:
        log(f"[gate] {path.name}: reused cached plateau")
    return _GATE_CACHE[key]


def default_apr(label):
    """Historical per-label apr, or None for an unknown neurotransmitter."""
    return NT_APR.get(label)


def infer_label(folder_name, main_path):
    """Series label from the leaf folder name, with a legacy-layout fallback.

    A known leaf (PKA/5HT/ACh/DA, any case) is canonicalised. An unknown leaf
    keeps its own name (NE/GABA/...). Only for date-like legacy folders
    (Animal7000/7001's `20261018`) do we look up the ancestors for exactly
    one known token, so a grouping folder such as `DA+PKA` can never rename
    an unknown leaf.
    """
    leaf = Path(folder_name).name
    canon = NT_LABELS.get(leaf.strip().upper())
    if canon:
        return canon
    if re.fullmatch(r"[0-9_.-]+", leaf.strip()):
        hits = set()
        p = Path(main_path).parent
        for _ in range(3):                       # date folder, animal, group
            up = p.name.strip().upper()
            if up in NT_LABELS:
                hits.add(NT_LABELS[up])
            else:
                found = {v for k, v in NT_LABELS.items() if k in up}
                if len(found) == 1:
                    hits |= found
            if p.parent == p:
                break
            p = p.parent
        if len(hits) == 1:
            return hits.pop()
    return leaf


def _is_bg(path):
    """BG acquisitions are ~53 KB and/or start with 'BG'; mains are >=55 MB."""
    try:
        size = path.stat().st_size
    except OSError:
        return False
    return path.name.upper().startswith("BG") or size < BG_MAX_BYTES


def _bg_token(name):
    m = re.search(r"BG[0-9]+(?:\.[0-9]+)?", name, re.I)
    return m.group(0).upper() if m else None


def _match_bg(main, bgs, log=print):
    """Pick the background acquisition of one main file (same folder)."""
    if not bgs:
        log(f"[discover] {main.name}: no background file — zero-background MPET")
        return None
    token = _bg_token(main.name)
    hits = [b for b in sorted(bgs) if token and b.name.upper().startswith(token)]
    if len(hits) == 1:
        return hits[0]
    if len(hits) > 1:
        log(f"[discover] {main.name}: {len(hits)} BG files match token {token}; "
            f"using {hits[0].name}")
        return hits[0]
    if len(bgs) == 1:
        if token:
            log(f"[discover] {main.name}: BG {bgs[0].name} does not match token {token}; "
                f"using it by folder membership")
        return bgs[0]
    log(f"[discover] {main.name}: {len(bgs)} BG files and no token match; using {sorted(bgs)[0].name}")
    return sorted(bgs)[0]


def _iflip3_files(root):
    """`.iFLiP3` files directly in `root` plus its `BG+EEG/` child."""
    root = Path(root)
    files = []
    try:
        files += [p for p in root.iterdir() if p.is_file() and p.suffix.lower() == ".iflip3"]
    except OSError:
        return files
    try:
        for sub in root.iterdir():
            if sub.is_dir() and sub.name.strip().lower() in ("bg+eeg", "bg + eeg"):
                files += [p for p in sub.iterdir()
                          if p.is_file() and p.suffix.lower() == ".iflip3"]
    except OSError:
        pass
    return files


def _source_dirs(rec_dir):
    """Session folder itself + its immediate siblings (leaf NT or date folders)."""
    rec_dir = Path(rec_dir).resolve()
    dirs = [rec_dir]
    try:
        for sub in sorted(rec_dir.parent.iterdir()):
            if sub.is_dir() and sub.resolve() != rec_dir:
                dirs.append(sub)
    except OSError:
        pass
    return dirs


def gate_candidates(rec_dir):
    """All `board-ANALOG-IN-*.dat` files of the Intan session."""
    rec_dir = Path(rec_dir)
    try:
        return sorted(p for p in rec_dir.iterdir()
                      if p.is_file() and p.name.lower().startswith("board-analog-in-")
                      and p.suffix.lower() == ".dat")
    except OSError:
        return []


def choose_gate(main_path, rec_dir, start=None, log=print, progress=None, cancel=None):
    """Match one iFLiP3 acquisition to the Intan gate channel.

    Score = 10·|gate_span − iFLiP_span| + |startTime − (START + gate_rise)|:
    the plateau length is the primary signal (the two PCs may disagree on
    wall-clock), the clock offset breaks ties. Returns ``(gate_path, match)``.
    """
    hdr_info = read_iflip3_header(main_path)
    cands = gate_candidates(rec_dir)
    if not cands:
        log(f"[discover] {Path(main_path).name}: no board-ANALOG-IN-*.dat in {rec_dir}")
        return None, {}
    results = []
    for i, g in enumerate(cands):
        if cancel is not None and cancel.is_set():
            raise RuntimeError("cancelled")
        if progress is not None:
            progress(i, len(cands), f"gate {g.name}")
        got = gate_window_cached(g, log=log)
        if got is None:
            continue
        rise, fall, _info = got
        span = fall - rise
        dspan = abs(span - hdr_info["duration_s"])
        dsigned = None
        if hdr_info["start_dt"] is not None and start is not None:
            dsigned = (hdr_info["start_dt"] -
                       (start + timedelta(seconds=rise))).total_seconds()
        dstart = abs(dsigned) if dsigned is not None else 0.0
        score = 10.0 * dspan + dstart
        results.append((score, g, dsigned, dspan, rise, fall))
        extra = f", Δstart {dsigned:+.1f} s" if dsigned is not None else ", Δstart n/a"
        log(f"[discover] {Path(main_path).name} vs {g.name}: "
            f"plateau {rise:.3f}-{fall:.3f} s (span {span:.2f} s), "
            f"Δspan {dspan:+.3f} s{extra}, score {score:.1f}")
    if not results:
        return None, {}
    best = min(results, key=lambda r: r[0])
    score, g, dsigned, dspan, rise, fall = best
    if score > 120.0:
        log(f"[discover] [warn] best gate {g.name} is a weak match "
            f"(score {score:.1f}); please verify the gate column")
    match = {"delta_start": abs(dsigned) if dsigned is not None else None,
             "delta_start_signed": dsigned, "delta_span": dspan,
             "score": score, "gate_rise": rise, "gate_fall": fall}
    return g, match


def discover_series(rec_dir, resolve_gates=False, start=None, log=print, progress=None,
                    cancel=None):
    """Find every iFLiP3/neurotransmitter group around an Intan session.

    Folder names are free-form: every sibling folder (or the session folder
    itself) containing a main `.iFLiP3` becomes one series. Main vs background
    is decided by size/name; BG matching is by `BG<n>.<m>` token then folder
    membership. With ``resolve_gates=True`` each main is matched to one of
    the session's `board-ANALOG-IN-*.dat` (see ``choose_gate``).
    """
    rec_dir = Path(rec_dir)
    specs = []
    used = {}
    for root in _source_dirs(rec_dir):
        if cancel is not None and cancel.is_set():
            raise RuntimeError("cancelled")
        files = _iflip3_files(root)
        if not files:
            continue
        mains = [p for p in files if not _is_bg(p)]
        bgs = [p for p in files if _is_bg(p)]
        if not mains:
            continue
        for main in sorted(mains):
            if cancel is not None and cancel.is_set():
                raise RuntimeError("cancelled")
            base = infer_label(root.name, main)
            count = used.get(base, 0)
            used[base] = count + 1
            label = base if count == 0 else f"{base}-{count + 1}"
            hdr_info = read_iflip3_header(main)
            bg = _match_bg(main, bgs, log=log)
            color = NT_COLORS.get(base) or NT_PALETTE[len(specs) % len(NT_PALETTE)]
            spec = {"label": label, "color": color, "align": "gate_window",
                    "apr": default_apr(base), "apr_hint": hdr_info["header_apr"],
                    "file": str(main), "bgfile": str(bg) if bg else None,
                    "gate": None, "gate_auto": True, "gate_match": None,
                    "folder": str(root), "main": main.name}
            if spec["apr"] is None:
                hint = f" header apr={hdr_info['header_apr']}" if hdr_info["header_apr"] is not None else ""
                log(f"[discover] {label}: unknown transmitter name; apr must be entered manually.{hint}")
            if resolve_gates:
                gate, match = choose_gate(main, rec_dir, start=start, log=log,
                                          progress=progress, cancel=cancel)
                if gate is not None:
                    spec["gate"] = str(gate)
                    spec["gate_match"] = match
                elif hdr_info["start_dt"] is not None and start is not None:
                    spec["align"] = "start_time"
                    spec["gate_auto"] = False
                    log(f"[discover] {label}: no usable gate; falling back to start_time")
                else:
                    spec["gate_auto"] = False
                    log(f"[discover] [warn] {label}: no gate and no startTime; select a dat manually")
            specs.append(spec)
    return specs


def load_series(spec, start, rec_s, spc=PKA_SPC, t0=PKA_T0, default_apr=PKA_APR,
                log=print):
    """Read one iFLiP3 series, subtract its background and map it to recording hours.

    ``spec`` keys: ``label`` (required), ``file`` (required), ``gate`` (required
    for ``align='gate_window'``), ``bgfile`` (optional), ``align``, ``apr``,
    ``color``. Returns the notebook-shaped dict used by the overlay/QA plots,
    or ``None`` when a required file is missing or the anchor is unusable.
    """
    label = spec["label"]
    f = Path(spec["file"])
    gate = Path(spec["gate"]) if spec.get("gate") else None
    align = spec.get("align", "gate_window")
    missing = [p for p in (f,) if not p.exists()]
    if align == "gate_window" and (gate is None or not gate.exists()):
        missing.append(gate if gate is not None else "gate dat (not selected)")
    if missing:
        log(f"[skip] {label}: missing " + ", ".join(str(p) for p in missing))
        return None

    res = read_iflip3(f)
    hdr = res["header"]
    bgf = Path(spec["bgfile"]) if spec.get("bgfile") else None
    bg_res = None
    if bgf is None:
        bg_curve = None
        log(f"[{label}] [warn] no background file — subtracting zero background")
    elif not bgf.exists():
        bg_curve = None
        log(f"[{label}] [warn] background file missing: {bgf} — subtracting zero background")
    else:
        bg_res = read_iflip3(bgf)
        for key in ("acq.nChannels", "acq.LTCurveLength", "acq.LTResolution",
                    "state.samplingFreq.Value", "init.deadTime"):
            if bg_res["header"].get(key) != hdr.get(key):
                raise ValueError(
                    f"[{label}] background {bgf} does not match {f}: "
                    f"{key} = {bg_res['header'].get(key)!r} vs {hdr.get(key)!r}")
        bg_curve = bg_res["data"].mean(axis=1)
        log(f"[{label}] background {bgf.name}: {bg_res['data'].shape[1]} samples, "
            f"{bg_curve.sum() * bg_res['fs']:.0f} counts/s")
    apr = float(spec.get("apr", default_apr))
    log(f"[{label}] {res['data'].shape[1]:,} samples @ {res['fs']:g} Hz = "
        f"{res['sample_time'][-1]:.1f} s, {res['data'].shape[0]} bins @ "
        f"{hdr['acq.LTResolution']} ns, marks all zero: {bool((res['marks'] == 0).all())}, "
        f"header afterpulseRatio {hdr.get('state.afterpulseRatio.Value', 'n/a')}, "
        f"using apr {apr:g}")

    mpet, corr = iflip3_mpet(res, bg_curve, spc, t0, apr)
    log(f"[{label}] MPET (ns): finite {np.isfinite(mpet).mean() * 100:.2f}%, "
        f"median {np.nanmedian(mpet):.3f}, p0.5-p99.5 "
        f"{np.nanpercentile(mpet, 0.5):.3f} - {np.nanpercentile(mpet, 99.5):.3f}")

    t_first, t_last = res["sample_time"][0], res["sample_time"][-1]
    flim_start_dt = _parse_start_time(hdr)

    if align == "start_time":
        if flim_start_dt is None or start is None:
            log(f"[skip] {label}: align='start_time' needs the startTime header and START")
            return None
        off = (flim_start_dt - start).total_seconds()
        hours = (off + (res["sample_time"] - t_first)) / 3600.0
        log(f"[{label}] start_time anchor -> iFLiP t=0 at {off:+.1f} s into the recording "
            f"({flim_start_dt:%H:%M:%S.%f} vs START {start:%H:%M:%S})")
    else:
        got = gate_window_cached(gate, FS_RAW, log=log)
        if got is None:
            log(f"[skip] {label}: gate {gate} could not be decoded")
            return None
        gate_rise_s, gate_fall_s, ginfo = got
        span, gate_span = t_last - t_first, gate_fall_s - gate_rise_s
        log(f"[{label}] gate {gate_rise_s:.3f} - {gate_fall_s:.3f} s ({gate_span:.2f} s, "
            f"{ginfo['n_runs']} run(s), thr {ginfo['thr']:.0f}) vs iFLiP span {span:.2f} s "
            f"-> {gate_span - span:+.3f} s")
        scale = gate_span / span
        hours = (gate_rise_s + (res["sample_time"] - t_first) * scale) / 3600.0
        log(f"[{label}] gate_window anchor, clock drift {abs(scale - 1) * 1e6:.0f} ppm")
        if flim_start_dt is not None and start is not None:
            off = (flim_start_dt - (start + timedelta(seconds=gate_rise_s))).total_seconds()
            log(f"[{label}] wall-clock cross-check: startTime vs gate rise -> {off:+.1f} s")

    inside = (hours >= 0) & (hours <= rec_s / 3600.0)
    log(f"[{label}] mapped to {hours[0]:.3f} - {hours[-1]:.3f} h, "
        f"{inside.mean() * 100:.1f}% inside the recording")
    return {"label": label, "res": res, "mpet": mpet, "corr": corr, "bg_curve": bg_curve,
            "hours": hours, "color": spec.get("color", "#B02163"),
            "align": align, "apr": apr, "file": str(f),
            "bgfile": str(bgf) if bgf else None, "gate": str(gate) if gate else None}


def bin_epochs(d, n_ep, epoch=EPOCH):
    """4 s epoch mean of MPET + the per-sensor y-range (in place)."""
    ep_ix = np.floor(d["hours"] * 3600.0 / epoch).astype(int)
    ok = (ep_ix >= 0) & (ep_ix < n_ep) & np.isfinite(d["mpet"])
    ep = np.full(n_ep, np.nan)
    _s = np.bincount(ep_ix[ok], weights=d["mpet"][ok], minlength=n_ep)
    _c = np.bincount(ep_ix[ok], minlength=n_ep)
    _m = _c > 0
    ep[_m] = _s[_m] / _c[_m]
    d["ep"] = ep
    _lo, _hi = np.nanpercentile(ep[_m], [0.5, 99.5]) if _m.any() else (0.0, 1.0)
    _pad = 0.08 * ((_hi - _lo) if _hi > _lo else 1.0)
    d["ylim"] = (_lo - _pad, _hi + _pad)
    return d


def write_mpet_csv(path, label, d, vecs, n_ep, start, epoch=EPOCH):
    """Per-sample MPET + one state column per staging method (notebook 9.2)."""
    import pandas as pd

    t_s = d["hours"] * 3600.0
    if start is not None:
        dtxt = [(start + timedelta(seconds=float(t))).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
                for t in t_s]
    else:
        dtxt = [""] * t_s.size
    st_ix = np.floor(t_s / epoch).astype(int)
    valid = (st_ix >= 0) & (st_ix < n_ep)
    cols = {}
    for method, vec_m in vecs.items():
        vcol = np.zeros(t_s.size, dtype=int)
        vcol[valid] = vec_m[:n_ep][st_ix[valid]]
        cols[f"state_{method}"] = vcol
    out = {"time_s": t_s, "datetime": dtxt, "mpet_ns": d["mpet"],
           "state": cols.get("state_REST", np.zeros(t_s.size, dtype=int))}
    out.update(cols)
    pd.DataFrame(out).to_csv(path, index=False)
    return Path(path)


def state_stats(d, vec):
    """Per-state n / median / mean / quartiles of the 4 s epoch MPET (GUI table)."""
    ep = np.asarray(d["ep"], dtype=np.float64)
    vec = np.asarray(vec)[:ep.size]
    out = {}
    for s in (1, 2, 3):
        a = ep[(vec == s) & np.isfinite(ep)]
        out[s] = {"n": int(a.size),
                  "median": float(np.median(a)) if a.size else float("nan"),
                  "mean": float(a.mean()) if a.size else float("nan"),
                  "q25": float(np.percentile(a, 25)) if a.size else float("nan"),
                  "q75": float(np.percentile(a, 75)) if a.size else float("nan")}
    return out


# ------------------------------------------------------------------- self-test
def self_test(log=print):
    """Recompute the 7004b PKA CSV from the raw iFLiP3/gate files and compare."""
    import tempfile
    import pandas as pd
    from scipy.io import loadmat

    run = ROOT / "results" / "7004b_20261105_210557"
    csv_ref = run / "pka_mpet_PKA.csv"
    mat = run / "7004b_REST_V2.0.mat"
    animal = Path("E:/睡眠课题/神经递质/EEG EMG+PKA/5HT+PKA/Animal7004")
    spec = dict(label="PKA", color="#B02163", align="gate_window", apr=0.03,
                file=animal / "PKA" / "Aniaml7004_BG2.1_PKA001.iFLiP3",
                bgfile=animal / "PKA" / "BG2.1_PKA001.iFLiP3",
                gate=animal / "7004_261030_180632" / "board-ANALOG-IN-1.dat")
    inputs = [csv_ref, mat, spec["file"], spec["bgfile"], spec["gate"]]
    missing = [str(p) for p in inputs if not Path(p).exists()]
    if missing:
        log("[skip] pka_infer self-test: 7004 inputs not found (raw data moved/unmounted):")
        for p in missing:
            log(f"       {p}")
        return 0

    raw = loadmat(mat)["score"].flatten().astype(int)
    vec = np.array([{1: 1, 2: 2, 3: 3}.get(int(x), 0) for x in raw], dtype=int)
    n_ep = len(vec)
    start = datetime(2026, 10, 30, 18, 6, 32)
    d = load_series(spec, start, n_ep * EPOCH, log=log)
    assert d is not None
    bin_epochs(d, n_ep)

    with tempfile.TemporaryDirectory() as td:
        got_path = Path(td) / "pka_mpet_PKA.csv"
        write_mpet_csv(got_path, "PKA", d, {"REST": vec}, n_ep, start)
        got = pd.read_csv(got_path)
        want = pd.read_csv(csv_ref)
        assert len(got) == len(want), (len(got), len(want))
        dt = np.abs(got["time_s"].to_numpy() - want["time_s"].to_numpy())
        dm = np.abs(got["mpet_ns"].to_numpy() - want["mpet_ns"].to_numpy())
        finite = np.isfinite(dm)
        log(f"CSV parity: max|dt|={np.nanmax(dt):.3e} s, "
            f"max|dMPET|={np.nanmax(dm[finite]):.3e} ns, "
            f"NaN mismatch={int((~finite).sum() - (~np.isfinite(want['mpet_ns'].to_numpy())).sum())}")
        # The MPET values are identical. The time axis can differ by up to one
        # 0.1 s gate block: this 2026-11-05 run predates the block-median gate
        # detector (2026-11-09), which snaps edges to the 0.1 s grid.
        assert np.nanmax(dt) < 0.1, np.nanmax(dt)
        if np.nanmax(dt) > 1e-6:
            log("  [note] historical gate grid (pre-2026-11-09 run): time axis within 0.1 s")
        assert np.nanmax(dm[finite]) < 1e-8, np.nanmax(dm[finite])
        assert np.array_equal(got["state_REST"].to_numpy(), want["state_REST"].to_numpy())
        log("PASS pka_infer: 7004b MPET CSV parity (MPET exact; time < 0.1 s; REST state exact)")

        # QA figure from the same inputs (background curve + state boxplot).
        import staging_plot as SP
        SP.render_pka_qa("PKA", d, vec, td)
        qa_ref = run / "fig_pka_qa_PKA.png"
        if qa_ref.exists():
            a = SP._load_existing_png(Path(td) / "fig_pka_qa_PKA.png")
            b = SP._load_existing_png(qa_ref)
            if a.shape == b.shape:
                diff = float(np.abs(a.astype(np.float64) - b.astype(np.float64)).mean())
                log(f"QA figure mean pixel diff {diff:.4f} (0..1 scale)")
                assert diff < 0.02, diff
            else:
                log(f"QA figure shape differs ({a.shape} vs {b.shape}) — skipped pixel compare")
        log("PASS pka_infer: QA figure regenerated")

        # ---------------------------------------------------------- discovery
        R = Path("E:/睡眠课题/神经递质/EEG EMG+PKA")
        sess = animal / "7004_261030_180632"
        groups = discover_series(sess, resolve_gates=False, log=log)
        assert len(groups) == 2, groups
        by = {s["label"]: s for s in groups}
        assert set(by) == {"PKA", "5HT"}, by.keys()
        assert Path(by["PKA"]["file"]).name == "Aniaml7004_BG2.1_PKA001.iFLiP3"
        assert Path(by["PKA"]["bgfile"]).name == "BG2.1_PKA001.iFLiP3"
        assert Path(by["5HT"]["file"]).name == "Animal7004_BG2.3_5HT001.iFLiP3"
        assert Path(by["5HT"]["bgfile"]).name == "BG2.3_5HT001.iFLiP3"
        assert by["PKA"]["apr"] == 0.03 and by["5HT"]["apr"] == 0.078
        log("PASS pka_infer: 7004 discovery -> PKA + 5HT (mains/BGs/apr exact)")

        def discover_if_exists(path, **kw):
            if not Path(path).exists():
                log(f"[skip] discovery test: {path} not found")
                return None
            return discover_series(path, resolve_gates=False, log=log, **kw)

        g7019 = discover_if_exists(R / "5HT+PKA" / "Animal7019" / "1" / "7019_261030_103155")
        if g7019 is not None:
            assert len(g7019) == 2, g7019
            assert all(s["bgfile"] is None for s in g7019), g7019
            log("PASS pka_infer: Animal7019/1 -> PKA + 5HT, no BG (zero background)")

        g18 = discover_if_exists(R / "ACh+PKA" / "Animal7018新" / "7018_261112_161533")
        if g18 is not None:
            ach = next(s for s in g18 if s["label"] == "ACh")
            assert Path(ach["file"]).name == "Animal7018_BG2.2_ACh001.iFLiP3", ach
            # The 53 KB ACh001.iFLiP3 does not start with "BG" but is a BG.
            assert Path(ach["bgfile"]).name == "ACh001.iFLiP3", ach
            log("PASS pka_infer: 53 KB non-BG-named ACh001.iFLiP3 classified as BG")

        g7000 = discover_if_exists(R / "单PKA" / "Animal7000" / "7000_261018_112936")
        if g7000 is not None:
            assert len(g7000) == 1, g7000
            s = g7000[0]
            assert s["label"] == "PKA", s
            assert Path(s["file"]).name == "Animal7000-BG2.2001.iFLiP3", s
            assert Path(s["bgfile"]).name == "BG2.2001.iFLiP3", s
            log("PASS pka_infer: Animal7000 date-folder + BG+EEG layout -> PKA")

        assert infer_label("NE", animal / "NE" / "main.iFLiP3") == "NE"
        assert default_apr("NE") is None
        assert infer_label("20261018", R / "单PKA" / "Animal7000" / "20261018" / "main.iFLiP3") == "PKA"
        log("PASS pka_infer: unknown leaf keeps its name and requires manual apr")

        # gate matching: PKA -> IN-1, 5HT -> IN-2
        g1, m1 = choose_gate(spec["file"], sess, start=start, log=log)
        assert g1 is not None and g1.name == "board-ANALOG-IN-1.dat", (g1, m1)
        g2, m2 = choose_gate(by["5HT"]["file"], sess, start=start, log=log)
        assert g2 is not None and g2.name == "board-ANALOG-IN-2.dat", (g2, m2)
        log(f"PASS pka_infer: gate auto-match PKA->IN-1 (Δstart {m1['delta_start']:+.1f} s, "
            f"Δspan {m1['delta_span']:.3f} s), 5HT->IN-2 (Δstart {m2['delta_start']:+.1f} s, "
            f"Δspan {m2['delta_span']:.3f} s)")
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
