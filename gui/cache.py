# -*- coding: utf-8 -*-
"""1 kHz cache and EDF helpers for the quick-check GUI.

The GUI must show every ``amp-A-00X.dat`` channel *before* staging, so it
decimates each channel to 1 kHz and reuses the pipeline's own cache when one
exists (``edf/cache/{REC_NAME}_{stem}_1000.npy`` keyed by the ``src``+``size``
JSON that the notebook writes). Nothing here writes into ``edf/rest/`` — the
notebook owns that namespace; a GUI analysis builds its EDF inside the run
folder.
"""
import importlib.util
import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
FS_IN, FS_OUT, UV_PER_BIT = 30000, 1000, 0.195
CACHE_DIR = ROOT / "edf" / "cache"
GUI_WORK = ROOT / "gui_work"
RESULTS = ROOT / "results"

ROLES = {
    "amp-A-001.dat": ("EMG1", "emg"),
    "amp-A-002.dat": ("EMG2", "emg"),
    "amp-A-003.dat": ("EEG1", "eeg"),
    "amp-A-004.dat": ("EEG2", "eeg"),
}
ROLE_ORDER = ["EMG1", "EMG2", "EEG1", "EEG2"]
KIND_COLORS = {"eeg": "#4C72B0", "emg": "#DD8452"}

_CONVERTER = None


def _converter():
    """Import ``eeg-emg/convert_intan_to_edf.py`` by path (same pattern as
    ``rest_ft/src/build_edf.py``) so we borrow the exact resampler without
    putting the repo on ``sys.path``."""
    global _CONVERTER
    if _CONVERTER is None:
        spec = importlib.util.spec_from_file_location(
            "_pipeline_convert", ROOT / "convert_intan_to_edf.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _CONVERTER = mod
    return _CONVERTER


@dataclass
class Channel:
    fname: str
    label: str
    kind: str
    path: Path
    size: int

    @property
    def stem(self) -> str:
        return Path(self.fname).stem

    @property
    def short(self) -> str:
        return f"{self.label} ({self.stem})"


def detect_channels(rec_dir) -> list[Channel]:
    """Channels present in an Intan one-file-per-channel folder, in role order."""
    rec_dir = Path(rec_dir)
    found = []
    for fname, (label, kind) in ROLES.items():
        p = rec_dir / fname
        if p.exists():
            found.append(Channel(fname, label, kind, p, p.stat().st_size))
    return sorted(found, key=lambda c: ROLE_ORDER.index(c.label))


def missing_roles(channels) -> list[str]:
    have = {c.label for c in channels}
    return [r for r in ROLE_ORDER if r not in have]


def is_intan_dir(rec_dir) -> bool:
    return (Path(rec_dir) / "time.dat").exists()


def guess_start(rec_dir):
    """Wall-clock start from the folder name ``<name>_YYYYMMDD_HHMMSS``.

    The folder-name timestamp can be the RHX GUI-session start rather than the
    save start, so the GUI shows this next to an mtime-derived estimate.
    """
    m = re.search(r"_(\d{6,8})_(\d{6})$", Path(rec_dir).name)
    if not m:
        return None
    date_s, time_s = m.group(1), m.group(2)
    # Parse by digit count: strptime's %Y is greedy and would mis-read the
    # 12-character <YYMMDD><HHMMSS> form as a 4-digit year.
    if len(date_s) == 8:
        y, mo, d = int(date_s[:4]), int(date_s[4:6]), int(date_s[6:8])
    elif len(date_s) == 6:
        y, mo, d = 2000 + int(date_s[:2]), int(date_s[2:4]), int(date_s[4:6])
    else:
        return None
    try:
        return datetime(y, mo, d, int(time_s[:2]), int(time_s[2:4]), int(time_s[4:6]))
    except ValueError:
        return None


def duration_from_channels(channels) -> float:
    return min(c.size // 2 for c in channels) / FS_IN


def start_from_mtime(rec_dir, channels=None):
    """Estimate the save start: newest amp-file mtime minus the sample span.

    Triggered saves can begin at a negative ``time.dat`` tick, so this is an
    estimate for cross-checking the folder name only (callers should show it,
    not silently trust it).
    """
    rec_dir = Path(rec_dir)
    channels = channels or detect_channels(rec_dir)
    if not channels:
        return None
    newest = max(c.path.stat().st_mtime for c in channels)
    return datetime.fromtimestamp(newest - duration_from_channels(channels))


def find_cache(src, size, cache_dir=CACHE_DIR) -> Path | None:
    """Existing 1 kHz cache whose JSON key (``src``+``size``) matches."""
    src = str(Path(src))
    for meta_f in Path(cache_dir).glob("*_1000.json"):
        try:
            meta = json.loads(meta_f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if meta.get("src") == src and int(meta.get("size", -1)) == int(size):
            npy = meta_f.with_suffix(".npy")
            if npy.exists():
                return npy
    return None


def ensure_cache(channels, work_dir, log=print, progress=None, cancel=None):
    """Return ``{label: npy_path}`` for all channels, reusing existing caches.

    New caches land in ``<work_dir>/cache/`` with the same JSON key the
    notebook uses, so a later notebook run can reuse them too.
    """
    work_dir = Path(work_dir)
    cache_dir = work_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    total = len(channels)
    for i, ch in enumerate(channels):
        if cancel is not None and cancel.is_set():
            raise RuntimeError("cancelled")
        if progress is not None:
            progress(i, total, ch)
        hit = find_cache(ch.path, ch.size)
        if hit is not None:
            out[ch.label] = hit
            log(f"[reuse] {ch.label}: {hit}")
            continue
        npy = cache_dir / f"gui_{ch.stem}_{FS_OUT}.npy"
        meta_f = npy.with_suffix(".json")
        meta = {"src": str(ch.path), "size": ch.size}
        if npy.exists() and meta_f.exists():
            try:
                if json.loads(meta_f.read_text(encoding="utf-8")) == meta:
                    out[ch.label] = npy
                    log(f"[reuse] {ch.label}: {npy}")
                    continue
            except ValueError:
                pass
        log(f"[decimate] {ch.fname} -> {ch.label} ...")
        y = _converter().resample_stream(str(ch.path), FS_IN, FS_OUT, 1, 30)
        np.save(npy, y)
        meta_f.write_text(json.dumps(meta), encoding="utf-8")
        out[ch.label] = npy
        log(f"  {len(y):,} samples ({len(y) / FS_OUT:.1f} s), std={y.std():.1f} µV")
    if progress is not None:
        progress(total, total, None)
    return out


def envelope(npy_path, fs=FS_OUT):
    """1 Hz min/max envelope for the overview plot (returns lo, hi)."""
    x = np.load(npy_path)
    n = len(x) // fs
    if n == 0:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    blocks = np.asarray(x[: n * fs], dtype=np.float32).reshape(n, fs)
    return blocks.min(1), blocks.max(1)


def read_slice(npy_path, t0, t1, fs=FS_OUT):
    """Raw 1 kHz samples in ``[t0, t1)`` seconds via memmap (no full load)."""
    x = np.load(npy_path, mmap_mode="r")
    a = max(0, int(t0 * fs))
    b = min(len(x), int(t1 * fs))
    return np.asarray(x[a:b], dtype=np.float32)


def notch50(x, fs=FS_OUT):
    """Same zero-phase notch as the notebook's ``notch50``."""
    x = np.asarray(x, dtype=np.float64)
    for f0 in (50.0, 100.0):
        b, a = signal.iirnotch(f0, Q=30, fs=fs)
        x = signal.filtfilt(b, a, x)
    return x.astype(np.float32)


def write_edf(path, sig_list, fs, start, ch_names):
    """EDF+ writer copied from notebook section 2 (header text included)."""
    import pyedflib

    f = pyedflib.EdfWriter(str(path), len(sig_list), file_type=pyedflib.FILETYPE_EDFPLUS)
    headers = [dict(label=nm, dimension="mV", sample_frequency=fs,
                    physical_min=-6.388, physical_max=6.388,
                    digital_min=-32768, digital_max=32767,
                    transducer="Intan RHS", prefilter="DSP 1Hz HP + notch 50/100 Hz")
               for nm in ch_names]
    f.setStartdatetime(start if start is not None else datetime(1970, 1, 1))
    f.setSignalHeaders(headers)
    f.writeSamples(np.vstack(sig_list) / 1000.0)      # µV -> mV
    f.close()


def edf_channel_names(eeg_label, emg_label, channels):
    """EDF naming contract shared with notebook section 2.

    Primary EEG -> ``RF_EEG``, other EEG -> ``EEG2``; primary EMG -> ``EMG``,
    other EMG -> ``EMG2``. REST reads the first ``RF``/``EMG`` channel, and
    rest_ft's ``build_data`` reads the first RF-ish/first EMG channel, so the
    user's choice is carried entirely by these names.
    """
    eegs = [c.label for c in channels if c.kind == "eeg"]
    emgs = [c.label for c in channels if c.kind == "emg"]
    primary_eeg = eeg_label if eeg_label in eegs else (eegs[0] if eegs else None)
    primary_emg = emg_label if emg_label in emgs else (emgs[0] if emgs else None)
    name_of = {}
    if primary_eeg:
        name_of[primary_eeg] = "RF_EEG"
    if primary_emg:
        name_of[primary_emg] = "EMG"
    for lab in eegs:
        if lab != primary_eeg:
            name_of[lab] = "EEG2"
    for lab in emgs:
        if lab != primary_emg:
            name_of[lab] = "EMG2"
    ordered = ([primary_eeg] + [l for l in eegs if l != primary_eeg]
               + [primary_emg] + [l for l in emgs if l != primary_emg])
    return [l for l in ordered if l is not None]


def build_edf(caches, channels, out_edf, start, eeg_label, emg_label,
              time_clip=None, log=print, progress=None, return_signals=False):
    """Write the 4-channel 1 kHz EDF used by REST, exactly like notebook §2.

    Returns ``(duration_s, start_dt)`` and, with ``return_signals=True``, also
    the notched/clipped ``{channel_label: µV array}`` used for the figure
    (plotted from these arrays, not from the EDF: the EDF's ±6.388 mV
    physical range clips the largest EMG peaks).
    """
    from datetime import timedelta

    labels = edf_channel_names(eeg_label, emg_label, channels)
    sigs = {}
    for i, lab in enumerate(labels):
        if progress is not None:
            progress(i, len(labels), lab)
        log(f"[edf] notch {lab} ...")
        sigs[lab] = notch50(np.load(caches[lab], mmap_mode="r"))
    n = min(len(v) for v in sigs.values())
    sigs = {k: v[:n] for k, v in sigs.items()}

    start_dt = start
    if time_clip is not None:
        tc0, tc1 = time_clip
        a = int((tc0 or 0) * FS_OUT)
        b = n if tc1 is None else min(int(tc1 * FS_OUT), n)
        sigs = {k: v[a:b] for k, v in sigs.items()}
        if start is not None:
            start_dt = start + timedelta(seconds=a / FS_OUT)
    n = len(next(iter(sigs.values())))

    name_of = {}
    eegs = [c.label for c in channels if c.kind == "eeg"]
    emgs = [c.label for c in channels if c.kind == "emg"]
    primary_eeg = eeg_label if eeg_label in eegs else (eegs[0] if eegs else None)
    primary_emg = emg_label if emg_label in emgs else (emgs[0] if emgs else None)
    for lab in eegs:
        name_of[lab] = "RF_EEG" if lab == primary_eeg else "EEG2"
    for lab in emgs:
        name_of[lab] = "EMG" if lab == primary_emg else "EMG2"

    names = [name_of[l] for l in labels]
    ordered = [l for l in labels if l in sigs]
    Path(out_edf).parent.mkdir(parents=True, exist_ok=True)
    log(f"[edf] writing {out_edf} ({n / FS_OUT:.1f} s, channels {names})")
    write_edf(out_edf, [sigs[l] for l in ordered], FS_OUT, start_dt, names)
    if progress is not None:
        progress(len(ordered), len(ordered), None)
    if return_signals:
        return n / FS_OUT, start_dt, {l: sigs[l] for l in ordered}
    return n / FS_OUT, start_dt


def work_dir_for(rec_dir) -> Path:
    return GUI_WORK / Path(rec_dir).name


def run_dir_for(rec_name, tag="") -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return RESULTS / f"{rec_name}{tag}_{ts}"


def tag_for(time_clip):
    return "" if time_clip is None else f"_clip{time_clip[0]}-{time_clip[1]}"
