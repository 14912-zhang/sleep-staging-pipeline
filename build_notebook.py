# -*- coding: utf-8 -*-
"""Generate sleep_staging_pipeline.ipynb (and a _validate copy with all
stages forced for a full end-to-end run). All notebook text is in English."""
import nbformat
from nbformat.v4 import new_notebook, new_code_cell, new_markdown_cell

KERNELSPEC = {"name": "eegemg", "display_name": "Python (eegemg)", "language": "python"}

cells = []

# ============================================================ md: title
cells.append(new_markdown_cell(r'''# Mouse EEG-EMG Sleep Staging Pipeline

Runs three open-source sleep-staging methods end-to-end, starting from the raw
Intan DAT files, then aggregates statistics and figures:

| # | Method | Principle | Input | Output |
|---|--------|-----------|-------|--------|
| 1 | **REST** | Pre-trained Transformer (no training needed) | EDF (EEG channel name contains `RF` + EMG) | `.mat`, one score per 4 s epoch |
| 2 | **somnotate** | LDA + HMM (trained on 12 h manually annotated pilot data) | EDF (2×EEG + EMG) | `.hyp` state intervals |
| 3 | **sDREAMER** | Pre-trained Mixture-of-Modality-Experts Transformer (no training needed) | EDF (RF_EEG + EMG, bandwidth-restricted) | `.npy`, one score per 1 s |

**Data flow:** DAT (int16 @30 kHz) → 0.195 µV/bit conversion → chunked
anti-aliasing decimation to 1 kHz → 50/100 Hz notch → EDF → three
stagings → alignment (Wake/NREM/REM) → statistics and figures.

**Environment notes**
- This notebook runs in the `eegemg` environment (Python 3.11). somnotate
  depends on `pomegranate<1.0` (Python ≤ 3.9), so it runs as a subprocess in
  the separate `somnotate39` environment (path configured below).
- sDREAMER's weights ship with the yzhaoinuw/sleep_scoring app code and run
  on CPU torch; it likewise runs as a subprocess in the separate `sdreamer`
  environment (CPU torch + timm + einops + mne, via the repo-root adapter
  `sdreamer_infer.py`). Its input must be band-limited to the acquisition
  bandwidth of its training data (EEG 1–80 Hz, EMG 20–200 Hz) — broadband
  input collapses the pretrained model.
- The `eegemg` environment now ships CUDA torch (`2.14.0+cu130`), so REST
  runs on the GPU automatically (the REST cell prints which device it uses).
  To reinstall: `pip install torch==2.14.0+cu130 torchvision==0.29.0+cu130
  --index-url https://download.pytorch.org/whl/cu130`.

**How to use**
- **Every run = one new folder.** Each full execution of the notebook creates
  `results/<recording><TAG>_<timestamp>/` holding that run's three staging
  results, the statistics table and all figures. Historical runs are never
  overwritten.
- **New recording:** edit only the *Recording info* block below (data folder,
  name, start time), then run all cells top to bottom. Channel files
  (`amp-A-00X.dat`) are auto-detected — the notebook runs with any 2-4 channel
  subset (staging needs >=1 EEG + >=1 EMG; somnotate additionally needs EEG2
  and is skipped otherwise). Expensive intermediates (1 kHz decimation cache,
  somnotate preprocessing and trained model) are reused automatically.
- **Force re-decimation from DAT:** set `RERUN = ["dat"]`. The cache is keyed
  on source file + size, so new data is detected automatically; this flag is
  only for special cases.
- **Analyze a sub-interval:** set `TIME_CLIP = (start_sec, end_sec)` (relative
  to recording start; `None` end = until the end), e.g. first 30 min
  `(0, 1800)`. All staging, statistics and figures then cover only that span.
- **Re-plot a window after a run:** set `FIG_CLIPS` in section 8 and run it —
  section-7 style figures for any time interval, without re-running staging
  (works after restarting the kernel too).
- **Channel map verified:** A-001/002 = EMG, A-003/004 = EEG (based on
  same-channel delta–HF correlation and the NREM/Wake delta power ratio).'''))

# ============================================================ code: config
cells.append(new_code_cell(r'''from datetime import datetime
from pathlib import Path

# ===== Recording info (edit this block for a new recording) =============
REC_DIR  = r"E:\睡眠课题\睡眠结构\7034_261111_095934"  # Intan one-file-per-channel folder
REC_NAME = "7034emg2"                            # recording label (output prefix) — EMG2 variant: A-002 RMS W/N 2.55x vs A-001 1.19x (metrics 2026-11-16, runbook §2.1)
START    = datetime(2026, 11, 11, 9, 59, 34)     # save start (wall clock). NOTE: the
                                                 # folder-name timestamp can be the RHX
                                                 # GUI-session start, not the save start —
                                                 # here it IS the save start: amp-file mtime
                                                 # 19:10:49 minus 33075.5 s = 09:59:33.9
                                                 # (folder name 095934, within 1 s).

# Channel map: Intan file -> (channel label, kind). Channels are auto-detected
# from the files present in REC_DIR, so the notebook runs with any 2-4 channel
# subset: staging needs >=1 EEG (A-003/A-004) + >=1 EMG (A-001/A-002); somnotate
# additionally needs EEG2 (it always reads RF_EEG + EEG2 + EMG) and is skipped
# otherwise.
_CHANNEL_ROLES = {
    "amp-A-001.dat": ("EMG1", "emg"),
    "amp-A-002.dat": ("EMG2", "emg"),
    "amp-A-003.dat": ("EEG1", "eeg"),
    "amp-A-004.dat": ("EEG2", "eeg"),
}
if not (Path(REC_DIR) / "time.dat").exists():
    raise FileNotFoundError(f"REC_DIR is not an Intan one-file-per-channel folder "
                            f"(no time.dat found there): {REC_DIR}")
CHANNELS = {f: r for f, r in _CHANNEL_ROLES.items() if (Path(REC_DIR) / f).exists()}
_missing = [f for f in _CHANNEL_ROLES if f not in CHANNELS]
if _missing:
    print(f"Channel files not found (skipped): {', '.join(_missing)}")
_kinds = {k for _f, (_l, k) in CHANNELS.items()}
if "eeg" not in _kinds or "emg" not in _kinds:
    raise RuntimeError("Staging needs at least one EEG (amp-A-003/004) and one EMG (amp-A-001/002) file.")
EEG_CH, EMG_CH = "EEG1", "EMG2"        # staging pair — any 1 EEG + 1 EMG; EEG_CH becomes REST's RF_EEG input
                                       # 7034 channel check (2026-11-16): EEG1 dN/dW 2.45x / HF 0.34% vs EEG2 2.29x / 0.46% -> EEG1;
                                       # EMG2 (A-002) RMS W/N 2.55x vs EMG1 (A-001) 1.19x, HF 2.84% vs 1.93%, 50Hz ~11% both,
                                       # cross-corr r=+0.11 -> stage with EMG2 (same criterion that picked EMG1 on 7004)
                                       # 7004b channel check (2026-10-31): EEG1 dN/dW 3.23x, HF 0.39%
                                       # vs EEG2 3.03x / 0.66%; EMG1 RMS W/N 1.23x vs EMG2 1.06x
                                       # (7019b, 2026-10-30: EEG1 1.87x/0.47% vs EEG2 1.31x/0.85%;
                                       #  EMG1 2.06x vs EMG2 1.40x)
_eegs = [l for l, k in CHANNELS.values() if k == "eeg"]
_emgs = [l for l, k in CHANNELS.values() if k == "emg"]
if EEG_CH not in _eegs:
    print(f"[warn] EEG_CH = '{EEG_CH}' is not one of the detected EEG channels {_eegs} — using {_eegs[0]} instead")
    EEG_CH = _eegs[0]
if EMG_CH not in _emgs:
    print(f"[warn] EMG_CH = '{EMG_CH}' is not one of the detected EMG channels {_emgs} — using {_emgs[0]} instead")
    EMG_CH = _emgs[0]

# ===== Sampling and parameters ==========================================
FS_RAW, FS = 30000, 1000               # raw / working sampling rate (Hz)
UV_PER_BIT = 0.195                     # Intan int16 -> µV
EPOCH = 4.0                            # staging epoch length (s)

# ===== Optional: analyze only a time span (s, from recording start) =====
TIME_CLIP = None                       # e.g. first 30 min -> (0, 1800)

# ===== Force re-decimation from DAT (normally keep empty) ===============
RERUN = []   # optional "dat": drop cache and re-decimate from DAT

# ===== Paths ============================================================
from pathlib import Path
ROOT      = Path(r"D:\脑电分析\eeg-emg")
EDF_DIR   = ROOT / "edf"
CACHE_DIR = EDF_DIR / "cache"
REST_DIR  = EDF_DIR / "rest"           # REST EDF input (intermediate)
SOM_DIR   = ROOT / "somnotate_run"     # somnotate working dir (scripts & intermediates)
RESULTS   = ROOT / "results"           # one new sub-folder is created here per run

# somnotate runtime environment (Python 3.9 + pomegranate<1.0)
SOMNOTATE_PY = Path(r"D:\anaconda\envs\somnotate39\python.exe")
SDREAMER_PY  = Path(r"D:\anaconda\envs\sdreamer\python.exe")   # CPU torch + timm + einops + mne
SDREAMER_DIR = ROOT / "tools" / "sleep_scoring"                # app code; weights from release v0.17.1
                                                              # (models/sdreamer/checkpoints/*augment_10.pt)

TAG    = "" if TIME_CLIP is None else f"_clip{TIME_CLIP[0]}-{TIME_CLIP[1]}"
RUN_TS = datetime.now().strftime("%Y%m%d_%H%M%S")
RUN_DIR = RESULTS / f"{REC_NAME}{TAG}_{RUN_TS}"   # output folder of this run
for d in (CACHE_DIR, REST_DIR, SOM_DIR / "data" / "raw", SOM_DIR / "data" / "processed",
          RUN_DIR):
    d.mkdir(parents=True, exist_ok=True)

print(f"Recording: {REC_NAME}  folder: {REC_DIR}")
print(f"Output folder of this run: {RUN_DIR}")
print(f"TIME_CLIP = {TIME_CLIP}  RERUN = {RERUN}")'''))

# ============================================================ code: utils
cells.append(new_code_cell(r'''import os, sys, json, time, shutil, subprocess
from datetime import timedelta
import numpy as np
import pandas as pd
from scipy import signal
from scipy.io import loadmat, savemat
import matplotlib.pyplot as plt

# State names/colours are shared with staging_plot.py so the notebook and the
# GUI cannot drift apart.
from staging_plot import STATE_NAMES, STATE_COLORS


def notch50(x, fs=FS):
    """Zero-phase notch at 50/100 Hz (line noise and its harmonic)."""
    x = np.asarray(x, dtype=np.float64)
    for f0 in (50.0, 100.0):
        b, a = signal.iirnotch(f0, Q=30, fs=fs)
        x = signal.filtfilt(b, a, x)
    return x.astype(np.float32)


# ---- Readers for the staging outputs (unified coding 0=Unknown,
#      1=Wake, 2=NREM, 3=REM) ----
def load_rest_scores(path):
    """REST .mat score: 1=Wake 2=NREM 3=REM 4=artifact."""
    s = loadmat(path)["score"].flatten().astype(int)
    return np.array([{1: 1, 2: 2, 3: 3}.get(x, 0) for x in s], dtype=int)


def load_somnotate_vec(path):
    """somnotate .hyp (state name + cumulative end time) -> one code per 4 s."""
    ends, labels = [], []
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("*"):
            continue
        parts = line.split()
        try:
            ends.append(float(parts[-1]))
        except ValueError:
            continue
        labels.append(parts[0])
    n = int(ends[-1] / EPOCH)
    out = np.zeros(n, dtype=int)
    m = {"awake": 1, "non-REM": 2, "REM": 3}
    prev = 0.0
    for lab, end in zip(labels, ends):
        out[int(prev / EPOCH):min(int(end / EPOCH), n)] = m.get(lab, 0)
        prev = end
    return out


def load_sdreamer_scores(path):
    """sDREAMER raw scores: one int8 code per 1 s (0=Wake 1=NREM 2=REM)."""
    return np.load(path).astype(int)


def sdreamer_to_epochs(scores_1s, n_epochs):
    """Majority-vote the 1-s sDREAMER scores onto the 4-s epoch grid (1/2/3)."""
    ep_s = int(EPOCH)
    n_sec = min(len(scores_1s), n_epochs * ep_s)
    out = np.zeros(n_epochs, dtype=int)
    for i in range(n_sec // ep_s):
        blk = scores_1s[i * ep_s:(i + 1) * ep_s] + 1          # -> 1/2/3
        out[i] = np.bincount(blk, minlength=4).argmax()
    return out


print("Utility functions ready")'''))

# ============================================================ md: section 1
cells.append(new_markdown_cell(r'''## 1. Read raw DAT data

Intan RHX "One File Per Channel" format: `amp-A-00X.dat` holds int16 samples
(0.195 µV/bit) and `time.dat` holds int32 sample indices. This section first
verifies timeline continuity and the recording duration, then decimates each
channel to 1 kHz (chunked anti-aliasing with `resample_poly`). Results are
cached as `.npy`; repeated runs load the cache directly.'''))

cells.append(new_code_cell(r'''from datetime import timedelta

# ---- Timeline check --------------------------------------------------------
t = np.fromfile(os.path.join(REC_DIR, "time.dat"), dtype=np.int32)
n_raw = len(t)
step = max(1, n_raw // 1000)
t0_tick = int(t[0])    # triggered saves start a pre-trigger buffer before tick 0
contig = (np.array_equal(t[:1000], t0_tick + np.arange(min(1000, n_raw)))
          and np.array_equal(t[::step], t0_tick + np.arange(0, n_raw, step)))
dur_raw = n_raw / FS_RAW
print(f"Raw samples {n_raw:,} @ {FS_RAW} Hz -> duration {dur_raw:.0f} s = {dur_raw / 3600:.2f} h")
print(f"Timeline contiguous: {'yes' if contig else 'NO (gaps found!)'}")
if START is not None:
    print(f"Recording span: {START:%Y-%m-%d %H:%M:%S} -> {START + timedelta(seconds=dur_raw):%H:%M:%S}")
if not contig and TIME_CLIP is None:
    print("!! Timeline is not contiguous; consider TIME_CLIP to keep valid data only")


def resample_stream(path, fs_in=FS_RAW, fs_out=FS, down=30, block_sec=10.0, ov_sec=1.0):
    """int16 dat -> float32 µV, chunked (10 s block + 1 s overlap) anti-aliasing decimation."""
    n_samples = os.path.getsize(path) // 2
    block, ov = int(block_sec * fs_in), int(ov_sec * fs_in)
    n_out = int(np.ceil(n_samples * fs_out / fs_in))
    out = np.empty(n_out, dtype=np.float32)
    pos_in, first, i1 = 0, True, 0
    while pos_in < n_samples:
        start, end = max(0, pos_in - ov), min(n_samples, pos_in + block)
        x = np.fromfile(path, dtype=np.int16, count=end - start, offset=start * 2).astype(np.float64) * UV_PER_BIT
        y = signal.resample_poly(x, 1, down)
        head = 0 if first else int(ov * fs_out / fs_in)
        i0 = int(np.floor(start * fs_out / fs_in)) + head
        y_new = y[head:]
        i1 = min(n_out, i0 + len(y_new))
        out[i0:i1] = y_new[:i1 - i0]
        pos_in, first = end, False
    return out[:i1]


sigs_uv = {}
for fname, (label, kind) in CHANNELS.items():
    stem = Path(fname).stem
    cache = CACHE_DIR / f"{REC_NAME}_{stem}_{FS}.npy"
    meta_f = CACHE_DIR / f"{REC_NAME}_{stem}_{FS}.json"
    meta = {"src": str(Path(REC_DIR) / fname), "size": os.path.getsize(os.path.join(REC_DIR, fname))}
    if (cache.exists() and meta_f.exists() and json.loads(meta_f.read_text()) == meta
            and "dat" not in RERUN):
        sigs_uv[label] = np.load(cache)
        print(f"[skip] {label}: cache hit ({len(sigs_uv[label]):,} samples)")
        continue
    print(f"Decimating {fname} -> {label} ...", flush=True)
    y = resample_stream(os.path.join(REC_DIR, fname))
    np.save(cache, y)
    meta_f.write_text(json.dumps(meta))
    sigs_uv[label] = y
    print(f"  {len(y):,} samples ({len(y) / FS:.1f} s), std = {y.std():.1f} µV")

n = min(map(len, sigs_uv.values()))
sigs_uv = {k: v[:n] for k, v in sigs_uv.items()}
print(f"All channels aligned to {n:,} samples = {n / FS:.1f} s")'''))

cells.append(new_code_cell(r'''# ---- 50/100 Hz notch + optional time clip ----------------------------------
sigs = {k: notch50(v) for k, v in sigs_uv.items()}
start_dt = START                    # wall-clock start of the analyzed span (None = unknown)
if TIME_CLIP is not None:
    tc0, tc1 = TIME_CLIP
    a = int((tc0 or 0) * FS)
    b = n if tc1 is None else min(int(tc1 * FS), n)
    sigs = {k: v[a:b] for k, v in sigs.items()}
    if START is not None:
        start_dt = START + timedelta(seconds=a / FS)
n = len(next(iter(sigs.values())))
dur_s = n / FS
t0_txt = f", starting at {start_dt:%H:%M:%S}" if start_dt is not None else ""
print(f"Signals used for analysis: {dur_s:.1f} s = {dur_s / 3600:.2f} h{t0_txt}")

# ---- QA: 10 s raw traces taken at the 10 min mark --------------------------
i0 = int(min(600, max(0, dur_s - 10)) * FS)
seg = np.arange(10 * FS) / FS
fig, axes = plt.subplots(2, 1, figsize=(8, 3.2), sharex=True)
axes[0].plot(seg, sigs[EEG_CH][i0:i0 + 10 * FS], lw=0.4, color="#696969")
axes[0].set_ylabel(f"EEG (µV)\n{EEG_CH}", fontsize=8)
axes[1].plot(seg, sigs[EMG_CH][i0:i0 + 10 * FS], lw=0.4, color="#8C8C8C")
axes[1].set_ylabel(f"EMG (µV)\n{EMG_CH}", fontsize=8)
axes[1].set_xlabel("Time (s)")
fig.tight_layout()
plt.show()'''))

# ============================================================ md: section 2
cells.append(new_markdown_cell(r'''## 2. Export EDF (input for REST, somnotate and sDREAMER)

Writes a 1 kHz EDF. The primary EEG (`EEG_CH`) is named `RF_EEG` (REST reads
the channel whose name contains `RF`), the other EEG gets `EEG2`; the primary
EMG (`EMG_CH`) is named `EMG`, the other `EMG2` — and only channels present in
`CHANNELS` are written. somnotate reads `RF_EEG` + `EEG2` + `EMG`, i.e. both
EEGs with `EEG_CH` in the frontal role.
and copies it into the somnotate data folder. Also generates the somnotate
train/apply spreadsheets (train.csv uses the 12 h manually annotated Zenodo
pilot; the model is trained only once).'''))

cells.append(new_code_cell(r'''import pyedflib
from datetime import datetime

edf_rest = REST_DIR / f"{REC_NAME}{TAG}.edf"
som_edf  = SOM_DIR / "data" / "raw" / f"{REC_NAME}{TAG}.edf"


def write_edf(path, sig_list, fs, start, ch_names):
    f = pyedflib.EdfWriter(str(path), len(sig_list), file_type=pyedflib.FILETYPE_EDFPLUS)
    headers = [dict(label=nm, dimension="mV", sample_frequency=fs,
                    physical_min=-6.388, physical_max=6.388,      # ±32768 × 0.195 µV
                    digital_min=-32768, digital_max=32767,
                    transducer="Intan RHS", prefilter="DSP 1Hz HP + notch 50/100 Hz")
               for nm in ch_names]
    f.setStartdatetime(start if start is not None else datetime(1970, 1, 1))  # placeholder date
    f.setSignalHeaders(headers)
    f.writeSamples(np.vstack(sig_list) / 1000.0)   # µV -> mV
    f.close()


# Channel -> EDF name: the primary EEG (EEG_CH) becomes RF_EEG (REST reads the
# 'RF' channel) and the primary EMG (EMG_CH) becomes EMG; the second EEG/EMG of
# each kind gets the secondary name. With the default EEG1/EMG1 selection this
# reproduces the classic RF_EEG / EEG2 / EMG / EMG2 layout.
eegs = [l for l, k in CHANNELS.values() if k == "eeg"]
emgs = [l for l, k in CHANNELS.values() if k == "emg"]
primary_eeg = EEG_CH if EEG_CH in eegs else (eegs[0] if eegs else None)
primary_emg = EMG_CH if EMG_CH in emgs else (emgs[0] if emgs else None)
name_of = {}
if primary_eeg:
    name_of[primary_eeg] = "RF_EEG"
if primary_emg:
    name_of[primary_emg] = "EMG"
for l in eegs:
    if l != primary_eeg:
        name_of[l] = "EEG2"
for l in emgs:
    if l != primary_emg:
        name_of[l] = "EMG2"
ordered = ([primary_eeg] + [l for l in eegs if l != primary_eeg]
           + [primary_emg] + [l for l in emgs if l != primary_emg])
order = [l for l in ordered if l in sigs]             # skip channels absent from this recording
names = [name_of[l] for l in order]
write_edf(edf_rest, [sigs[k] for k in order], FS, start_dt, names)
shutil.copy2(edf_rest, som_edf)
print(f"Written {edf_rest}")
print(f"Copied  {som_edf}")'''))

# ============================================================ md: section 3
cells.append(new_markdown_cell(r'''## 3. Method 1: REST (pre-trained Transformer)

Direct inference with the pre-trained model from SukiyakiP/REST
(`Deeper_and_wider/best_acc.pth`): signals are resampled to 512 Hz, split into
4 s epochs and scored as 1=Wake 2=NREM 3=REM 4=artifact, followed by
Viterbi/HMM smoothing, short-bout merging and rule-based artifact filtering.
The checkpoint already lives in `tools/REST/checkpoints/`.'''))

cells.append(new_code_cell(r'''rest_mat = RUN_DIR / f"{REC_NAME}{TAG}_REST_V2.0.mat"

# The scoring implementation lives in rest_infer.py (repo root) so this
# notebook and the quick-check GUI (gui/pipeline_gui.py) run identical code.
from rest_infer import run_rest

run_rest(edf_rest, rest_mat, log=print)
rest_vec = load_rest_scores(rest_mat)
print(f"REST: {len(rest_vec)} epochs;",
      ", ".join(f"{STATE_NAMES[s]} {(rest_vec == s).sum()} ({100 * (rest_vec == s).sum() / len(rest_vec):.1f}%)"
                for s in (1, 2, 3)))'''))

# ============================================================ md: section 4
cells.append(new_markdown_cell(r'''## 4. Method 2: somnotate (LDA + HMM)

Trains an LDA+HMM model on the pilot 12 h manually annotated dataset (Zenodo
doi:10.5281/zenodo.10200482) once, then applies it to this recording. Because
it needs `pomegranate<1.0` (Python ≤ 3.9), this step runs as a **subprocess in
the somnotate39 environment**, calling:

1. `01_preprocess_signals.py` — 1–90 Hz spectrum + log + robust standardization
2. `03_train_state_annotation.py` — training (skipped if the model exists)
3. `04_run_state_annotation.py` — prediction, writes `.hyp` (state + cumulative end time)

somnotate always reads the three channels `RF_EEG`, `EEG2` and `EMG` from the
EDF; when `EEG2` (amp-A-004) is absent from this recording the step is skipped
automatically and the pipeline continues without it.'''))

cells.append(new_code_cell(r'''som_hyp = RUN_DIR / f"{REC_NAME}{TAG}_automated.hyp"
SOM_MODEL = SOM_DIR / "data" / "processed" / "trained_model.pickle"


def _write_som_csv():
    """Write the somnotate train/apply spreadsheets (relative paths based on SOM_DIR)."""
    train = {"file_path_raw_signals": "./data/raw/pilot.edf",
             "frontal_eeg_signal_label": "Signal 0", "occipital_eeg_signal_label": "Signal 1",
             "emg_signal_label": "Signal 3", "sampling_frequency_in_hz": 256,
             "file_path_preprocessed_signals": "./data/processed/pilot.npy",
             "file_path_manual_state_annotation": "./data/raw/pilot_consensus.hyp",
             "file_path_automated_state_annotation": "./data/processed/pilot_automated.hyp",
             "file_path_refined_state_annotation": "./data/processed/pilot_refined.hyp",
             "file_path_review_intervals": "./data/processed/pilot_review.csv",
             "file_path_state_probabilities": "./data/processed/pilot_probs.npz"}
    stem = f"{REC_NAME}{TAG}"
    apply_ = {"file_path_raw_signals": f"./data/raw/{stem}.edf",
              "frontal_eeg_signal_label": "RF_EEG", "occipital_eeg_signal_label": "EEG2",
              "emg_signal_label": "EMG", "sampling_frequency_in_hz": FS,
              "file_path_preprocessed_signals": f"./data/processed/{stem}.npy",
              "file_path_manual_state_annotation": f"./data/processed/{stem}_refined.hyp",
              "file_path_automated_state_annotation": str(RUN_DIR / f"{stem}_automated.hyp"),
              "file_path_refined_state_annotation": f"./data/processed/{stem}_refined.hyp",
              "file_path_review_intervals": f"./data/processed/{stem}_review.csv",
              "file_path_state_probabilities": f"./data/processed/{stem}_probs.npz"}
    pd.DataFrame([train]).to_csv(SOM_DIR / "train.csv", index=False)
    pd.DataFrame([apply_]).to_csv(SOM_DIR / "apply.csv", index=False)


def _sh(*args):
    print("$", *args, flush=True)
    env = {**os.environ, "MPLBACKEND": "Agg"}     # do not inherit the notebook inline backend
    for attempt in range(3):                      # retry around transient file locks (AV scans)
        r = subprocess.run([str(SOMNOTATE_PY), *args], cwd=str(SOM_DIR), env=env,
                           capture_output=True, text=True, errors="replace")
        if r.returncode == 0:
            print((r.stdout or "")[-1500:])
            return
        print(f"  attempt {attempt + 1} failed (rc={r.returncode}), retrying in 8 s...")
        print((r.stdout or "")[-800:]); print((r.stderr or "")[-800:])
        time.sleep(8)
    raise RuntimeError(f"somnotate step failed: {' '.join(args)}\n"
                       f"stderr tail: {(r.stderr or '')[-1000:]}")


def _run_somnotate():
    _write_som_csv()
    if not (SOM_DIR / "data" / "processed" / "pilot.npy").exists():
        _sh("01_preprocess_signals.py", "train.csv")     # pilot preprocessing (first run only)
    _sh("01_preprocess_signals.py", "apply.csv")         # this recording
    if not SOM_MODEL.exists():
        _sh("03_train_state_annotation.py", "train.csv",
            "./data/processed/trained_model.pickle")     # training (first run only)
    _sh("04_run_state_annotation.py", "apply.csv",
        "./data/processed/trained_model.pickle")         # prediction


SOM_READY = all(k in sigs for k in ("EEG1", "EEG2", "EMG1"))   # somnotate's fixed 3-channel input
if not SOM_READY:
    som_hyp = None    # downstream cells treat this as "somnotate did not run"
    _missing_som = [k for k in ("EEG1", "EEG2", "EMG1") if k not in sigs]
    print(f"somnotate SKIPPED — it always reads RF_EEG + EEG2 + EMG, "
          f"but this recording has no {', '.join(_missing_som)}.")
else:
    _run_somnotate()
    som_vec = load_somnotate_vec(som_hyp)
    print(f"somnotate: {len(som_vec)} epochs;",
          ", ".join(f"{STATE_NAMES[s]} {(som_vec == s).sum()} ({100 * (som_vec == s).sum() / len(som_vec):.1f}%)"
                    for s in (1, 2, 3)))'''))

# ============================================================ md: section 5
cells.append(new_markdown_cell(r'''## 5. Method 3: sDREAMER (pre-trained MoE Transformer, 1-s resolution)

Third opinion from a different architecture family: the self-distilled
Mixture-of-Modality-Experts Transformer of Chen et al. (IEEE ICDH 2023),
with the pretrained weights shipped by the yzhaoinuw/sleep_scoring app
(`tools/sleep_scoring/models/sdreamer/checkpoints`). It needs CPU torch +
`timm` + `einops` (Python-side, not `pomegranate`-locked), so it also runs as
a **subprocess in the separate `sdreamer` environment**, via the repo-root
adapter `sdreamer_infer.py`: the adapter reads this run's EDF (the exact
span/channels REST sees, `TIME_CLIP` included), band-limits it to the
acquisition bandwidth of the model's training data (**EEG 1–80 Hz, EMG
20–200 Hz** — broadband input collapses the pretrained model; calibrated
2026-10-08, see `docs/staging_tools_survey.md`), and writes one score per
**1 second** (0=Wake 1=NREM 2=REM). Downstream, the 1-s scores are
majority-voted onto the 4-s epoch grid so all methods share one time axis;
the raw 1-s resolution is kept in the saved `.npy`. The step skips itself
when the environment, the tool clone or the weights are absent.'''))

cells.append(new_code_cell(r'''sdreamer_1s_file = RUN_DIR / f"{REC_NAME}{TAG}_sdreamer_1s.npy"


def _run_sdreamer():
    cmd = [str(SDREAMER_PY), str(ROOT / "sdreamer_infer.py"),
           str(edf_rest), str(sdreamer_1s_file)]
    print("$", *cmd, flush=True)
    env = {**os.environ, "MPLBACKEND": "Agg"}     # do not inherit the notebook inline backend
    for attempt in range(3):                      # retry around transient file locks (AV scans)
        r = subprocess.run(cmd, cwd=str(ROOT), env=env,
                           capture_output=True, text=True, errors="replace")
        if r.returncode == 0:
            print((r.stdout or "")[-800:])
            return
        print(f"  attempt {attempt + 1} failed (rc={r.returncode}), retrying in 8 s...")
        print((r.stdout or "")[-500:]); print((r.stderr or "")[-800:])
        time.sleep(8)
    raise RuntimeError("sDREAMER inference failed")


SDREAMER_READY = (SDREAMER_PY.exists()
                  and (SDREAMER_DIR / "app_src").exists()
                  and (SDREAMER_DIR / "models" / "sdreamer" / "checkpoints").exists()
                  and edf_rest.exists())
if not SDREAMER_READY:
    sdreamer_1s = None    # downstream cells treat this as "sDREAMER did not run"
    print("sDREAMER SKIPPED — needs the `sdreamer` conda env (SDREAMER_PY), "
          "tools/sleep_scoring with the pretrained checkpoint, and this run's EDF.")
else:
    if sdreamer_1s_file.exists():                 # idempotent on cell re-runs
        print(f"reusing existing {sdreamer_1s_file.name}")
    else:
        _run_sdreamer()
    sdreamer_1s = load_sdreamer_scores(sdreamer_1s_file)
    print(f"sDREAMER: {len(sdreamer_1s)} one-second scores;",
          ", ".join(f"{STATE_NAMES[s + 1]} {(sdreamer_1s == s).sum()} "
                    f"({100 * (sdreamer_1s == s).sum() / len(sdreamer_1s):.1f}%)"
                    for s in (0, 1, 2)))'''))

# ============================================================ md: section 6
cells.append(new_markdown_cell(r'''## 6. Alignment and agreement across methods

All methods use 4 s epochs, so the vectors are simply aligned to the
shortest common length. State fractions and pairwise agreement are reported.'''))

cells.append(new_code_cell(r'''vecs = {"REST": load_rest_scores(rest_mat)}
if som_hyp is not None:
    vecs["somnotate"] = load_somnotate_vec(som_hyp)
n_ep = min(map(len, vecs.values()))
if sdreamer_1s is not None:
    vecs["sDREAMER"] = sdreamer_to_epochs(sdreamer_1s, n_ep)
vecs = {k: v[:n_ep] for k, v in vecs.items()}
hours = np.arange(n_ep) * EPOCH / 3600.0
dur_h = hours[-1]
print(f"Aligned to {n_ep} epochs = {dur_h:.2f} h")

rows = {}
for t, v in vecs.items():
    tot = max((v > 0).sum(), 1)
    rows[t] = {**{STATE_NAMES[s]: 100 * (v == s).sum() / tot for s in (1, 2, 3)},
               "un-scored epochs": int((v == 0).sum())}
stats = pd.DataFrame(rows).T
display(stats.round(1))

from itertools import combinations
agree = {}
for a, b in combinations(vecs, 2):
    va, vb = vecs[a], vecs[b]
    m = (va > 0) & (vb > 0)
    agree[f"{a} × {b}"] = 100 * (va[m] == vb[m]).mean()
print("Pairwise agreement (epochs scored by both, %):")
for k, v in agree.items():
    print(f"  {k}: {v:.1f}%")
unanimous = 100 * (np.logical_and.reduce([(v == vecs["REST"]) for v in vecs.values()])
                   & (vecs["REST"] > 0)).mean()
print(f"Unanimous agreement (all {len(vecs)} methods): {unanimous:.1f}%")

summary = stats.round(2).copy()
summary.index.name = "method"
for k, v in agree.items():
    summary.loc[k] = np.nan
summary.to_csv(RUN_DIR / "sleep_stats_summary.csv", encoding="utf-8-sig")
print(f"Statistics saved -> {RUN_DIR / 'sleep_stats_summary.csv'}")'''))

# ============================================================ md: section 6
cells.append(new_markdown_cell(r'''## 7. Figures

**7.1 One figure per method:** hypnogram (state raster) + EEG spectrogram +
EEG/EMG waveform envelopes, with a wall-clock axis on top. The EEG trace is
Hampel-despiked and its y-axis auto-scaled (p95×1.2) so sparse electrode
artifacts don't flatten it; the EMG trace is shown raw. **7.2** a
comparison figure across methods. All figures are saved into this run's output
folder `results/<recording><TAG>_<timestamp>/` (PNG 350 dpi + vector PDF).'''))

cells.append(new_code_cell(r'''import staging_plot as SP
from staging_plot import (
    SPEC_CMAP, STATE_TEXT, WAVE_GRAY_EEG, WAVE_GRAY_EMG,
    _color_state_labels, _clock_axis, fig_data,
    render_method_figure, render_comparison,
    render_pka_overlay, render_pka_qa,
)

# All figure code (spectrogram / envelopes / hypnograms / iFLiP3 panels) lives
# in staging_plot.py so the GUI writes exactly the same PNG/PDF. Only these
# imports are needed here; do not inline plotting again.
SP.apply_style()
print("Figure helpers loaded from staging_plot.py")'''))

cells.append(new_code_cell(r'''# ---- 7.1 one figure per method (full length) --------------------------------
eeg = sigs[EEG_CH].astype(np.float64)[:n_ep * int(FS * EPOCH)]
emg = sigs[EMG_CH].astype(np.float64)[:n_ep * int(FS * EPOCH)]
fd = fig_data(eeg, emg, 0.0)
print(f"Spectrogram {fd['S'].shape}, EEG (Hampel-despiked) ±{fd['eeg_ylim']:.0f} µV, EMG (raw) ±{fd['emg_ylim']:.0f} µV")

for tool, vec in vecs.items():
    render_method_figure(tool, vec, hours, fd, start_dt, RUN_DIR,
                         eeg_label=EEG_CH, emg_label=EMG_CH)
    plt.show()
    print(f"Saved fig_staging_{tool}.png / .pdf")'''))

cells.append(new_code_cell(r'''# ---- 7.2 comparison across methods -----------------------------------------
render_comparison(vecs, hours, start_dt, RUN_DIR)
plt.show()
print("Saved fig_methods_comparison.png / .pdf")'''))

# ============================================================ md: section 7
cells.append(new_markdown_cell(r'''## 8. Optional: re-plot a time window (no re-staging)

Set `FIG_CLIPS` to a list of `(start_s, end_s)` windows in recording seconds
(`None` end = until the end) and run this section: it re-renders the
section-7 figures for each window **without re-running any staging**.
Staging results are reloaded from `REPLOT_RUN_DIR` (default: this run's
output folder, which must be a full-length run) and the EEG/EMG signals from
the 1 kHz cache, so this also works after restarting the kernel. Windows snap
to the 4 s epoch grid, the x-axis stays in absolute recording time (so each
window keeps its true position and wall-clock labels), and every figure is
saved next to the run's own figures with a `_clip<start>-<end>` suffix —
full-range figures are never overwritten.'''))

cells.append(new_code_cell(r'''# ---- optional: re-plot time windows after staging (section-7 style) --------
# FIG_CLIPS: list of (start_s, end_s) windows in recording seconds (end None = to the end).
# Output: fig_*_clip<start>-<end>.png/pdf next to the run's own figures.
FIG_CLIPS = []          # e.g. [(0, 1800), (7200, None)]
REPLOT_RUN_DIR = None   # e.g. RESULTS / "1_20261011_180117"; None = this run's folder'''))

cells.append(new_code_cell(r'''def _replot():
    if TAG:
        raise ValueError("REPLOT assumes a full-length run (TIME_CLIP = None at staging time); "
                         f"this config has TAG = '{TAG}', so epoch times would be misaligned.")
    replot_dir = Path(REPLOT_RUN_DIR) if REPLOT_RUN_DIR is not None else RUN_DIR
    rest_mat_rp = replot_dir / f"{REC_NAME}{TAG}_REST_V2.0.mat"
    if not rest_mat_rp.exists():
        raise FileNotFoundError(f"no REST result in {replot_dir} — REPLOT_RUN_DIR must be a run folder")

    vecs_rp = {"REST": load_rest_scores(rest_mat_rp)}
    hyp_rp = replot_dir / f"{REC_NAME}{TAG}_automated.hyp"
    if hyp_rp.exists():                            # absent when EEG2 was missing (somnotate skipped)
        vecs_rp["somnotate"] = load_somnotate_vec(hyp_rp)
    n_ep_rp = min(map(len, vecs_rp.values()))
    sd_rp = replot_dir / f"{REC_NAME}{TAG}_sdreamer_1s.npy"
    if sd_rp.exists():                             # absent when the sDREAMER env/weights are missing
        vecs_rp["sDREAMER"] = sdreamer_to_epochs(load_sdreamer_scores(sd_rp), n_ep_rp)
        n_ep_rp = min(map(len, vecs_rp.values()))
    print(f"Re-plotting from {replot_dir}  ({', '.join(vecs_rp)}; {n_ep_rp} epochs)")

    sigs_rp = {}
    for lab in (EEG_CH, EMG_CH):                   # figures need only these two channels
        stem = next(Path(st).stem for st, (l, _k) in CHANNELS.items() if l == lab)
        cache = CACHE_DIR / f"{REC_NAME}_{stem}_{FS}.npy"
        if not cache.exists():
            raise FileNotFoundError(f"{cache} missing — run section 1 (import) once to build the 1 kHz cache")
        sigs_rp[lab] = notch50(np.load(cache))
    dur_rp_s = len(next(iter(sigs_rp.values()))) / FS

    def _suffix(t0, t1):
        return f"_clip{t0:g}-{t1:g}" if t1 is not None else f"_clip{t0:g}-end"

    for t0, t1 in FIG_CLIPS:
        i0, i1 = int(t0 / EPOCH), n_ep_rp if t1 is None else min(int(t1 / EPOCH), n_ep_rp)
        if i1 - i0 < 2:
            raise ValueError(f"FIG_CLIPS window ({t0}, {t1}) holds <2 epochs "
                             f"(recording spans 0..{dur_rp_s:.0f} s)")
        if t1 is not None and t1 > dur_rp_s:
            print(f"  [warn] window end {t1} s is past the recording end ({dur_rp_s:.0f} s) — clipped")
        t0s, t1s = i0 * EPOCH, i1 * EPOCH          # snap to the 4 s epoch grid
        sfx = _suffix(t0, t1)
        hours_c = np.arange(i0, i1) * EPOCH / 3600.0    # absolute recording hours
        fd_c = fig_data(sigs_rp[EEG_CH][int(t0s * FS):int(t1s * FS)].astype(np.float64),
                        sigs_rp[EMG_CH][int(t0s * FS):int(t1s * FS)].astype(np.float64), t0s)
        for tool, v in vecs_rp.items():
            render_method_figure(tool, v[i0:i1], hours_c, fd_c, START, replot_dir, sfx,
                                 eeg_label=EEG_CH, emg_label=EMG_CH)
            plt.show()
            print(f"Saved fig_staging_{tool}{sfx}.png / .pdf")
        render_comparison({k: v[i0:i1] for k, v in vecs_rp.items()},
                          hours_c, START, replot_dir, sfx)
        plt.show()
        print(f"Saved fig_methods_comparison{sfx}.png / .pdf")


if FIG_CLIPS:
    _replot()
else:
    print("FIG_CLIPS is empty — nothing to re-plot. "
          "Set e.g. FIG_CLIPS = [(0, 1800)] (recording seconds) and re-run this cell.")'''))

# ============================================================ md: section 9
cells.append(new_markdown_cell(r'''## 9. iFLiP3 imaging aligned with EEG/EMG

Overlays one or more fluorescence-lifetime recordings (iFLiP3 / TimeHarp
TCSPC, 10 Hz) on the EEG/EMG sleep data. **File format** (reverse-engineered
from `iFLiP3_readData.m`): ASCII header of `header.xxx = value;` lines up to
`header_end`, followed by little-endian uint32 words laid out as
*126 lifetime bins (0.1 ns) + 1 TTL-marks row* per 10 Hz sample per detector
channel.

**Background subtraction** replicates `iFLiP3_calculateMPET.m`: the measured
background curve (short background acquisition, `BGLTCurve`) is corrected for
detector dead time and scaled by the per-sample count efficiency
(`1 − rate × deadTime`); MPET is then the intensity-weighted mean photon
arrival time `Σ(I·t)/ΣI − t0` (ns) over the `PKA_SPC` window, with an
afterpulse term set per series by `apr` (falling back to `PKA_APR = 0.03`;
cross-checked against the iFLiP3 GUI). Each series normally points at its own short dark acquisition via `bgfile`; the
7004 session uses `PKA/BG2.1_PKA001.iFLiP3` and `5HT/BG2.3_5HT001.iFLiP3`.
When a recording has no background acquisition, set `bgfile=None` — MPET then
runs with zero background and the absolute values are not comparable to
BG-corrected recordings (the QA figure prints "none measured").

**One entry per acquisition.** `PKA_SERIES` holds a list, because a session
can carry several independent TCSPC units at once (e.g. Animal7019 runs PKA
on `board-ANALOG-IN-1.dat` and 5-HT on `board-ANALOG-IN-2.dat`,
simultaneously, on two different TimeHarp units). Each entry names its own
file, optional background file, gate channel, afterpulse ratio and alignment
anchor. Paths are absolute literals, so the configuration does not depend on
the `REC_DIR`/parent layout:

- `"gate_window"`: the gate channel's two-level "acquiring" signal brackets
  that acquisition (rising edge = imaging start, falling edge = imaging end);
  the first/last iFLiP samples are mapped linearly onto that window, which
  absorbs the clock drift between the two PCs. The detector reduces the gate
  to 0.1 s block medians and picks the *longest* high plateau, so
  single-sample glitches and impulsive interference (e.g. the ~46 Hz dips
  riding on the 剥夺 7007 ACh gate) cannot chop the plateau into
  sub-threshold runs. Needs the gate to fall while the Intan still records.
- `"start_time"`: map iFLiP t=0 to the header `startTime` relative to `START`.
  Use when the gate never falls (2P kept scanning after the Intan stopped) or
  the iFLiP acquisition was started manually; assumes roughly synchronized PC
  clocks — the printed cross-check quantifies the residual.

Outputs: `fig_pka_overlay_<method>` — one figure per staging method (REST /
somnotate / sDREAMER) with panels a hypnogram, b EEG spectrogram, c EEG, d EMG,
then one MPET panel per sensor (e = first series, f = second, ...), each on its
own y-scale; `fig_pka_qa_<label>` per sensor; and `pka_mpet_<label>.csv`
(time, wall clock, MPET, one state column per method). The section skips itself
automatically when no series is configured or no file is found (recordings
without imaging).'''))

cells.append(new_code_cell(r'''# ---- 9.1 read iFLiP3, subtract background, align each series to its gate ----

# Absolute paths are intentional: the PKA/5HT trees are siblings of the Intan
# session only in some animals, so nothing here depends on the REC_DIR layout.
# Keep the "Aniaml..." typo — it is the real on-disk filename.

# Legacy single-series settings — used only when PKA_SERIES below is empty.
# No-PKA recording: point the paths at nonexistent files in REC_DIR so section 9
# can never overlay another recording's imaging onto this one (runbook §2).
PKA_FILE   = Path(r"E:\睡眠课题\睡眠结构\7034_261111_095934") / "Animal7034-BG2.0.iFLiP3"
PKA_BGFILE = Path(r"E:\睡眠课题\睡眠结构\7034_261111_095934") / "BG+EEG" / "BG2.0.iFLiP3"
GATE_FILE  = Path(r"E:\睡眠课题\睡眠结构\7034_261111_095934") / "board-ANALOG-IN-1.dat"
PKA_ALIGN  = "gate_window"

# One entry per independent TCSPC acquisition: a recording may carry several
# units at once, each with its own lifetime file and its own gate channel.
#   align="gate_window" maps the file onto that gate's high plateau;
#   align="start_time" maps t=0 by the header startTime relative to START.
# bgfile=None -> zero-background MPET (absolute values not comparable across
# recordings with/without a background acquisition).
# 7007_261109 deprivation config (2026-11-09, restore when re-running that session):
# PKA_SERIES = [
#     dict(label="PKA", color="#B02163", align="gate_window", apr=0.07,   # header says 0.078; 0.07 kept to match the earlier runs
#          file=Path(r"F:\EEGEMG+PKA+神经递质\剥夺\PKA\Animal7007\Animal7007_BG2.2_PKA001.iFLiP3"),
#          bgfile=Path(r"F:\EEGEMG+PKA+神经递质\剥夺\PKA\Animal7007\BG2.2_PKA001.iFLiP3"),
#          gate=Path(r"F:\EEGEMG+PKA+神经递质\剥夺\7007_261109_100217\board-ANALOG-IN-2.dat")),  # gate 7.400-39865.300 s, span 39857.90 s vs iFLiP 39857.80 s
#     dict(label="ACh", color="#1B7F5A", align="gate_window", apr=0.078,
#          file=Path(r"F:\EEGEMG+PKA+神经递质\剥夺\ACh\Animal7007\Animal7007_BG2.3_ACh001.iFLiP3"),
#          bgfile=Path(r"F:\EEGEMG+PKA+神经递质\剥夺\ACh\Animal7007\BG2.3_ACh001.iFLiP3"),
#          gate=Path(r"F:\EEGEMG+PKA+神经递质\剥夺\7007_261109_100217\board-ANALOG-IN-1.dat")),  # gate 10.400-39860.600 s, span 39850.20 s vs iFLiP 39850.10 s
# ]
PKA_SERIES = []
if not PKA_SERIES:
    PKA_SERIES = [dict(label="PKA", color="#B02163", align=PKA_ALIGN,
                       file=PKA_FILE, bgfile=PKA_BGFILE, gate=GATE_FILE)]

# MPET parameters (iFLiP3_calculateMPET conventions)
PKA_SPC = (0.4, 12.3)   # ns lifetime window used for MPET
PKA_T0  = None          # ns offset subtracted from MPET; None = header state.t0.Value
PKA_APR = 0.03          # default afterpulse ratio for series without their own "apr"
                        # (0.04 = PDA44 setting 3, 0.08 = setting 4; omitting the term
                        # biases MPET ~+0.1 ns high). Per-series "apr" overrides this, so
                        # a PKA/5HT pair need not share an afterpulse setting.


from pka_infer import (
    read_iflip3, iflip3_mpet, find_gate_window, find_gate_edges, load_series,
    bin_epochs, write_mpet_csv,
)

PKA_READY = bool(PKA_SERIES)
pka_data = {}
if not PKA_READY:
    print("Section 9 skipped — no iFLiP3 series configured for this recording")

if PKA_READY:
    rec_s = len(sigs[EEG_CH]) / FS
    for spec in PKA_SERIES:
        d = load_series(spec, START, rec_s, spc=PKA_SPC, t0=PKA_T0,
                        default_apr=PKA_APR, log=print)
        if d is not None:
            pka_data[spec["label"]] = d

PKA_READY = bool(pka_data)
if PKA_READY:
    print(f"Aligned series: {', '.join(pka_data)}")
elif PKA_SERIES:
    print("Section 9: no iFLiP3 series could be aligned — figures skipped")'''))

cells.append(new_code_cell(r'''# ---- 9.2 overlay figures: one per sensor x staging method ------------------
if PKA_READY:
    n_ep_p = min([n_ep] + [len(v) for v in vecs.values()])
    hours_p = np.arange(n_ep_p) * EPOCH / 3600.0
    eeg_p = sigs[EEG_CH].astype(np.float64)[:n_ep_p * int(FS * EPOCH)]
    emg_p = sigs[EMG_CH].astype(np.float64)[:n_ep_p * int(FS * EPOCH)]
    fd_p = fig_data(eeg_p, emg_p, 0.0)         # method-independent: computed once

    # per sensor: 4 s epoch mean of MPET + its own y-range (method-independent)
    for label, d in pka_data.items():
        bin_epochs(d, n_ep_p, EPOCH)

    methods_done = []
    for method, vec_m in vecs.items():
        fig = render_pka_overlay(method, vec_m[:n_ep_p], hours_p, fd_p, pka_data,
                                 start_dt, RUN_DIR, EEG_CH, EMG_CH)
        plt.show()
        plt.close(fig)
        methods_done.append(method)
    print(f"Saved {len(methods_done)} overlay figures ({len(pka_data)} MPET panels each): "
          f"{', '.join(methods_done)}")

    for label, d in pka_data.items():
        write_mpet_csv(RUN_DIR / f"pka_mpet_{label}.csv", label, d, vecs, n_ep_p,
                       START, EPOCH)
        print(f"Saved {RUN_DIR / f'pka_mpet_{label}.csv'}")
else:
    print("PKA_READY is False — overlay figure skipped")'''))

cells.append(new_code_cell(r'''# ---- 9.3 QA per series: background curve, corrected decay, MPET per state ---
if PKA_READY:
    # state split always uses REST (the 9.2 loop leaves vec_p on the last method)
    vec_q = vecs.get("REST", next(iter(vecs.values())))
    for label, d in pka_data.items():
        fig = render_pka_qa(label, d, vec_q, RUN_DIR)
        plt.show()
        plt.close(fig)
        print(f"Saved {RUN_DIR / f'fig_pka_qa_{label}.png'} / .pdf")
else:
    print("PKA_READY is False — QA figure skipped")'''))

# ============================================================ md: outro
cells.append(new_markdown_cell(r'''## Output files

**Each run creates `results/<recording><TAG>_<timestamp>/` containing:**

| File | Content |
|------|---------|
| `<recording><TAG>_REST_V2.0.mat` | REST staging (1=Wake 2=NREM 3=REM 4=artifact) |
| `<recording><TAG>_automated.hyp` | somnotate staging (state intervals; only when 2 EEG channels are present) |
| `<recording><TAG>_sdreamer_1s.npy` | sDREAMER staging, one int8 score per 1 s (0=Wake 1=NREM 2=REM; only when the `sdreamer` env + weights exist) |
| `sleep_stats_summary.csv` | Wake/NREM/REM fractions per method + agreement |
| `fig_staging_<method>.png/.pdf` | one figure per method (raster + spectrogram + waveforms) |
| `fig_methods_comparison.png/.pdf` | comparison across the methods that ran |
| `fig_*_clip<start>-<end>.png/.pdf` | optional section-8 re-plots of a time window (no re-staging) |
| `fig_pka_overlay_<method>.png/.pdf` | one figure per staging method: a hypnogram, b EEG spectrogram, c/d EEG+EMG, then one MPET panel per sensor (e, f, …) with independent y-scale (section 9; only when the iFLiP files exist) |
| `pka_mpet_<label>.csv` | per-sample MPET with `time_s`, wall-clock `datetime`, `mpet_ns`, `state` (= REST) and `state_REST`/`state_somnotate`/`state_sDREAMER` (0 = method absent) |
| `fig_pka_qa_<label>.png/.pdf` | per-series QA: background curve, raw vs corrected decay, MPET per sleep state (REST assignment) |

**Intermediates** (managed automatically): `edf/cache/` (1 kHz decimation
cache), `edf/rest/` (EDF), `somnotate_run/data/` (preprocessing & training
data).

## References

- REST: Shi et al., *A refined, comprehensive protocol for automated sleep staging in mice* — https://github.com/SukiyakiP/REST
- somnotate: Brodersen et al. — https://github.com/paulbrodersen/somnotate (training data Zenodo doi:10.5281/zenodo.10200482)

## FAQ

- **Don't know the exact recording start time?** Set `START = None`. Nothing
  in the staging depends on it; the top axis of the figures then shows elapsed
  time (h) instead of wall-clock, and the EDF header gets a placeholder date.
- **Results unchanged after editing TIME_CLIP or the recording?** Every run
  creates a fresh folder and re-runs everything. The 1 kHz decimation cache is
  keyed on source file + size and is recomputed automatically when the source
  changes (or force it with `RERUN = ["dat"]`).
- **somnotate complains about pomegranate?** Make sure `SOMNOTATE_PY` points
  to an environment with Python ≤ 3.9 and `pomegranate<1.0` installed.
- **REST reports a missing checkpoint?** Check that
  `tools/REST/checkpoints/Deeper_and_wider/best_acc.pth` exists.'''))

# ============================================================ assemble
from pathlib import Path as _Here
HERE = _Here(__file__).resolve().parent
nb = new_notebook(cells=cells, metadata={
    "kernelspec": KERNELSPEC,
    "language_info": {"name": "python", "version": "3.11"},
})
nbformat.write(nb, str(HERE / "sleep_staging_pipeline.ipynb"))
print(f"wrote {HERE / 'sleep_staging_pipeline.ipynb'}")

# validation copy: force every stage
for c in nb.cells:
    if c.cell_type == "code" and "RERUN = []" in c.source:
        c.source = c.source.replace(
            "RERUN = []",
            "RERUN = ['dat', 'edf', 'rest', 'somnotate']")
nbformat.write(nb, str(HERE / "_validate_pipeline.ipynb"))
print(f"wrote {HERE / '_validate_pipeline.ipynb'}")
