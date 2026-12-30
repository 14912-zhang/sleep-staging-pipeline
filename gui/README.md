# REST + iFLiP3 Quick-Check GUI

`gui/` is the **fast lane** of the pipeline: inspect the four channel waveforms
and quality metrics, pick the EEG/EMG pair, run REST, optionally run the
iFLiP3/neurotransmitter analysis, then register the finished recording into the
`rest_ft` training dataset — all in one window, including the annotation panel
(rest_ft's `AnnotatePanel`) embedded as tab ⑤. The full three-method pipeline
(REST + somnotate + sDREAMER) is still run from the notebook; this GUI does not
replace it.

```
pick an Intan folder → ① four-channel waveforms + §2.1 metrics + recommendation → choose channels
                     → ② run REST (same figure / same .mat as the notebook)
                     → ③ (optional) auto-discover → check iFLiP3/BG/gate/apr → MPET/staging analysis
                     → ④ register: copy into dataset/, update sessions.json, build_data
                     → ⑤ annotate: embedded annotation panel (the standalone annotate_gui.py CLI still works)
```

> The interface labels are Chinese in the current build; English glosses are
> given in parentheses below. The documentation itself is in English.

## Launch

Run from the `eeg-emg` root with the `eegemg` environment (PySide6, pyqtgraph,
matplotlib):

```bash
python -I gui/pipeline_gui.py
```

Headless self-test (writes nothing, uses the offscreen Qt platform):

```bash
QT_QPA_PLATFORM=offscreen python -I gui/pipeline_gui.py --self-test
```

The window is a **left session panel** + **five tabs** on the right:
① Channels & selection → ② Analysis → ③ Neurotransmitter (iFLiP3) →
④ Add to training set → ⑤ Annotation. The left panel is a multi-session
manager (list + four buttons); it is hidden automatically on tab ⑤, where the
annotation panel brings its own `rest_ft` session list.

![Tab ①: channel selection](images/tab1_channels.png)

## Left session panel

- **List** — one row per recording: `<session folder>  <duration>h  <status>`.
  Statuses: `未准备` (not prepared) / `准备中…` (preparing) / `已准备`
  (prepared) / `REST✓` / `REST+递质✓` (REST + neurotransmitter) / `错误`
  (error). **A single click switches the whole visualization** to that
  recording.
- **Buttons** — `添加录音…` (Add recording), `扫描父目录…` (Scan parent folder,
  up to 3 levels deep), `移除选中` (Remove selected), `批量 REST` (Batch REST).
- Every recording keeps its own channel pair, START, REC_NAME, analysis window
  and results; background results that arrive while you are viewing another
  session are stashed and replayed when you switch back.

## The five tabs

1. **① Channels & selection** (`① 四通道与选择`) — choose the recording folder;
   the 1 kHz cache is built or reused automatically (1–3 min per channel the
   first time, seconds with a cache). Shows **every detected channel**
   (normally `EMG1/EMG2/EEG1/EEG2`; a missing `amp-A-00X.dat` is listed as
   missing) as 1 s min/max envelopes; zooming to ≤ 60 s switches to the 1 kHz
   raw samples (memmap). The table below lists per-channel HF%, 50 Hz leakage,
   artifact fraction, δ fraction, median RMS and within-kind cross-correlation,
   plus a **provisional recommendation** for the EEG/EMG pair. An optional
   **analysis window** (`只分析时段`) accepts `HH:MM:SS-HH:MM:SS` (also
   `MM:SS` or plain seconds; separators `-`/`~`/`,`/space): REST runs only on
   that span, the output folder is suffixed `_clip<start>-<end>`, and the
   figure/state strip keep the true position inside the recording.
   (The left form sits inside a `QScrollArea`: several `QLineEdit`s in a
   fixed-width form can make Qt's size negotiation loop forever on a machine
   with missing fonts — the scroll area breaks that loop.)
2. **② Analysis** (`② 分析`) — runs REST only. Live log, run directory, the
   notebook-identical four-panel staging figure (a hypnogram / b EEG
   spectrogram / c EEG envelope / d EMG envelope) with REST state colors and
   NREM/REM/Wake shading over all channel envelopes, plus a summary table of
   δN/δW, W/N RMS and AUC per channel and the final conclusion. One click
   re-runs with the recommended pair.

   ![Tab ②: REST analysis](images/tab2_rest.png)

3. **③ Neurotransmitter (iFLiP3)** (`③ 神经递质 (iFLiP3)`) — enabled after a
   REST run. `自动发现 iFLiP3/BG/gate` (auto-discover) scans the recording
   folder and its sibling folders for `.iFLiP3` files, fills in the main/BG
   files, labels, colors, gate and apr; review the table, then run
   `跑 iFLiP3 分析`. Unknown folder names (NE/GABA/…) keep their name, get a
   palette color and an **empty apr that must be filled in manually** (0–0.2);
   any cell can still be edited by hand.

   ![Tab ③: iFLiP3](images/tab3_iflip3.png)

4. **④ Add to training set** (`④ 入训练集`) — `预览动作（dry-run）` shows what
   would happen, `登记并建特征` copies the run/EDF into `dataset/`, appends
   the `sessions.json` record and builds features, and
   `打开标注台标注` jumps to tab ⑤ with the newly registered session. When a
   PKA run exists, `pka_csv`/`nt_csv` are attached automatically. Failed
   builds roll back the copy and `sessions.json`.

   ![Tab ④: dataset intake](images/tab4_dataset.png)

5. **⑤ Annotation** (`⑤ 标注`) — lazily loads and embeds
   `rest_ft/src/annotate_gui.py`'s `AnnotatePanel` in-process (the standalone
   CLI still works): left side is the `rest_ft` session list, neurotransmitter
   waveform rows, `transition plot…` / `raw plot…` buttons; right side is the
   hypnogram strip, 1/f-residual spectrum, EEG and EMG panels with drag
   painting, `export .hyp`, and keyboard shortcuts `w/n/r/a/x` (label),
   `space` (accept whole screen), `p` (previous screen), `d` (drag paint),
   `u` (undo), `q` (save). Shortcuts are active only while tab ⑤ is visible.

   ![Tab ⑤: annotation](images/tab5_annotation.png)

A step-by-step operator guide is in **[USAGE.md](USAGE.md)**.

## Same source as the notebook

- REST: `eeg-emg/rest_infer.py`. Re-running `edf/rest/7034emg2.edf` with it
  reproduced the `score` of run `results/7034emg2_20261117_104622` on all
  8269/8269 epochs.
- Plotting: `eeg-emg/staging_plot.py` (notebook §7/§9.2/§9.3 import it too).
  `python -m staging_plot --self-test` regenerates the 7034emg2
  `fig_staging_REST.png` pixel-for-pixel.
- iFLiP3: `eeg-emg/pka_infer.py`. `python -m pka_infer --self-test` recomputes
  the 7004b `pka_mpet_PKA.csv` (identical MPET; time axis differs by < 0.1 s
  because of the pre-2026-11-09 gate grid) and the QA figures pixel-for-pixel.
- Spectrum: band **0.5–20 Hz**, color scale p2–p98 (notebook behavior).
- **Figures are drawn from the notched 1 kHz cache, not from the EDF**: the
  EDF physical range (±6.388 mV) clips the largest EEG/EMG peaks (7034 EMG
  ~6960 µV); `build_edf` therefore returns the unclipped `sigs` for plotting
  while REST still reads its usual EDF.

## On-screen viewer notes

- Row order matches the notebook: state strip (top) → spectrum → channels.
- Spectrum: 2 s window / 0.5 s hop, 0.5–20 Hz, log10, `SPEC_CMAP`, p2–p98.
- EEG rows are shaded with NREM/REM, EMG rows with Wake.
- **All rows have a fixed 70 px left axis** (the state strip uses a blank axis,
  never `hideAxis` — a hidden axis takes 0 px and shifts the strip by 70 px on
  both sides); the state strip is built as `(N time points, 1, RGB)`
  (col-major) — `(1, N, 3)` draws each epoch as a horizontal band.
- Envelopes use `PlotCurveItem` as the fill boundary (`PlotDataItem(pen=None)`
  does not fill the inner path and once made ≥ 120 s screens blank).

## Channel naming contract

The only way to "select a channel and see no effect": EDF channel names are
rewritten when the EDF is written (notebook §2 rules):

| Selected | EDF name |
|---|---|
| primary EEG | `RF_EEG` |
| other EEG | `EEG2` |
| primary EMG | `EMG` |
| other EMG | `EMG2` |

REST reads the first channel name containing `RF` + the first containing
`EMG`; `build_data.py` does the same. `--self-test` verifies that each EDF name
carries the samples of the channel that was actually chosen.

## iFLiP3 auto-discovery rules (tab ③)

`自动发现` scans `rec_dir` itself and the direct children of `rec_dir.parent`;
in each directory it takes direct `.iFLiP3` files and `BG+EEG/` subfolders:

- **Main / BG** — a file whose name starts with `BG` or is < 1 MB is BG (so the
  53 KB `ACh001.iFLiP3` of Animal7018新/ACh is recognized); the others are main
  acquisitions (≥ 55 MB). Each folder with a main file is one group; the folder
  name is the label.
- **Labels** — PKA/5HT/ACh/DA (case-insensitive) are normalized; for date
  folders (Animal7000/7001) the unique known token in the ancestor path is used
  (`单PKA` → PKA); other names (NE/GABA/…) are kept as-is. Duplicate labels get
  a `-2` suffix.
- **Colors / apr** — PKA `#B02163` apr 0.03; 5HT/ACh `#1B7F5A`, DA `#7B4FA0`,
  apr 0.078. **Unknown labels** get a palette color and an empty apr that must
  be entered; the tooltip shows `state.afterpulseRatio.Value` from the header
  for reference.
- **BG pairing** — match the `BG<n>.<m>` token prefix of the main filename
  (`BG2.2` ↔ `BG2.2001`); if it does not match but there is only one BG, assign
  it with a warning; no BG = zero background (Animal7019).
- **Gate matching** — candidates are the session's `board-ANALOG-IN-*.dat`
  files; for each, `score = 10·|gate_span − iFLiP_span| + |startTime −
  (START + gate_rise)|`; pick the minimum. Logs print Δspan/Δstart/score per
  candidate; `score > 120 s` warns "suspicious match". A single dat is used
  directly; if none is usable it falls back to `align=start_time` (when
  startTime exists) or needs manual selection.
- Gate dat is streamed at 30 kHz over the whole file: two 4–11 h files take
  1–2 min; it runs in a worker with visible logs/progress, and results are
  cached by `path+size+mtime` so "run analysis" does not rescan.
- Discovery is read-only; the only write is the `pka_<ts>/` subfolder created
  after `跑 iFLiP3 分析`.

Covered historical layouts: Animal7019 two-level nesting (`1/`, `2/`);
Animal7000/7001 `<date>/` main + `<date>/BG+EEG/` BG; 7005/7006 `BG2.2001`
prefix BG; D-deprivation trees where only the folder ownership identifies a
BG with a non-matching name.

## iFLiP3 file requirements

- **Main** `.iFLiP3`: ASCII header (`header.<key> = <value>;`, terminated by
  `header_end`) + little-endian uint32; every 10 Hz sample = per-channel
  `nBins` bins + 1 TTL word. Required: `acq.nChannels`, `acq.LTCurveLength`,
  `acq.LTResolution`, `state.samplingFreq.Value`; optional `init.deadTime`,
  `state.t0.Value`, `startTime` (used by `start_time` alignment and gate
  matching).
- **BG** file: same format; if selected it must match the main file in
  `nChannels/LTCurveLength/LTResolution/samplingFreq/deadTime`. None selected =
  zero background.
- **Alignment dat**: Intan `board-ANALOG-IN-*.dat`, int16 30 kHz headerless,
  two-level square wave; `gate_window` takes the longest high plateau; choose
  `start_time` if the gate does not fall inside the recording.
- **apr**: per group, 0–0.2; known labels use historical values, unknown labels
  must be filled in.
- Paths, BG, gate, apr and matching error are written to the `pka` section of
  `run.json`.

## Caches and outputs

- 1 kHz cache: first check `edf/cache/*.json` (key `src`+`size`); otherwise
  write `gui_work/<recording folder>/cache/` (`gui_work/` is gitignored).
  **After moving the raw-recording tree** the old cache JSON's `src` no longer
  matches and the channel is re-extracted (slow); if the file size is unchanged,
  edit `src` in the JSON to the new path to reuse the cache instantly.
- Metrics cache: `gui_work/<recording folder>/metrics.npz|json` (validated by
  channel `src`+`size`).
- Run directory: `results/<REC_NAME><TAG>_<RUN_TS>/`
  - `<stem>_REST_V2.0.mat` (`score` 1=Wake 2=NREM 3=REM 4=artifact)
  - `fig_staging_REST.png|pdf` (notebook four-panel, 0.5–20 Hz, p2–p98)
  - `rest_stats.csv`, `sleep_stats_summary.csv` (UTF-8 BOM, single REST row,
    same columns as the notebook)
  - `run.json` (`mode="rest_quick"`, EDF channel names/labels, time window,
    optional `pka`)
  - PKA: `pka_<YYYYMMDD_HHMMSS>/` subfolder (**re-running never overwrites**
    the previous one): `fig_pka_overlay_REST.png|pdf`,
    `fig_pka_qa_<label>.png|pdf`, `pka_mpet_<label>.csv`
    (`time_s, datetime, mpet_ns, state, state_REST`)
  - **Not written**: `_automated.hyp`, `_sdreamer_1s.npy`,
    `fig_methods_comparison`.

## Adding to the training set (`gui/intake.py`)

1. Copy the whole run folder to `dataset/<run name>/` (excluding `.edf`).
2. Copy the EDF to `dataset/sessions/<id>/<original EDF name>` and verify by
   md5.
3. Back up `rest_ft/configs/sessions.json` (`.bak-<timestamp>`) and append a
   record (`id, animal, edf, mat, hours, category, [pka_csv, nt_csv], note[,
   train:false]`).
4. `build_data.py --build --session <id>` creates `data/<id>.npy` +
   `data/<id>_score.npy`, then `--check --session <id>` verifies them.

An existing id, run folder, EDF copy or leftover feature is refused, never
overwritten; a failed build rolls back `sessions.json` and the copies.
`pka_csv` = the CSV whose label contains PKA; `nt_csv` = the others
(5HT/ACh/DA); both are stored as paths relative to the run folder. `category`
comes from the tab ④ dropdown (`EEG/EMG only` / `PKA` / `5HT+PKA` / `ACh+PKA` /
`DA+PKA`), defaulting from the raw recording tree (`睡眠结构`, `单PKA`,
`5HT+PKA`, `ACh+PKA`, `DA+PKA`). No annotation `.npz` is written here.

## Self-tests (write nothing)

```bash
python -m staging_plot --self-test              # 7034emg2 pixel regression + 0.5–20 Hz
python -m pka_infer --self-test                 # 7004b MPET CSV/QA regression
python -m gui.channel_metrics --self-test       # 7034 §2.1 numbers
python -m gui.intake --self-test                # temp dir: copy/register/refuse/rollback
QT_QPA_PLATFORM=offscreen python gui/pipeline_gui.py --self-test
```

`channel_metrics` uses its own definition of cross-correlation (full-band raw
Pearson) and the 7034 snapshot (EEG1/EEG2 +0.62, EMG1/EMG2 +0.27); the
runbook's `r=+0.11` is not reproducible and is not a baseline. `pka_infer
--self-test` needs the Animal7004 iFLiP3/BG/gate files (under
`E:\睡眠课题\神经递质\EEG EMG+PKA\5HT+PKA\Animal7004\`); prints `[skip]` and
returns 0 when missing. It also checks auto-discovery (7004 two groups, 7019 no
BG, 7018新 53 KB pseudo-BG, 7000 date layout) and gate matching (PKA→IN-1,
5HT→IN-2).

## Limitations

- REST + iFLiP3 only; somnotate/sDREAMER/cross-method comparison need the full
  notebook.
- Metrics use the raw 1 kHz cache (not notched), as in the runbook; only EDF
  and the REST input are 50/100 Hz notched.
- iFLiP3 is read fully into memory as in the notebook (long recordings may take
  several hundred MB); analysis runs in a background thread with visible logs.
- When channel files are missing (e.g. 7036 has no `A-001`, deprivation 7007
  has no `A-003`) only the existing channels are plotted.
