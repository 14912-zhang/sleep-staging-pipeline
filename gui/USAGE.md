# Quick-Check GUI — Step-by-Step Guide

For the workflow "I have one (or a batch of) new recording(s) — how do I go
from inspection to the training set?". Implementation details and design
constraints are in [README.md](README.md); this file only covers the steps.
The multi-file features in the left panel were added on 2026-11-17.

> The interface labels are Chinese in the current build; the on-screen label is
> quoted together with an English gloss where it matters.

---

## 0. Launch

```bash
cd <eeg-emg>
python -I gui/pipeline_gui.py
```

Self-test (writes nothing, offscreen):

```bash
QT_QPA_PLATFORM=offscreen python -I gui/pipeline_gui.py --self-test
```

The window is **left session panel** + **five tabs** on the right
(① Channels & selection → ② Analysis → ③ Neurotransmitter (iFLiP3) →
④ Add to training set → ⑤ Annotation). The left panel is a multi-file manager:
one list + four buttons; it hides automatically on tab ⑤ (the annotation panel
has its own `rest_ft` session list) and reappears on the other tabs.

## 1. Interface overview

| Area | Content |
|---|---|
| Left list | One row per recording: `<session folder>  <duration>h  <status>`; statuses: `未准备` not prepared / `准备中…` preparing / `已准备` prepared / `REST✓` / `REST+递质✓` REST + neurotransmitter / `错误` error. **Click a row to switch the whole visualization.** |
| Left buttons | `添加录音…` Add recording (one folder), `扫描父目录…` Scan parent folder (recursively find sessions), `移除选中` Remove selected, `批量 REST` Batch REST |
| Tab ① | Pick the folder, check START / REC_NAME / analysis window, inspect the four-channel waveforms and §2.1 metrics, choose EEG/EMG |
| Tab ② | REST quick check: log, staging figure, per-channel state metrics, conclusion |
| Tab ③ | iFLiP3 auto-discovery + fluorescence-lifetime analysis (optional) |
| Tab ④ | Register the analyzed recording into the `rest_ft` training set (optional) |
| Tab ⑤ | Embedded annotation panel (manual review/relabel, neurotransmitter waveform rows, transition/raw plot, export `.hyp`) |

![Tab ①: channel selection](images/tab1_channels.png)

---

## 2. One recording: from opening to result

1. **Add** — `添加录音…` → pick an Intan one-file-per-channel session folder
   (must contain `time.dat`). It prepares automatically (1 kHz cache +
   envelopes + metrics).
2. **Check START** — the START field on tab ① is prefilled from the folder name
   / mtime; verify with `mtime − duration` (runbook
   `docs/running_the_pipeline.md` §2). START only changes the wall-clock axis,
   not the staging.
3. **Check REC_NAME** — defaults to the folder-name prefix (e.g. `7034`).
   **Different sessions of the same animal need different names** (e.g.
   `7034b`) — REC_NAME is the prefix of the output directory and cache, and
   two recordings sharing a name overwrite each other (the 7007 collision).
4. **Check channel quality** — tab ① right side waveforms + metrics table
   (HF% / 50Hz% / artifact% / δ% / RMS); the "provisional recommendation" box
   below suggests an EEG/EMG pair.
5. **Choose channels** — pick one EEG and one EMG from the dropdowns (default
   = recommendation). If unsure, run both pairs and compare (runbook §2.1
   criteria: EEG δ NREM/Wake ≥ 2×, EMG RMS W/N ≥ 2×).
6. **Run REST** — click `跑 REST 快检` (Run REST quick check) on tab ① (or
   from tab ②). When it finishes, tab ② shows the staging figure + per-channel
   δN/δW, W/N RMS, AUC and the final conclusion; the left row becomes `REST✓`.
7. **Read the conclusion** — the conclusion box says whether the current pair
   matches the recommendation; if not, click `按推荐通道重跑` (re-run with the
   recommended pair). REST occasionally yields 0 % REM (seen on 7004/7040) —
   never trust a single method for key metrics.
8. **Optional analysis window** — tick `只分析时段` (only analyze a window) and
   type `start-end` (`HH:MM:SS-HH:MM:SS`, also `MM:SS` or plain seconds;
   separators `-`/`~`/`,`/space), e.g. `01:00:00-02:00:00`. When ticked, the
   field is prefilled with the full `00:00:00-<duration>`. If START is an ISO
   time, the gray line below shows the wall-clock span of that window. The
   output folder is named `_clip{start}-{end}`; the staging figure and state
   strip keep the **absolute position in the recording** (x axis starts at the
   window start in hours, not stretched to full length). An end beyond the
   recording is clamped; a start beyond it or a bad format shows a warning.

   ![Tab ②: REST analysis](images/tab2_rest.png)

## 3. Batch analysis (left panel)

1. **Batch add** — `扫描父目录…` → pick a parent folder (e.g.
   `E:\睡眠课题\睡眠结构`). The GUI discovers all Intan session folders down to
   3 levels, shows a confirmation list, and adds them all to the left panel
   (not prepared yet — **clicking a row prepares it**).
2. **Check one by one** — click each row, verify START / REC_NAME / channel
   pair on tab ①. Each session remembers its own settings.
3. **Batch REST** — click `批量 REST` → a confirmation lists each session's
   `REC_NAME / channel pair / START / window (or full) / duration` (sessions
   without a chosen pair use the metric recommendation) → start.
   - Only sessions **without a REST result** run; existing ones are skipped
     (re-run individually to overwrite).
   - **A REC_NAME conflict refuses to start** and lists the conflicting
     sessions — rename them first.
   - Runs sequentially in the background; each session writes its own
     `results/<REC_NAME>_<timestamp>/`; a failure in one does not stop the
     rest. `取消` (Cancel) takes effect at the boundary of the current session.
4. **Switch views** — during and after the batch, click any row to switch its
   waveforms / metrics / REST figure (finished rows turn `REST✓` live).
5. **Reload an old run** — re-add a previously analyzed recording with
   `添加录音…`; once prepared, the GUI matches `run.json` in `results/` and
   reloads its latest REST figure automatically (status bar shows "reloaded
   historical run") — no re-run needed.
6. **Remove** — select a row → `移除选中` (removes it from the list only, no
   files are deleted).

## 4. Neurotransmitter (tab ③, optional)

Prerequisite: the current session has a REST run on tab ② (each session is
independent; the analysis follows the session you are viewing).

1. `自动发现 iFLiP3/BG/gate` — scans the session folder and sibling folders for
   `.iFLiP3`, pairs main/background and matches the gate; known
   neurotransmitters (PKA/5HT/ACh/DA) get their historical apr filled in,
   **unknown neurotransmitters (NE/GABA/…) leave apr empty and must be filled
   in manually** (0–0.2).
2. Check the table (label / color / alignment / apr / three file paths); every
   row is editable; alignment is `gate_window` (gate falls inside the
   recording — almost always) or `start_time`.
3. `跑 iFLiP3 分析` — writes a `pka_<timestamp>/` subfolder inside the run
   directory (re-running never overwrites; a new folder is created):
   `fig_pka_overlay_REST.*`, `fig_pka_qa_<label>.*`, `pka_mpet_<label>.csv`.
4. On completion, `pka_csv` / `nt_csv` are attached to the session (carried
   into tab ④ registration and drawn as neurotransmitter waveform rows in tab
   ⑤). The left row turns `REST+递质✓`.

   ![Tab ③: iFLiP3](images/tab3_iflip3.png)

## 5. Add to the training set (tab ④, optional)

1. Switch to the session to register; tab ④ prefills id / animal / hours /
   note and infers the "experiment type" from the raw recording folder
   (`EEG/EMG only`, `PKA`, `5HT+PKA`, `ACh+PKA`, `DA+PKA`); change the dropdown
   if it is wrong.
2. Tick/untick `加入 LOSO 训练折` (add to the LOSO training fold); click
   `预览动作（dry-run）` first to check the log for conflicts.
3. `登记并建特征` (register and build features): copies the run + EDF into
   `dataset/` (md5 verified), backs up and appends
   `rest_ft/configs/sessions.json`, runs `build_data.py --build/--check`.
   Failure rolls back automatically. **An existing id is never overwritten.**
4. `打开标注台标注` (open annotation) switches the same window to tab ⑤ with
   the newly registered session (the annotation panel from
   `rest_ft/src/annotate_gui.py` is embedded, no second process). The
   annotation controls are the same as the standalone `annotate_gui.py`:
   `w/n/r/a/x` label the current epoch, `space` accepts the whole screen, `p`
   previous screen, `d` toggle drag painting, `u` undo, `q` save (embedded mode
   saves without quitting), `export .hyp`, `transition plot…`, `raw plot…`.
   These shortcuts only work while tab ⑤ is active. Annotations are written to
   `rest_ft/annotations/<id>_manual.npz`; the standalone window is still
   available via `rest_ft/src/annotate_gui.py --session <id>`.

   ![Tab ④: dataset intake](images/tab4_dataset.png)

## 6. Annotation panel (tab ⑤)

![Tab ⑤: annotation](images/tab5_annotation.png)

- The left list is `rest_ft/configs/sessions.json` (grouped into manual groups
  and EEG/EMG-only vs neurotransmitter categories); the right side shows the
  current 60 s window: hypnogram strip, 1/f-residual spectrum, EEG and EMG
  traces.
- Use the `screen` dropdown for 30 min / 5 min / 60 s / 10 s views, `whole` for
  the full session, and the `jump to h:` box to move around.
- Paint labels by dragging (`drag paint`), or use the keyboard: `w`/`n`/`r`/`a`
  (Wake/NREM/REM/artifact), `x`, `space` accept screen, `p` previous screen,
  `u` undo, `q` save. `export .hyp` writes the hypnogram file.

## 7. Where results and caches live

| Content | Location |
|---|---|
| Each analysis output | `eeg-emg/results/<REC_NAME><TAG>_<timestamp>/` (`_REST_V2.0.mat`, `rest_stats.csv`, `sleep_stats_summary.csv`, `fig_staging_REST.*`, `run.json`, optional `pka_*/`) |
| 1 kHz cache | `gui_work/<session name>/cache/` (GUI-specific); global pointer JSONs in `edf/cache/*.json` (matched by source path + size — **moving the drive/path forces re-extraction**) |
| Failed runs | Also leave a folder and partial outputs — delete the old folder per the runbook |

## 8. FAQ

- **Selected a channel but nothing changed** → see the channel-naming contract
  hint at the bottom of tab ① (`README.md` "Channel naming contract").
- **A recording stays "preparing"** → the first cache build decimates from
  30 kHz; on a mechanical disk it is slow. The status bar shows `i/N` progress.
- **Batch buttons are gray** → a background task is running (prepare/spectrum);
  wait for it to finish or click `取消` (cancel).
- **Two recordings share a name** → batch refuses and lists the conflicts;
  rename them one by one.
- **Switching away and back keeps the previous figure** → each session keeps
  its own state, including unfinished background results (completed on
  return).
- **REST gives 0 % REM** → known occasional behavior (7004/7040); do not rely
  on REST alone for key metrics.
