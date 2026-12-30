"""sDREAMER inference adapter — the bridge between the eegemg notebook
pipeline and the pretrained sDREAMER weights (yzhaoinuw/sleep_scoring).

Run INSIDE the `sdreamer` conda env (CPU torch + timm + einops + mne):
    python sdreamer_infer.py <edf_path> <out.npy>

Input: the same REST EDF the pipeline feeds REST (1 kHz, RF_EEG + EMG;
TIME_CLIP already applied by the notebook). The signals are band-limited to
the acquisition bandwidth sDREAMER's training data was recorded with —
EEG 1-80 Hz, EMG 20-200 Hz (4th-order butter, zero-phase). Feeding broadband
signal collapses the pretrained model (~99% Wake); the band edges were
calibrated on 2026-10-08, see eeg-emg/docs/staging_tools_survey.md.

Output: int8 array, one score per 1 s, codes 0=Wake 1=NREM 2=REM
(app_src/config.py: "index 0 -> Wake, 1 -> NREM, 2 -> REM, 3 -> MA").
"""
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

TOOLS = Path(__file__).resolve().parent / "tools" / "sleep_scoring"
CKPT = TOOLS / "models" / "sdreamer" / "checkpoints"

FS_EDF = 1000          # the pipeline's EDF export rate
BAND = {"eeg": (1.0, 80.0), "emg": (20.0, 200.0)}


def main() -> None:
    edf_path, out_path = map(Path, sys.argv[1:3])
    sys.argv = [sys.argv[0]]    # app_src.run_inference_sdreamer.build_args() parses sys.argv
    sys.path.insert(0, str(TOOLS))
    from app_src.run_inference_sdreamer import infer   # noqa: E402
    import mne                                          # noqa: E402
    mne.set_log_level("ERROR")

    t0 = time.time()
    raw = mne.io.read_raw_edf(str(edf_path), preload=True, verbose="ERROR")
    if round(raw.info["sfreq"]) != FS_EDF:
        raw.resample(FS_EDF)
    ch = raw.info["ch_names"]
    eeg_ix = [i for i, nm in enumerate(ch) if "RF" in nm and "LP" not in nm]
    emg_ix = [i for i, nm in enumerate(ch) if "EMG" in nm]
    if not eeg_ix or not emg_ix:
        raise RuntimeError(f"EDF is missing RF/EMG channels: {ch}")
    eeg = raw.get_data(eeg_ix)[0].astype(np.float64)    # first RF channel (RF_EEG)
    emg = raw.get_data(emg_ix)[0].astype(np.float64)    # first EMG channel
    raw.close()
    n = min(len(eeg), len(emg))
    eeg, emg = eeg[:n], emg[:n]

    eeg = sosfiltfilt(butter(4, BAND["eeg"], btype="band", fs=FS_EDF, output="sos"), eeg)
    emg = sosfiltfilt(butter(4, BAND["emg"], btype="band", fs=FS_EDF, output="sos"), emg)

    pred1s, _prob = infer({"eeg": eeg, "emg": emg, "eeg_frequency": FS_EDF}, CKPT)
    np.save(out_path, pred1s.astype(np.int8))
    print(f"sDREAMER: {len(pred1s)} one-second scores in {time.time() - t0:.1f} s "
          f"(Wake {int((pred1s == 0).sum())} NREM {int((pred1s == 1).sum())} "
          f"REM {int((pred1s == 2).sum())}) -> {out_path}")


if __name__ == "__main__":
    main()
