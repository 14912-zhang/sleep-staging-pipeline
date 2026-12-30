# -*- coding: utf-8 -*-
"""REST sleep staging — the single implementation shared by the pipeline
notebook (section 3) and the quick-check GUI (`gui/pipeline_gui.py`).

The notebook cell used to define this inline, which made it impossible to call
from outside the kernel. Moved here verbatim (2026-11-17) so both front-ends
produce identical scores; any behavioural change here changes notebook runs too.

Input:  a 1 kHz EDF with an EEG channel whose name contains ``RF`` (not ``LP``)
        and an EMG channel whose name contains ``EMG``.
Output: ``<out_mat>`` with ``score`` (1=Wake 2=NREM 3=REM 4=artifact, one value
        per 4 s epoch) and ``power`` (per-epoch band powers), plus the smoothed
        score array as the return value.

Since 2026-11-21 the window tiling and post-processing live in
``rest_decode.py`` so the ``rest_ft`` tuning harness and production use one
implementation.  ``run_rest(..., postproc="legacy")`` (the default) reproduces
the historical output bit for bit; ``postproc="v2"`` takes a config dict from
``rest_decode`` (the 2026-11-21 search found no variant that beat legacy, so
legacy stays the default).
"""
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rest_decode import (LEGACY_CFG, SHORT_BOUT_MIN, STEP, WIN_LEN,  # noqa: E402
                         decode, filter_short_bouts, merged_config, predict_probs)

CKPT_DIR = ROOT / "tools" / "REST" / "checkpoints" / "Deeper_and_wider"

EMG_BAND_HZ = None               # no extra filtering here (the model does it)


def run_rest(edf_path, out_mat, log=print, ckpt_dir=CKPT_DIR,
             postproc="legacy", decode_cfg=None):
    """Score one EDF with the pretrained REST transformer.

    Parameters mirror the notebook section-3 cell exactly: 512 Hz input,
    ``win_len=120`` / ``step=90`` sequences, a padded tail window for the
    uncovered epochs, Viterbi smoothing, short-bout merging and the REST
    artifact filter.

    ``postproc="legacy"`` reproduces the historical behaviour bit for bit.
    ``postproc="v2"`` uses ``decode_cfg`` (see ``rest_decode.py`` for the keys);
    the winning tuning config is stored in
    ``rest_ft/configs/rest_postproc.json``.

    Returns ``dict(score=..., power=..., postproc=...)`` (the first two are the
    objects written to ``out_mat``).
    """
    import gc

    import mne
    import torch

    if str(ROOT / "tools" / "REST") not in sys.path:
        sys.path.insert(0, str(ROOT / "tools" / "REST"))
    from ArtifactFilter import flag_artifacts
    from RESTCORE import REST
    from RESTutils import compute_powers_welch_tensor, data_process_tensor

    mne.set_log_level("ERROR")
    edf_path, out_mat = Path(edf_path), Path(out_mat)
    out_mat.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"REST device: {device}")
    model = REST(in_feat=130, n_classes=4, win_len=WIN_LEN, d_model=384, nhead=8,
                 nlayers_epoch=4, nlayers_seq=6, ff=768, fc_hidden1=256,
                 fc_hidden2=128, dropout=0.15, use_layernorm=True).to(device)
    model.load_state_dict(torch.load(Path(ckpt_dir) / "best_acc.pth", weights_only=True,
                                     map_location=device))
    model.eval()

    raw = mne.io.read_raw_edf(str(edf_path), preload=True, verbose=False)
    if raw.info["sfreq"] != 512:
        raw.resample(512)
    ch = raw.info["ch_names"]
    eeg_ix = [i for i, nm in enumerate(ch) if "RF" in nm and "LP" not in nm]
    emg_ix = [i for i, nm in enumerate(ch) if "EMG" in nm]
    if not eeg_ix or not emg_ix:
        raise RuntimeError(f"EDF is missing RF/EMG channels: {ch}")
    EEG, EMG = raw.get_data(eeg_ix), raw.get_data(emg_ix[0])
    raw.close()
    log(f"EDF {edf_path.name}: {EEG.shape[1] / 512:.0f} s, "
        f"EEG={[ch[i] for i in eeg_ix]}, EMG={ch[emg_ix[0]]}")

    cfg = dict(LEGACY_CFG) if postproc == "legacy" else merged_config(decode_cfg)
    with torch.no_grad():
        power = compute_powers_welch_tensor(EEG * 1e6, EMG * 1e6, sfreq=512, s=4,
                                            device=device)
        EEG_STFT, EMG_STFT = data_process_tensor(EEG, EMG, fs=512, device=device)
        STFT = np.concatenate((EEG_STFT, EMG_STFT), axis=-1)
        probs = predict_probs(model, STFT, WIN_LEN, STEP, device=str(device),
                              agg=cfg["agg"])

    art = flag_artifacts(EEG[0], fs=512, epoch_seconds=4)
    score = decode(probs, cfg, artifact_mask=art) + 1
    log(f"REST post-processing: {postproc} (agg={cfg['agg']}, "
        f"{len(score)} epochs, artifact {int((score == 4).sum())})")

    savemat(out_mat, {"score": score, "power": power})
    del EEG, EMG, STFT, probs
    gc.collect()
    log(f"Saved {out_mat} ({len(score)} epochs)")
    return {"score": score, "power": power, "postproc": cfg}


def load_scores(path):
    """REST .mat score -> notebook coding (1=Wake 2=NREM 3=REM, 4/other=0).

    Same mapping as the notebook's ``load_rest_scores``.
    """
    s = loadmat(path)["score"].flatten().astype(int)
    return np.array([{1: 1, 2: 2, 3: 3}.get(int(x), 0) for x in s], dtype=int)


def load_raw_scores(path):
    """REST .mat score as stored (1=Wake 2=NREM 3=REM 4=artifact)."""
    return loadmat(path)["score"].flatten().astype(int)
