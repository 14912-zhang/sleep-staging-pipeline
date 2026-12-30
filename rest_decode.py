# -*- coding: utf-8 -*-
"""Single REST decoding implementation shared by ``rest_infer.run_rest`` and
the ``rest_ft`` post-processing experiments.

Before 2026-11-21 the window tiling, Viterbi smoothing, short-bout merge and
artifact override all lived inline in ``rest_infer.py``.  They are moved here so
the tuning harness and production run exactly the same code; ``rest_infer``
re-exports ``filter_short_bouts`` / ``SHORT_BOUT_MIN`` for the existing callers
(``rest_ft/src/postprocess.py``, ``transition_constraints.py``).

Two levels of behaviour:

* ``LEGACY_CFG`` reproduces the upstream REST post-processing bit for bit
  (first ``step`` predictions of each 120-epoch window, upstream Viterbi matrix,
  ``SHORT_BOUT_MIN``, artifact override last).
* A config dict can change the window aggregation (``tile`` / ``logit_avg`` /
  ``prob_avg``), the transition matrix, a per-class log-probability bias, the
  short-bout minima, the smoother and the artifact handling.

Config keys (all optional, missing keys fall back to ``LEGACY_CFG``):

    agg            "tile" | "logit_avg" | "prob_avg"
    step           int, window stride used by the averaging variants
    bias           [4] floats added in log space before decoding (None = none)
    transition     4x4 or 3x3 row-stochastic matrix (None = upstream default)
    min_bout       {stage: epochs} (None = SHORT_BOUT_MIN)
    smoother       "viterbi" | "median" | "viterbi_median"
    median_kernel  odd int for the median smoothers (default 5)
    artifact       "override" | "none"
    artifact_merge re-run the short-bout merge after the artifact override

Usage:
  python rest_decode.py --self-test
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

ROOT = Path(__file__).resolve().parent
REST_DIR = ROOT / "tools" / "REST"
if str(REST_DIR) not in sys.path:
    sys.path.insert(0, str(REST_DIR))

from RESTutils import (create_sequences, postprocess_hypnogram,  # noqa: E402
                       sliding_window_logits_average, viterbi_smooth)

# Post-processing constants — keep identical to the notebook's history.
SHORT_BOUT_MIN = {1: 1, 2: 3, 3: 3, 4: 2}
WIN_LEN, STEP = 120, 90          # epochs; REST pretrained sliding window

LEGACY_CFG = {
    "agg": "tile",
    "step": STEP,
    "bias": None,
    "transition": None,
    "min_bout": None,
    "smoother": "viterbi",
    "median_kernel": 5,
    "artifact": "override",
    "artifact_merge": False,
}


def filter_short_bouts(score, min_epochs):
    """Merge bouts shorter than min_epochs[stage] into the preceding bout."""
    out = score.copy()
    i = 0
    while i < len(out):
        j = i
        while j < len(out) and out[j] == out[i]:
            j += 1
        if (j - i) < min_epochs.get(int(out[i]), 1):
            out[i:j] = out[i - 1] if i > 0 else (out[j] if j < len(out) else out[i])
        i = j
    return out


def merged_config(cfg=None):
    """Return ``LEGACY_CFG`` overlaid with the given keys."""
    out = dict(LEGACY_CFG)
    if cfg:
        out.update(cfg)
    return out


# ------------------------------------------------------------------ probs

def _tile_probs(model, feats, win_len, step, device, batch_size=256):
    """Replicates the upstream/production tiling: keep the first ``step``
    predictions of every 120-epoch window, pad the tail window at the front."""
    import torch

    n = len(feats)
    starts = list(range(0, max(n - win_len + 1, 1), step))
    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(starts), batch_size):
            chunk = starts[i:i + batch_size]
            xb = torch.from_numpy(
                np.stack([feats[s:s + win_len] for s in chunk]).astype(np.float32)
            ).to(device)
            p = torch.softmax(model(xb), dim=2)[:, :step, :]
            probs.append(p.cpu().numpy())
    probs = np.concatenate(probs) if probs else np.zeros((0, 4), np.float32)
    probs = probs.reshape(-1, probs.shape[-1])
    if len(probs) < n:                       # tail epochs not covered by a full window
        tail = n - len(probs)
        tw = feats[max(0, n - win_len):n]
        if len(tw) < win_len:
            tw = np.concatenate(
                [np.zeros((win_len - len(tw),) + feats.shape[1:], np.float32), tw])
        xb = torch.from_numpy(tw[np.newaxis].astype(np.float32)).to(device)
        with torch.no_grad():
            p = torch.softmax(model(xb), dim=2)[0, -tail:, :]
        probs = np.concatenate([probs, p.cpu().numpy()])
    return probs[:n]


def _avg_starts(n, win_len, step):
    """Window starts used by the overlap-averaging variants (tail included)."""
    starts = list(range(0, max(n - win_len + 1, 1), step))
    if n >= win_len and (not starts or starts[-1] != n - win_len):
        starts.append(n - win_len)
    return starts


def _prob_avg(model, feats, win_len, step, device, batch_size=32):
    """Average the softmax probabilities of every window covering each epoch."""
    import torch

    n = len(feats)
    if n == 0:
        return np.zeros((0, 4), np.float32)
    starts = _avg_starts(n, win_len, step)
    if n < win_len:                          # pad by repeating the last epoch
        pad = win_len - n
        feats = np.concatenate([feats, np.repeat(feats[-1:], pad, axis=0)], axis=0)
        starts = [0]
    prob_sum = np.zeros((n, 4), np.float64)
    counts = np.zeros(n, np.float64)
    model.eval()
    with torch.no_grad():
        for i in range(0, len(starts), batch_size):
            chunk = starts[i:i + batch_size]
            xb = torch.from_numpy(
                np.stack([feats[s:s + win_len] for s in chunk]).astype(np.float32)
            ).to(device)
            p = torch.softmax(model(xb), dim=2).cpu().numpy()
            for b, s in enumerate(chunk):
                idx = np.arange(s, min(s + win_len, n))
                if len(idx) == 0:
                    break
                prob_sum[idx] += p[b, :len(idx)]
                counts[idx] += 1.0
    counts[counts == 0] = 1.0
    return (prob_sum / counts[:, None]).astype(np.float32)


def predict_probs(model, feats, win_len=WIN_LEN, step=STEP, device="cuda",
                  agg="tile", batch_size=256):
    """Per-epoch class probabilities ``[n_epochs, n_classes]`` for one recording.

    ``feats`` is ``[n, 5, 130]`` (or ``[n, 650]``).  ``agg`` selects the window
    aggregation: production tiling, averaged logits, or averaged probabilities.
    """
    feats = np.asarray(feats, dtype=np.float32)
    if feats.ndim == 2:
        feats = feats.reshape(len(feats), 5, 130)
    if agg == "tile":
        return _tile_probs(model, feats, win_len, step, device, batch_size)
    if agg == "logit_avg":
        logits = sliding_window_logits_average(
            model, feats, win_len, step, device, batch_size=min(batch_size, 32))
        z = logits.astype(np.float64)
        z -= z.max(axis=1, keepdims=True)
        p = np.exp(z)
        return (p / p.sum(axis=1, keepdims=True)).astype(np.float32)
    if agg == "prob_avg":
        return _prob_avg(model, feats, win_len, step, device,
                         batch_size=min(batch_size, 32))
    raise ValueError(f"unknown aggregation {agg!r}")


# ---------------------------------------------------------------- decoding

def decode(probs, cfg=None, artifact_mask=None):
    """Decode per-epoch probabilities into 0-based stage labels.

    Mirrors the production order: (optional class bias) -> Viterbi -> short-bout
    merge -> artifact override -> optional re-merge.  With ``cfg=None`` this is
    exactly ``filter_short_bouts(viterbi_smooth(probs) + 1, SHORT_BOUT_MIN) - 1``.
    """
    cfg = merged_config(cfg)
    p = np.asarray(probs)
    if p.ndim != 2:
        raise ValueError(f"probs must be [n, n_classes], got {p.shape}")
    n_classes = p.shape[1]

    bias = cfg.get("bias")
    if bias is not None:
        bias = np.asarray(bias, dtype=np.float64)[:n_classes]
        logp = np.log(p.astype(np.float64) + 1e-10) + bias
        logp -= logp.max(axis=1, keepdims=True)
        p = np.exp(logp)
        p /= p.sum(axis=1, keepdims=True)

    trans = cfg.get("transition")
    if trans is not None:
        trans = np.asarray(trans, dtype=np.float64)
        if trans.shape != (n_classes, n_classes):
            raise ValueError(f"transition {trans.shape} vs probs {p.shape}")
    else:
        trans = None

    smoother = cfg.get("smoother", "viterbi")
    if smoother == "viterbi":
        pred = viterbi_smooth(p, trans)
    elif smoother == "median":
        pred = postprocess_hypnogram(np.log(p.astype(np.float64) + 1e-10),
                                     median_kernel=int(cfg.get("median_kernel", 5)))
    elif smoother == "viterbi_median":
        pred = viterbi_smooth(p, trans)
        k = int(cfg.get("median_kernel", 5))
        pred = median_filter(pred, size=k if k % 2 else k + 1)
    else:
        raise ValueError(f"unknown smoother {smoother!r}")

    mins = cfg.get("min_bout")
    if mins is None:
        mins = SHORT_BOUT_MIN
    else:
        mins = {int(k): int(v) for k, v in mins.items()}
    pred = filter_short_bouts(pred + 1, mins) - 1

    if (artifact_mask is not None and n_classes >= 4
            and cfg.get("artifact", "override") == "override"):
        m = min(len(artifact_mask), len(pred))
        pred = pred.copy()
        pred[:m][np.asarray(artifact_mask[:m], dtype=bool)] = 3
        if cfg.get("artifact_merge"):
            pred = filter_short_bouts(pred + 1, mins) - 1

    return pred.astype(np.int64)


# ------------------------------------------------------------------ self-test

def _self_test():
    rng = np.random.default_rng(0)
    p4 = rng.dirichlet(np.ones(4) * 0.7, size=600).astype(np.float32)

    legacy_ref = filter_short_bouts(viterbi_smooth(p4) + 1, SHORT_BOUT_MIN) - 1
    got = decode(p4)
    print("legacy decode identical:", np.array_equal(got, legacy_ref))

    # A matrix equal to the upstream one must reproduce the default Viterbi.
    rest = np.array([[100, 20, 1, 8],
                     [10, 100, 10, 3],
                     [20, 5, 100, 3],
                     [10, 5, 5, 30]], dtype=np.float64)
    rest /= rest.sum(axis=1, keepdims=True)
    got2 = decode(p4, {"transition": rest})
    print("explicit REST matrix identical:",
          np.array_equal(got2, decode(p4)))

    p3 = rng.dirichlet(np.ones(3) * 0.7, size=400).astype(np.float32)
    ref3 = filter_short_bouts(viterbi_smooth(p3) + 1, {1: 1, 2: 3, 3: 3}) - 1
    got3 = decode(p3, {"min_bout": {1: 1, 2: 3, 3: 3}})
    print("3-class decode identical:", np.array_equal(got3, ref3))

    art = np.zeros(len(p4), bool)
    art[10:14] = True
    out = decode(p4, artifact_mask=art)
    print("artifact override:", bool(np.all(out[10:14] == 3)),
          "| length preserved:", len(out) == len(p4))

    assert np.array_equal(got, legacy_ref)
    assert np.array_equal(got2, decode(p4))
    assert np.array_equal(got3, ref3)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        _self_test()
    else:
        ap.print_help()