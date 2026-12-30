# -*- coding: utf-8 -*-
"""Channel quality metrics (runbook section 2.1) for the quick-check GUI.

Two stages:

* **before staging** — label-free metrics from the raw 1 kHz signals:
  median HF fraction (120-200 Hz), 50 Hz leakage, artifact fraction
  (>6 MAD from the median), median RMS and same-kind cross-correlation.
  The GUI uses these for a *provisional* EEG/EMG recommendation.
* **after a REST run** — the label-dependent metrics from the runbook:
  delta NREM/Wake power ratio, EMG Wake/NREM RMS ratio and its ROC-AUC
  (rank-based, no sklearn), computed for **all** channels so the user can
  compare the pair they picked against the alternative.

All band powers are per 4 s epoch, computed with ``scipy.signal.welch``
(``nperseg=2 s``) on the raw cache — same convention as the runbook snippet.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import signal

EPOCH = 4.0
FS = 1000
BANDS = {"delta": (1.0, 4.0), "hf": (120.0, 200.0),
         "line": (49.0, 51.0), "line_band": (40.0, 60.0)}
ARTIFACT_K = 6.0


# ---------------------------------------------------------------- core metrics
def epoch_bands(npy_path, fs=FS, epoch=EPOCH, chunk=512, log=None, cancel=None,
                bands=None):
    """Band powers / RMS per 4 s epoch from a 1 kHz cache (memmap, chunked).

    ``bands`` defaults to the module-level ``BANDS`` (runbook 2.1); callers
    that need different bands (e.g. mouse theta 6-9 Hz / spindle sigma
    10-15 Hz) pass their own dict.  Keys are preserved, and ``total``/``rms``
    are always appended.
    """
    x = np.load(npy_path, mmap_mode="r")
    return epoch_bands_array(x, fs=fs, epoch=epoch, chunk=chunk, log=log,
                             cancel=cancel, bands=bands)


def epoch_bands_array(x, fs=FS, epoch=EPOCH, chunk=512, log=None, cancel=None,
                      bands=None):
    """Same as :func:`epoch_bands` but for an in-memory / memmap array."""
    bands = BANDS if bands is None else bands
    n_epochs = len(x) // int(epoch * fs)
    out = {k: np.empty(n_epochs, np.float32) for k in bands}
    out["total"] = np.empty(n_epochs, np.float32)
    out["rms"] = np.empty(n_epochs, np.float32)
    per = int(epoch * fs)
    for i0 in range(0, n_epochs, chunk):
        if cancel is not None and cancel.is_set():
            raise RuntimeError("cancelled")
        i1 = min(n_epochs, i0 + chunk)
        ep = np.asarray(x[i0 * per:i1 * per], dtype=np.float64).reshape(i1 - i0, per)
        fr, P = signal.welch(ep, fs=fs, nperseg=2 * fs, axis=1)
        for k, (lo, hi) in bands.items():
            out[k][i0:i1] = P[:, (fr >= lo) & (fr <= hi)].sum(1)
        out["total"][i0:i1] = P.sum(1)
        out["rms"][i0:i1] = np.sqrt((ep ** 2).mean(1))
        if log is not None:
            log(f"    epochs {i1}/{n_epochs}")
    return out


def artifact_fraction(npy_path, k=ARTIFACT_K, max_samples=1_000_000):
    """Fraction of samples farther than k*1.4826*MAD from the median.

    Estimated on a stratified subsample (every N-th sample) so an 11 h channel
    costs a few seconds; MAD is a robust scale, so the estimate is stable.
    """
    x = np.load(npy_path, mmap_mode="r")
    step = max(1, len(x) // max_samples)
    s = np.asarray(x[::step], dtype=np.float64)
    med = np.median(s)
    mad = np.median(np.abs(s - med))
    if mad == 0:
        return 0.0
    return float((np.abs(s - med) > k * 1.4826 * mad).mean())


def cross_correlation(a_path, b_path, chunk=1_000_000):
    """Pearson r of two raw 1 kHz channels (full band, streaming sums).

    Full-band raw correlation is the definition that matches the runbook
    ("Pearson r of the two raw channels"). Note: the runbook's recorded
    ``r=+0.11`` for the 7034 EMG pair is *not* reproducible from any raw
    Pearson variant we tested (full band, anti-aliased 33 Hz, 1 Hz RMS
    envelope); the measured value here is +0.27. Treat the value as a
    snapshot, not as documentation of the 7034 channels. Naive
    ``x[::30]`` slicing is avoided because it aliases EMG band power into
    the low frequencies and changes the result.
    """
    xa, xb = np.load(a_path, mmap_mode="r"), np.load(b_path, mmap_mode="r")
    n = min(len(xa), len(xb))
    if n < 100:
        return float("nan")
    s = dict(x=0.0, y=0.0, x2=0.0, y2=0.0, xy=0.0)
    for i in range(0, n, chunk):
        x = np.asarray(xa[i:i + chunk], np.float64)
        y = np.asarray(xb[i:i + chunk], np.float64)
        s["x"] += x.sum()
        s["y"] += y.sum()
        s["x2"] += (x * x).sum()
        s["y2"] += (y * y).sum()
        s["xy"] += (x * y).sum()
    cov = s["xy"] - s["x"] * s["y"] / n
    vx = s["x2"] - s["x"] ** 2 / n
    vy = s["y2"] - s["y"] ** 2 / n
    if vx <= 0 or vy <= 0:
        return float("nan")
    return float(cov / np.sqrt(vx * vy))


def summarize(bands, art_frac):
    """Label-free summary shown in the metrics table."""
    hf_pct = float(100 * np.median(bands["hf"] / np.maximum(bands["total"], 1e-12)))
    line_pct = float(100 * np.median(bands["line"] / np.maximum(bands["line_band"], 1e-12)))
    delta_frac = float(100 * np.median(bands["delta"] / np.maximum(bands["total"], 1e-12)))
    rms_med = float(np.median(bands["rms"]))
    return {"hf_pct": hf_pct, "line_pct": line_pct, "delta_frac": delta_frac,
            "art_frac": float(art_frac), "rms_median": rms_med,
            "epochs": int(len(bands["rms"]))}


# ----------------------------------------------------------- persisted metrics
def signature(channels):
    return {"fs": FS, "epoch": EPOCH,
            "channels": [{"label": c.label, "src": str(c.path), "size": c.size}
                         for c in channels]}


def compute_metrics(caches, channels, work_dir, log=print, progress=None, cancel=None):
    """Compute (or reuse) per-channel band powers for all detected channels.

    Returns ``(bands_by_label, summary_by_label, pairs)`` where ``pairs`` is
    ``[(label_a, label_b, r)]`` for same-kind channel pairs.
    """
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    npz = work_dir / "metrics.npz"
    meta_f = work_dir / "metrics.json"
    sig = signature(channels)

    if npz.exists() and meta_f.exists():
        try:
            if json.loads(meta_f.read_text(encoding="utf-8")).get("signature") == sig:
                d = np.load(npz)
                bands = {c.label: {k: d[f"{c.label}_{k}"] for k in
                                   ("delta", "hf", "line", "line_band", "total", "rms")}
                         for c in channels}
                summary = {c.label: summarize(bands[c.label],
                                              json.loads(meta_f.read_text(encoding="utf-8"))["art"][c.label])
                           for c in channels}
                log(f"[reuse] metrics {npz}")
                pairs = _pairs_from_cache(meta_f)
                return bands, summary, pairs
        except (OSError, ValueError, KeyError):
            pass

    bands, summary, art = {}, {}, {}
    total = len(channels)
    for i, ch in enumerate(channels):
        if progress is not None:
            progress(i, total, ch)
        log(f"[metrics] {ch.label} band powers ...")
        t0 = time.time()
        bands[ch.label] = epoch_bands(caches[ch.label], log=None, cancel=cancel)
        art[ch.label] = artifact_fraction(caches[ch.label])
        summary[ch.label] = summarize(bands[ch.label], art[ch.label])
        log(f"  {ch.label}: {summary[ch.label]['epochs']} epochs, "
            f"HF {summary[ch.label]['hf_pct']:.2f}%, 50Hz {summary[ch.label]['line_pct']:.1f}%, "
            f"art {100 * summary[ch.label]['art_frac']:.2f}%  ({time.time() - t0:.1f}s)")

    eegs = [c for c in channels if c.kind == "eeg"]
    emgs = [c for c in channels if c.kind == "emg"]
    pairs = []
    for group in (eegs, emgs):
        for a in group:
            for b in group:
                if a.label < b.label:
                    r = cross_correlation(caches[a.label], caches[b.label])
                    pairs.append((a.label, b.label, r))
                    log(f"  cross-corr {a.label}/{b.label}: r={r:+.2f}")

    np.savez_compressed(npz, **{f"{lab}_{k}": v for lab, dd in bands.items()
                                for k, v in dd.items()})
    meta_f.write_text(json.dumps({"signature": sig, "art": art,
                                  "summary": summary,
                                  "pairs": pairs,
                                  "built_at": time.strftime("%Y-%m-%d %H:%M:%S")},
                                 ensure_ascii=False, indent=2), encoding="utf-8")
    if progress is not None:
        progress(total, total, None)
    return bands, summary, pairs


def _pairs_from_cache(meta_f):
    meta = json.loads(Path(meta_f).read_text(encoding="utf-8"))
    return [tuple(p) for p in meta.get("pairs", [])]


# ---------------------------------------------------------------- state metrics
def roc_auc(pos, neg):
    """Rank-based AUC (Mann-Whitney); handles ties by average ranks."""
    a = np.asarray(pos, np.float64)
    b = np.asarray(neg, np.float64)
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    combined = np.concatenate([a, b])
    order = np.argsort(combined, kind="mergesort")
    ranks = np.empty(len(combined), np.float64)
    ranks[order] = np.arange(1, len(combined) + 1)
    # average ranks for ties
    vals = combined[order]
    i = 0
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and vals[j + 1] == vals[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    n_a, n_b = len(a), len(b)
    u = ranks[:n_a].sum() - n_a * (n_a + 1) / 2.0
    return float(u / (n_a * n_b))


def state_metrics(bands_by_label, raw_score, log=print):
    """Label-dependent metrics for **every** channel given a REST score.

    ``raw_score`` is the REST .mat score (1=Wake 2=NREM 3=REM 4=artifact).
    Returns ``{label: {dn_dw, rms_ratio, auc, state_frac}}``.
    """
    score = np.asarray(raw_score, np.int64).ravel()
    out = {}
    for label, b in bands_by_label.items():
        n = min(len(score), len(b["rms"]))
        w = score[:n] == 1
        nr = score[:n] == 2
        frac = {k: float((score[:n] == v).mean()) for k, v in
                (("wake", 1), ("nrem", 2), ("rem", 3), ("artifact", 4))}
        delta, rms = b["delta"][:n], b["rms"][:n]
        dn_dw = float(np.median(delta[nr]) / np.median(delta[w])) if w.any() and nr.any() else float("nan")
        rms_ratio = float(np.median(rms[w]) / np.median(rms[nr])) if w.any() and nr.any() else float("nan")
        auc = roc_auc(rms[w], rms[nr])
        out[label] = {"dn_dw": dn_dw, "rms_ratio": rms_ratio, "auc": auc,
                      "state_frac": frac, "epochs": int(n)}
    if log is not None:
        log("[state] " + ", ".join(f"{k}: δN/δW {v['dn_dw']:.2f}x, W/N RMS {v['rms_ratio']:.2f}x, AUC {v['auc']:.3f}"
                                   for k, v in out.items()))
    return out


# -------------------------------------------------------------- recommendation
def _z(values):
    vals = np.asarray(values, np.float64)
    if len(vals) <= 1:
        return np.zeros_like(vals)
    sd = vals.std()
    return (vals - vals.mean()) / sd if sd > 0 else np.zeros_like(vals)


def recommend(summary, channels, state=None):
    """Provisional (label-free) and final (label-aware) channel recommendation.

    Scores are z-scores *within the same kind* (2 channels -> -0.5/+0.5), so the
    output stays meaningful with one channel per kind (no recommendation then).
    Weights are documented in the README; the GUI shows the raw metrics too.
    """
    eegs = [c.label for c in channels if c.kind == "eeg"]
    emgs = [c.label for c in channels if c.kind == "emg"]
    out = {"eeg": None, "emg": None, "final": state is not None, "detail": {}}

    def pick(labels, score_fn, metric_names):
        if len(labels) < 2:
            if labels:
                return labels[0], {labels[0]: 0.0}, "only one channel"
            return None, {}, "no channel"
        scores = {lab: score_fn(i) for i, lab in enumerate(labels)}
        return max(scores, key=scores.get), scores, "; ".join(
            f"{lab}: " + ", ".join(f"{n} {summary[lab][n]:.3g}" if n in summary[lab] else ""
                                   for n in metric_names)
            for lab in labels)

    eeg_pick, eeg_scores, eeg_reason = pick(
        eegs,
        lambda i: (-_z([summary[l]["hf_pct"] for l in eegs])[i]
                   - _z([summary[l]["line_pct"] for l in eegs])[i]
                   - _z([summary[l]["art_frac"] for l in eegs])[i]
                   + _z([summary[l]["delta_frac"] for l in eegs])[i]),
        ("hf_pct", "line_pct", "delta_frac", "art_frac"))
    emg_pick, emg_scores, emg_reason = pick(
        emgs,
        lambda i: (+_z([summary[l]["hf_pct"] for l in emgs])[i]
                   - _z([summary[l]["line_pct"] for l in emgs])[i]
                   - _z([summary[l]["art_frac"] for l in emgs])[i]),
        ("hf_pct", "line_pct", "art_frac"))
    out["eeg"] = eeg_pick
    out["emg"] = emg_pick
    out["detail"] = {"eeg_scores": eeg_scores, "emg_scores": emg_scores,
                     "eeg_reason": eeg_reason, "emg_reason": emg_reason}

    if state is not None:
        def final_eeg(i):
            base = (-_z([summary[l]["hf_pct"] for l in eegs])[i]
                    - _z([summary[l]["line_pct"] for l in eegs])[i]
                    - _z([summary[l]["art_frac"] for l in eegs])[i]
                    + _z([summary[l]["delta_frac"] for l in eegs])[i])
            dn = [state[l]["dn_dw"] for l in eegs]
            return base + _z(dn)[i]

        def final_emg(i):
            base = (+_z([summary[l]["hf_pct"] for l in emgs])[i]
                    - _z([summary[l]["line_pct"] for l in emgs])[i]
                    - _z([summary[l]["art_frac"] for l in emgs])[i])
            return base + _z([state[l]["rms_ratio"] for l in emgs])[i] + _z([state[l]["auc"] for l in emgs])[i]

        eeg2, es, _ = pick(eegs, final_eeg, ("dn_dw", "auc"))
        emg2, ms, _ = pick(emgs, final_emg, ("rms_ratio", "auc"))
        out["eeg_final"] = eeg2
        out["emg_final"] = emg2
        out["detail"]["eeg_scores_final"] = es
        out["detail"]["emg_scores_final"] = ms
    return out


# ------------------------------------------------------------------ CLI / test
def _load_raw_score(mat_path):
    from scipy.io import loadmat
    return loadmat(str(mat_path))["score"].ravel().astype(int)


EXPECTED_7034 = {   # documented in build_notebook.py comments / running_the_pipeline.md
    "EEG1": {"dn_dw": 2.45, "hf_pct": 0.34},
    "EEG2": {"dn_dw": 2.29, "hf_pct": 0.46},
    "EMG2": {"rms_ratio": 2.55},
    "EMG1": {"rms_ratio": 1.19},
}
# Snapshot of our own full-band Pearson definition (see cross_correlation docstring):
EXPECTED_7034_CORR = {("EEG1", "EEG2"): 0.62, ("EMG1", "EMG2"): 0.27}


def self_test(rec_dir, mat_path, tol=0.05, work_root=None):
    """Regression test against the documented 7034 section-2.1 numbers."""
    from gui import cache

    rec_dir = Path(rec_dir)
    channels = cache.detect_channels(rec_dir)
    if not channels:
        print("FAIL: no amp-A-00*.dat channels found")
        return 1
    work = Path(work_root or cache.work_dir_for(rec_dir))
    caches = cache.ensure_cache(channels, work, log=print)
    bands, summary, pairs = compute_metrics(caches, channels, work, log=print)
    state = state_metrics(bands, _load_raw_score(mat_path))

    print("\nchannel  HF%   50Hz%   art%   δ%    δN/δW  W/N RMS  AUC")
    for c in channels:
        s, st = summary[c.label], state[c.label]
        print(f"{c.label:6s} {s['hf_pct']:6.2f} {s['line_pct']:6.1f} {100 * s['art_frac']:6.2f} "
              f"{s['delta_frac']:5.1f} {st['dn_dw']:6.2f} {st['rms_ratio']:7.2f} {st['auc']:5.3f}")
    print("cross-corr:", ", ".join(f"{a}/{b} r={r:+.2f}" for a, b, r in pairs))

    bad = 0
    for label, exp in EXPECTED_7034.items():
        if label not in summary:
            print(f"SKIP {label}: not present")
            continue
        for key, want in exp.items():
            got = state[label][key] if key in ("dn_dw", "rms_ratio") else summary[label][key]
            ok = abs(got - want) <= abs(want) * tol
            print(f"{'PASS' if ok else 'FAIL'} {label} {key}: got {got:.3f} want {want:.3f} (±{100 * tol:.0f}%)")
            bad += 0 if ok else 1
    emg_corr = [(a, b, r) for a, b, r in pairs if a.startswith("EMG") and b.startswith("EMG")]
    eeg_corr = [(a, b, r) for a, b, r in pairs if a.startswith("EEG") and b.startswith("EEG")]
    for a, b, r in eeg_corr + emg_corr:
        want = EXPECTED_7034_CORR.get((a, b))
        if want is None:
            print(f"INFO cross-corr {a}/{b} r={r:+.2f} (no snapshot)")
            continue
        ok = abs(r - want) <= 0.03
        print(f"{'PASS' if ok else 'FAIL'} cross-corr {a}/{b}: got {r:+.2f} want {want:+.2f} (snapshot ±0.03)")
        bad += 0 if ok else 1
    print(f"\n{'ALL PASS' if bad == 0 else f'{bad} FAILED'}")
    return 0 if bad == 0 else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rec", default=r"E:\睡眠课题\睡眠结构\7034_261111_095934")
    ap.add_argument("--mat", default=str(Path(__file__).resolve().parents[1] / "results" /
                                         "7034_20261116_200950" / "7034_REST_V2.0.mat"))
    ap.add_argument("--work-root", default=None)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if not args.self_test:
        ap.error("only --self-test is implemented in this CLI")
    return self_test(args.rec, args.mat, work_root=args.work_root)


if __name__ == "__main__":
    sys.exit(main())
