# -*- coding: utf-8 -*-
"""Register a finished REST quick run into rest_ft's training dataset.

Steps (each one is printed by the GUI before anything is written):

1. copy the run folder into ``dataset/<run_name>/`` (EDFs excluded — the run's
   EDF is copied into ``dataset/sessions/`` in step 2, matching the existing
   dataset layout);
2. copy the run EDF into ``dataset/sessions/<id>/<original edf name>`` and
   verify the copy by md5;
3. back up ``rest_ft/configs/sessions.json`` and append one record
   (``id, animal, edf, mat, hours, category, [pka_csv, nt_csv], note``);
4. run ``src/build_data.py --build --session <id>`` then
   ``--check --session <id>`` so ``data/<id>.npy`` + ``data/<id>_score.npy``
   exist and the session opens in ``annotate_gui.py``.

Refuses to overwrite: an existing id, an existing dataset run folder or an
existing EDF copy. The annotation step stays in the existing GUI.

This module has no Qt import so it can be self-tested headlessly:
``python -m gui.intake --self-test``.
"""
import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = Path("D:/脑电分析/dataset")
REST_FT = Path("D:/脑电分析/rest_ft")
SESSIONS = REST_FT / "configs" / "sessions.json"
PY = Path("D:/anaconda/envs/eegemg/python.exe")
ID_RE = re.compile(r"\d{4}_\d{6}(?:_\d+)?$")
CATEGORIES = ("EEG/EMG only", "PKA", "5HT+PKA", "ACh+PKA", "DA+PKA")
_CATEGORY_DIRS = {
    "睡眠结构": "EEG/EMG only",
    "单PKA": "PKA",
    "5HT+PKA": "5HT+PKA",
    "ACh+PKA": "ACh+PKA",
    "DA+PKA": "DA+PKA",
}
RECORD_KEYS = ("id", "animal", "edf", "mat", "hours", "category",
               "pka_csv", "nt_csv", "note", "train")


@dataclass
class IntakeRequest:
    id: str
    animal: str
    hours: float
    run_dir: Path
    edf_src: Path
    mat_src: Path
    note: str = ""
    train: bool = True
    pka_csv: Path | None = None
    nt_csv: Path | None = None
    category: str = ""


def normalize_category(value):
    """Return the canonical category spelling, or the stripped input if unknown."""
    text = (value or "").strip()
    if not text:
        return ""
    for category in CATEGORIES:
        if category.casefold() == text.casefold():
            return category
    return text


def category_from_path(rec_dir):
    """Infer the experiment category from the raw recording directory.

    The lab tree uses ``睡眠结构`` and
    ``神经递质/EEG EMG+PKA/<单PKA|5HT+PKA|ACh+PKA|DA+PKA>``. Returns "" when no
    known component is present, so the caller can keep a default or let the
    user choose manually.
    """
    if not rec_dir:
        return ""
    for part in reversed(Path(rec_dir).parts):
        name = part.strip()
        if name in _CATEGORY_DIRS:
            return _CATEGORY_DIRS[name]
        folded = name.casefold()
        for key, value in _CATEGORY_DIRS.items():
            if key.casefold() == folded:
                return value
    return ""


def suggest_id(rec_dir, start=None):
    """Default session id ``<animal>_<YYMMDD>`` and animal from the folder name."""
    name = Path(rec_dir).name
    m = re.match(r"(\d{4})_(\d{6})_(\d{6})", name)
    if m:
        return f"{m.group(1)}_{m.group(2)}", m.group(1)
    if start is not None:
        return f"{name.split('_')[0]}_{start:%y%m%d}", name.split("_")[0]
    return name.split("_")[0] + "_", name.split("_")[0]


def md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def load_config(path=SESSIONS):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _rel_to_run(csv, run_dir):
    """Path of a run artifact relative to its run dir, or None if outside."""
    try:
        return Path(csv).resolve().relative_to(Path(run_dir).resolve())
    except ValueError:
        return None


def validate(req, dataset_root=DATASET, sessions_path=SESSIONS):
    """Return a list of blocking problems (empty means the plan is executable)."""
    problems = []
    if not ID_RE.match(req.id):
        problems.append(f"id '{req.id}' must look like <animal>_<YYMMDD> (e.g. 7040_261114)")
    if req.animal and not req.id.startswith(req.animal + "_"):
        problems.append(f"id '{req.id}' does not start with animal '{req.animal}_'")
    if not (req.hours > 0):
        problems.append("hours must be positive")
    category = normalize_category(req.category)
    if category and category not in CATEGORIES:
        problems.append(f"category '{category}' must be one of: {', '.join(CATEGORIES)}")
    for label, p in (("run dir", req.run_dir), ("EDF", req.edf_src), ("REST mat", req.mat_src)):
        if not Path(p).exists():
            problems.append(f"{label} not found: {p}")
    if not str(req.mat_src).endswith("_REST_V2.0.mat"):
        problems.append(f"mat is not a REST output (*_REST_V2.0.mat): {req.mat_src}")
    if Path(req.edf_src).suffix.lower() != ".edf":
        problems.append(f"edf source is not an .edf: {req.edf_src}")
    for label, csv in (("pka_csv", req.pka_csv), ("nt_csv", req.nt_csv)):
        if not csv:
            continue
        p = Path(csv)
        if not p.exists():
            problems.append(f"{label} not found: {p}")
            continue
        if p.suffix.lower() != ".csv":
            problems.append(f"{label} is not a .csv: {p}")
        rel = _rel_to_run(p, req.run_dir)
        if rel is None:
            problems.append(f"{label} is outside the run dir (it would not be copied): {p}")
        elif not (Path(req.run_dir) / rel).exists():
            problems.append(f"{label} is missing from the run dir: {p}")

    try:
        cfg = load_config(sessions_path)
    except (OSError, ValueError) as exc:
        problems.append(f"cannot read {sessions_path}: {exc}")
        cfg = {"sessions": []}
    if any(s.get("id") == req.id for s in cfg.get("sessions", [])):
        problems.append(f"id '{req.id}' already exists in {sessions_path}")

    dataset_root = Path(dataset_root)
    run_dst = dataset_root / Path(req.run_dir).name
    if run_dst.exists():
        problems.append(f"dataset run folder already exists: {run_dst}")
    edf_dst = dataset_root / "sessions" / req.id / Path(req.edf_src).name
    if edf_dst.exists():
        problems.append(f"dataset EDF copy already exists: {edf_dst}")

    # Leftovers from an earlier (partial) registration of the same id: features
    # or an annotation without a config record. Refuse rather than mix them.
    rest_ft_root = Path(sessions_path).resolve().parents[1]
    for leftover in (rest_ft_root / "data" / f"{req.id}.npy",
                     rest_ft_root / "data" / f"{req.id}_score.npy",
                     rest_ft_root / "annotations" / f"{req.id}_manual.npz"):
        if leftover.exists():
            problems.append(f"leftover artifact for '{req.id}' exists: {leftover} "
                            f"(resolve it before registering)")
    return problems


def plan(req, dataset_root=DATASET, sessions_path=SESSIONS):
    """Human-readable action list + the parsed config record."""
    dataset_root = Path(dataset_root)
    run_dst = dataset_root / Path(req.run_dir).name
    edf_dst = dataset_root / "sessions" / req.id / Path(req.edf_src).name
    mat_dst = run_dst / Path(req.mat_src).name
    record = {"id": req.id, "animal": req.animal,
              "edf": str(edf_dst).replace("\\", "/"),
              "mat": str(mat_dst).replace("\\", "/"),
              "hours": round(float(req.hours), 2)}
    category = normalize_category(req.category)
    if category:
        record["category"] = category
    if req.pka_csv:
        rel = _rel_to_run(req.pka_csv, req.run_dir) or Path(req.pka_csv).name
        record["pka_csv"] = str(run_dst / rel).replace("\\", "/")
    if req.nt_csv:
        rel = _rel_to_run(req.nt_csv, req.run_dir) or Path(req.nt_csv).name
        record["nt_csv"] = str(run_dst / rel).replace("\\", "/")
    if req.note:
        record["note"] = req.note
    if not req.train:
        record["train"] = False
    actions = [
        {"action": "copy_run", "src": str(req.run_dir), "dst": str(run_dst),
         "desc": f"Copy run folder into dataset (excluding .edf): {run_dst}"},
        {"action": "copy_edf", "src": str(req.edf_src), "dst": str(edf_dst),
         "desc": f"Copy EDF into sessions and verify md5: {edf_dst}"},
        {"action": "write_config", "src": str(sessions_path), "dst": str(sessions_path),
         "desc": f"Back up and append a sessions.json record (id={req.id})"},
        {"action": "build_features", "src": None, "dst": None,
         "desc": f"build_data.py --build --session {req.id}"},
        {"action": "check", "src": None, "dst": None,
         "desc": f"build_data.py --check --session {req.id}"},
    ]
    if req.pka_csv or req.nt_csv:
        attached = ", ".join(str(v) for v in (req.pka_csv, req.nt_csv) if v)
        actions.insert(3, {"action": "attach_csvs", "src": attached, "dst": None,
                           "desc": f"Write pka_csv/nt_csv into sessions.json: {attached}"})
    return actions, record


def _run_build(rest_ft_root, flag, sid, log):
    cmd = [str(PY), "-I", "src/build_data.py", flag, "--session", sid]
    log(f"$ {' '.join(cmd)}  (cwd={rest_ft_root})")
    proc = subprocess.run(cmd, cwd=str(rest_ft_root), capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    for line in (proc.stdout or "").splitlines():
        log("  " + line)
    if proc.returncode != 0:
        tail = (proc.stderr or "").strip().splitlines()[-8:]
        raise RuntimeError(f"{flag} failed (exit {proc.returncode}): " + " | ".join(tail))


def apply(req, dataset_root=DATASET, rest_ft_root=REST_FT, sessions_path=None,
          dry_run=False, build=True, log=print):
    """Execute (or dry-run) the intake. Returns a report dict."""
    sessions_path = Path(sessions_path or (Path(rest_ft_root) / "configs" / "sessions.json"))
    problems = validate(req, dataset_root, sessions_path)
    actions, record = plan(req, dataset_root, sessions_path)
    report = {"ok": False, "problems": problems, "actions": actions, "record": record,
              "built": False, "dry_run": bool(dry_run)}
    if problems:
        for p in problems:
            log(f"[refuse] {p}")
        return report
    if dry_run:
        log("[dry-run] Will perform the following actions (nothing written):")
        for i, a in enumerate(actions, 1):
            log(f"  {i}. {a['desc']}")
        log("[dry-run] record: " + json.dumps(record, ensure_ascii=False))
        report["ok"] = True
        return report

    run_dst = Path(dataset_root) / Path(req.run_dir).name
    edf_dst = Path(dataset_root) / "sessions" / req.id / Path(req.edf_src).name

    log(f"[1/5] copy run dir -> {run_dst}")
    shutil.copytree(Path(req.run_dir), run_dst,
                    ignore=shutil.ignore_patterns("*.edf"))
    log(f"[2/5] copy EDF -> {edf_dst}")
    edf_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(req.edf_src, edf_dst)
    if md5(req.edf_src) != md5(edf_dst):
        raise RuntimeError(f"EDF md5 mismatch after copy: {edf_dst}")

    log(f"[3/5] append sessions.json record for {req.id}")
    cfg = load_config(sessions_path)
    backup = Path(str(sessions_path) + time.strftime(".bak-%Y%m%d_%H%M%S"))
    shutil.copy2(sessions_path, backup)
    log(f"  backup: {backup}")
    cfg.setdefault("sessions", []).append(record)
    Path(sessions_path).write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")

    try:
        if build:
            log("[4/5] build features")
            _run_build(rest_ft_root, "--build", req.id, log)
            log("[5/5] check")
            _run_build(rest_ft_root, "--check", req.id, log)
            data = Path(rest_ft_root) / "data"
            for f in (data / f"{req.id}.npy", data / f"{req.id}_score.npy"):
                if not f.exists():
                    raise RuntimeError(f"build_data did not produce {f}")
            report["built"] = True
        else:
            log("[4/5] build skipped (build=False)")
            log("[5/5] check skipped (build=False)")
    except Exception:
        # Leave the dataset exactly as it was: we created these paths ourselves
        # (validate refused pre-existing ones), so removing them is safe.
        log("[rollback] feature build failed; restoring sessions.json and removing this copy")
        shutil.copy2(backup, sessions_path)
        shutil.rmtree(run_dst, ignore_errors=True)
        if edf_dst.exists():
            edf_dst.unlink()
        try:
            edf_dst.parent.rmdir()
        except OSError:
            pass
        raise

    report.update(ok=True, run_dst=str(run_dst), edf_dst=str(edf_dst),
                  sessions_backup=str(backup))
    log(f"[done] {req.id} registered -> {Path(rest_ft_root) / 'annotations' / (req.id + '_manual.npz')} "
        f"is the file annotate_gui.py will create")
    return report


def annotation_cmd(rest_ft_root, sid, scorer="", screen_seconds=600):
    cmd = [str(PY), "-I", str(Path(rest_ft_root) / "src" / "annotate_gui.py"),
           "--session", sid]
    if scorer:
        cmd += ["--scorer", scorer]
    cmd += ["--screen-seconds", str(screen_seconds)]
    return cmd


def self_test(log=print):
    """Headless test of the copy/register/refuse logic in a temp sandbox."""
    from scipy.io import savemat
    import numpy as np

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        dataset, rest_ft = td / "dataset", td / "rest_ft"
        (rest_ft / "configs").mkdir(parents=True)
        (rest_ft / "configs" / "sessions.json").write_text(
            json.dumps({"comment": "test", "sessions": [
                {"id": "7000_261018", "animal": "7000", "edf": "x.edf",
                 "mat": "x.mat", "hours": 1.0}]}, indent=2), encoding="utf-8")
        run = td / "run" / "7040_261114_100000"
        run.mkdir(parents=True)
        (run / "7040.edf").write_bytes(b"fake edf bytes")
        savemat(run / "7040_REST_V2.0.mat", {"score": np.array([[1, 2, 3, 4]], np.int64)})
        (run / "pka_20260101_000000").mkdir()
        (run / "pka_20260101_000000" / "pka_mpet_PKA.csv").write_text(
            "time_s,mpet_ns\n0,1.0\n", encoding="utf-8")

        assert normalize_category("5ht+pka") == "5HT+PKA"
        assert category_from_path(r"E:\睡眠课题\睡眠结构\7034_261111_095934") == "EEG/EMG only"
        assert category_from_path(
            r"E:\睡眠课题\神经递质\EEG EMG+PKA\单PKA\Animal7000\7000_261018_112936") == "PKA"
        assert category_from_path(
            r"E:\睡眠课题\神经递质\EEG EMG+PKA\5HT+PKA\Animal7037\7037_261124_152923") == "5HT+PKA"
        assert category_from_path(
            r"E:\睡眠课题\神经递质\EEG EMG+PKA\ACh+PKA\Animal7040\7040_261121_093353") == "ACh+PKA"
        assert category_from_path(
            r"E:\睡眠课题\神经递质\EEG EMG+PKA\DA+PKA\Animal7005\7005_261106_085712") == "DA+PKA"
        assert category_from_path(r"D:\code\脑电分析singlechannel\eeg-emg\edf\rest") == ""

        bad = IntakeRequest(id="7041_261114", animal="7041", hours=1.0, run_dir=run,
                            edf_src=run / "7040.edf", mat_src=run / "7040_REST_V2.0.mat",
                            category="bogus")
        assert any("category" in p for p in validate(
            bad, dataset_root=dataset, sessions_path=rest_ft / "configs" / "sessions.json"))

        req = IntakeRequest(id="7040_261114", animal="7040", hours=7.7, run_dir=run,
                            edf_src=run / "7040.edf", mat_src=run / "7040_REST_V2.0.mat",
                            note="self-test", category="5HT+PKA",
                            pka_csv=run / "pka_20260101_000000" / "pka_mpet_PKA.csv")
        rep = apply(req, dataset_root=dataset, rest_ft_root=rest_ft, build=False, log=log)
        assert rep["ok"], rep["problems"]
        sess = json.loads((rest_ft / "configs" / "sessions.json").read_text(encoding="utf-8"))
        rec = sess["sessions"][-1]
        assert rec["id"] == "7040_261114" and rec["mat"].endswith("7040_REST_V2.0.mat"), rec
        assert rec["category"] == "5HT+PKA", rec
        assert rec["pka_csv"].endswith("7040_261114_100000/pka_20260101_000000/pka_mpet_PKA.csv"), rec["pka_csv"]
        assert (dataset / "7040_261114_100000" / "pka_20260101_000000" / "pka_mpet_PKA.csv").exists()
        assert (dataset / "7040_261114_100000" / "7040_REST_V2.0.mat").exists()
        assert not (dataset / "7040_261114_100000" / "7040.edf").exists(), "EDF must be excluded"
        assert (dataset / "sessions" / "7040_261114" / "7040.edf").exists()
        assert md5(run / "7040.edf") == md5(dataset / "sessions" / "7040_261114" / "7040.edf")

        before = (rest_ft / "configs" / "sessions.json").read_text(encoding="utf-8")
        rep2 = apply(req, dataset_root=dataset, rest_ft_root=rest_ft, build=False, log=lambda *_: None)
        assert not rep2["ok"] and rep2["problems"], "duplicate id must be refused"
        assert (rest_ft / "configs" / "sessions.json").read_text(encoding="utf-8") == before
        log("PASS intake: copy, md5, category, config append, .edf exclusion, duplicate refusal")

        # Rollback: a build failure must restore the config and remove our copies.
        shutil.rmtree(dataset / "7040_261114_100000")
        shutil.rmtree(dataset / "sessions" / "7040_261114")
        (rest_ft / "configs" / "sessions.json").write_text(before, encoding="utf-8")
        old_py = globals()["PY"]
        globals()["PY"] = Path("Z:/does_not_exist/python.exe")
        try:
            apply(req, dataset_root=dataset, rest_ft_root=rest_ft, build=True, log=lambda *_: None)
            raise AssertionError("build with a missing interpreter should fail")
        except Exception:  # noqa: BLE001 - expected
            pass
        finally:
            globals()["PY"] = old_py
        assert (rest_ft / "configs" / "sessions.json").read_text(encoding="utf-8") == before
        assert not (dataset / "7040_261114_100000").exists()
        assert not (dataset / "sessions" / "7040_261114" / "7040.edf").exists()
        log("PASS intake: build failure rolls back config and dataset copies")
    log("ALL PASS")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if not args.self_test:
        ap.error("only --self-test is implemented in this CLI")
    return self_test()


if __name__ == "__main__":
    sys.exit(main())
