#!/usr/bin/env python3
"""IM-023 f5 for Prithvi-600M: the Prithvi recipe on five-forest-type labels.

Tobias 2026-12-02: Prithvi-600M is trained on f5 labels as TESSERA was
(im023_retrain_f5.py), with a 28-class Prithvi control beside it, on the
H100s of the cluster ``ice``. The labels come from
k8s/im023/prithvi600m_f5/distill-f5-job.yaml: a Prithvi-600M r2 head trained
on the five-type truth (``nfi_truth_f5.py``), forwarded over R4's Prithvi
cohort with forest set {1, 2, 3, 4, 28} on the relabelled NMD labels.

    f5       29 classes, /cephfs/distill/prithvi600m_r2_f5   (this file)
    control  28 classes, /cephfs/distill/prithvi600m_r2      (im023_retrain_prithvi600m.py --variant control)

It shares Prithvi main's recipe and class weights: R4's flags plus the
fraction head (im023_retrain_prithvi600m.RECIPE and FRACTION_HEAD), and
``b28_class_stats`` on main's relabel manifest. The plan compares f5 with
the 28-class control trained beside it.

The recipes this file imports are pinned by their jobs; it changes none.
The preflight is im023_retrain_f5's without the TESSERA key check (Prithvi
reads spectral) and naming this backbone's distillation.

    python scripts/im023_retrain_prithvi600m_f5.py --epochs 30 \\
        --checkpoint-dir /cephfs/checkpoints/im023/prithvi600m_f5

A checkpoint directory holding a model or a resume state is refused, because
the trainer would silently continue from it; ``--resume`` continues an
interrupted run of this recipe instead, on the labels and class weights it
started with. The trainer records neither the label directory nor the head
that wrote it, so a run's start writes both to ``RUN_RECORD`` beside the
class weights; a distillation rerun in place changes the head's stamp.

Arguments after ``--`` are appended to the train_unified.py command for the
local CPU smoke; only the Prithvi recipe's ``SMOKE_EXTRAS`` are accepted,
and the jobs pass none.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]
from distill_forest_labels import load_head  # noqa: E402
from im023_retrain import B28_STATS, LABEL_SAMPLE, b28_class_stats, label_max, npz_names  # noqa: E402
from im023_retrain_f5 import CLASSES, F5_FOREST_CLASSES  # noqa: E402
from im023_retrain_prithvi600m import (CHECKPOINT_STATE, FRACTION_HEAD, RECIPE, SMOKE_EXTRAS,  # noqa: E402
                                       resume_problems)
from relabel_barrblandskog import MANIFEST, OLD_CLASS, RULE  # noqa: E402

DISTILL_JOB = "k8s/im023/prithvi600m_f5/distill-f5-job.yaml"
PATHS = {
    "data_dir": "/cephfs/unified_v2_512",
    "frac_dir": "/cephfs/tradslag_fracs",
    "r2_label_dir": "/cephfs/distill/prithvi600m_r2",          # R4's cohort, the reference
    "b28_label_dir": "/cephfs/distill/prithvi600m_r2_b28",     # main's labels, for its class weights
    "f5_label_dir": "/cephfs/distill/prithvi600m_r2_f5",
    "f5_head": "/cephfs/distill/heads/prithvi600m_r2_f5_head.npz",
}
RUN_RECORD = "im023_f5_run.json"


def train_args(epochs: int, checkpoint_dir: str, paths: dict[str, str]) -> list[str]:
    return [*RECIPE, *FRACTION_HEAD,
            "--data-dirs", paths["data_dir"],
            "--frac-dir", paths["frac_dir"],
            "--label-dir", paths["f5_label_dir"],
            "--num-classes", str(CLASSES),
            "--epochs", str(epochs),
            "--checkpoint-dir", checkpoint_dir,
            "--class-stats", str(Path(checkpoint_dir) / B28_STATS)]


def preflight(paths: dict[str, str]) -> list[str]:
    """Refusals that keep the run from training on the wrong or partial inputs."""
    data, fracs, r2, b28, f5, head = (Path(paths[k]) for k in (
        "data_dir", "frac_dir", "r2_label_dir", "b28_label_dir", "f5_label_dir", "f5_head"))
    if not npz_names(data):
        return [f"no tiles in {data}"]
    problems = []
    if not npz_names(fracs):
        problems.append(f"no fraction sidecars in {fracs}")
    if not (r2 / "_GATE_OK").is_file():
        problems.append(f"{r2} has no _GATE_OK: the R4 distillation is not complete")
    if not (f5 / "_GATE_OK").is_file():
        problems.append(f"{f5} has no _GATE_OK: run {DISTILL_JOB} first")
    r2_names, f5_names = npz_names(r2), npz_names(f5)
    if set(f5_names) != set(r2_names):
        problems.append(f"cohort differs from {r2}: {len(f5_names)} in {f5}, {len(r2_names)} in {r2}, "
                        f"missing {sorted(set(r2_names) - set(f5_names))[:5]}, "
                        f"unexpected {sorted(set(f5_names) - set(r2_names))[:5]}")
    if not head.is_file():
        problems.append(f"{head} missing: the labels' head cannot be checked")
    else:
        loaded = load_head(str(head))
        stamp, classes = loaded["head_sha"], sorted(int(c) for c in loaded["classes_"])
        if classes != [0, *F5_FOREST_CLASSES]:
            problems.append(f"{head} has classes {classes}, expected {[0, *F5_FOREST_CLASSES]}")
        foreign = []
        for name in f5_names:                    # a scalar per sidecar: every one is checked
            with np.load(f5 / name, allow_pickle=False) as z:
                if "head_sha" not in z.files or str(z["head_sha"]) != stamp:
                    foreign.append(name)
        if foreign:
            problems.append(f"{len(foreign)} sidecars in {f5} were not written by {head}, e.g. {foreign[:3]}")
    for name in f5_names[:LABEL_SAMPLE]:
        top = label_max(f5 / name)
        if top >= CLASSES:
            problems.append(f"{f5 / name}: label {top} with {CLASSES} classes")
    # main's class weights: b28_class_stats reads the relabel manifest and its NMD labels.
    manifest_path = b28 / MANIFEST
    if not manifest_path.is_file():
        problems.append(f"{manifest_path} missing: main's class weights cannot be derived")
    else:
        manifest = json.loads(manifest_path.read_text())
        if manifest["rule"] != RULE:
            problems.append(f"labels made by rule {manifest['rule']}, expected {RULE}")
        if manifest["class_28_pixels"] == 0:
            problems.append("relabelled NMD labels hold no class 28")
    stats = data / "class_stats.json"
    if not stats.is_file() or "pixel_counts" not in json.loads(stats.read_text()):
        problems.append(f"{stats} has no pixel_counts: class 28's weight cannot be derived")
    return problems


def run_record(paths: dict[str, str]) -> dict[str, str]:
    """The labels a run trains on: their directory and the stamp of the head that wrote them."""
    return {"label_dir": paths["f5_label_dir"], "head_sha": str(load_head(paths["f5_head"])["head_sha"])}


def changed_inputs(checkpoint_dir: Path, run: dict[str, str], derived: dict) -> list[str]:
    """Why the run in ``checkpoint_dir`` did not start on ``run`` and ``derived``; empty when it did."""
    record, stats = checkpoint_dir / RUN_RECORD, checkpoint_dir / B28_STATS
    problems = []
    if not record.is_file():
        problems.append(f"{record} missing: cannot tell which labels {checkpoint_dir} trained on")
    else:
        started = json.loads(record.read_text())
        problems += [f"{checkpoint_dir} started with {key} {started.get(key)}, not {now}"
                     for key, now in run.items() if started.get(key) != now]
    if not stats.is_file():
        problems.append(f"{stats} missing: cannot tell which class weights {checkpoint_dir} trained with")
    elif json.loads(stats.read_text()) != json.loads(json.dumps(derived)):
        problems.append(f"{stats} differs from the class weights derived now: their inputs changed")
    return problems


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    own = argv[:argv.index("--")] if "--" in argv else argv
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--checkpoint-dir", required=True)
    ap.add_argument("--resume", action="store_true",
                    help="continue the interrupted run in --checkpoint-dir from its last_checkpoint.pt")
    for key, default in PATHS.items():
        ap.add_argument(f"--{key.replace('_', '-')}", default=default)
    args = ap.parse_args(own)
    paths = {key: getattr(args, key) for key in PATHS}

    refused = [a for a in extra if a.startswith("-") and a.split("=", 1)[0] not in SMOKE_EXTRAS]
    if refused:
        print(f"REFUSED: {refused} after --; only {', '.join(SMOKE_EXTRAS)} may follow it")
        return 1

    checkpoint_dir = Path(args.checkpoint_dir)
    if args.resume:
        problems = resume_problems(checkpoint_dir, CLASSES, fraction_head=True)
        if problems:
            print("REFUSED --resume:\n  " + "\n  ".join(problems))
            return 1
    else:
        held = [name for name in CHECKPOINT_STATE if (checkpoint_dir / name).exists()]
        if held:
            print(f"REFUSED: {checkpoint_dir} already holds {held}; pass --resume to continue "
                  f"that run, or move it before rerunning")
            return 1
    problems = preflight(paths)
    if problems:
        print("REFUSED:\n  " + "\n  ".join(problems))
        return 1
    derived = b28_class_stats(paths["data_dir"], paths["b28_label_dir"])
    target = checkpoint_dir / B28_STATS
    run = run_record(paths)
    if args.resume:                                # the run continues only as it started
        problems = changed_inputs(checkpoint_dir, run, derived)
        if problems:
            print("REFUSED --resume:\n  " + "\n  ".join(problems))
            return 1
    else:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(derived, indent=2, ensure_ascii=False))
        (checkpoint_dir / RUN_RECORD).write_text(json.dumps(run))
    info = derived["im023_class_28"]
    print(f"class weights: {target}: main's, class 28 = {info['share']:.2%} of class {OLD_CLASS}")
    print("fraction head: on, not in R4")
    if args.resume:
        print(f"resuming from {checkpoint_dir / 'last_checkpoint.pt'}")
    command = [sys.executable, str(ROOT / "scripts" / "train_unified.py"),
               *train_args(args.epochs, args.checkpoint_dir, paths), *extra]
    print("TRAIN:", " ".join(command), flush=True)
    return subprocess.run(command).returncode


if __name__ == "__main__":
    sys.exit(main())
