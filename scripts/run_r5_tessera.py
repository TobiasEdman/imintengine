#!/usr/bin/env python3
"""Train the TESSERA R5 student, or evaluate it or the IM-023 control baseline.

R5's baseline is the IM-023 TESSERA control (Tobias, 2026-12-09). R5 trains
with the control's recipe, through the control's own entrypoint: the
``train_unified.py`` arguments that ``scripts/im023_retrain.py --variant
control`` builds, with only ``--label-dir`` and ``--checkpoint-dir`` changed.
R5's label directory is also its cohort filter: the loader reads the data
root's split files and drops every tile without a sidecar there, as the
control's loader did with R4's labels. The resolved TrainingConfig is then
compared field by field with the control's training log. Both checkpoints go
through one evaluator.

No queue, Kubernetes submission, downloads, or implicit progression between
stages. The production CLI requires the sealed crop runtime and exact artifact hashes.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Sequence

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from scripts import r5_tessera_pilot as pilot
import im023_retrain as retrain

# The control's run (k8s/im023/train-tessera-control-job.yaml).
CONTROL_VARIANT = "control"
CONTROL_EPOCHS = 30
CONTROL_CHECKPOINT_DIR = "/cephfs/checkpoints/im023/tessera_control"
# Fields the student's resolved TrainingConfig may differ from the control's in.
RECIPE_DIFFERENCES = frozenset({"checkpoint_dir"})
# TrainingConfig.__post_init__ lets these override explicit arguments; the
# control ran without them, so R5 refuses to train with any of them set.
IMINT_OVERRIDES = ("IMINT_BATCH_SIZE", "IMINT_NUM_WORKERS", "IMINT_EPOCHS",
                   "IMINT_DEVICE", "IMINT_DATA_DIR")
_COHORT_LINE = re.compile(r"Train: (\d+) tiles, Val: (\d+) tiles")


def declaration_identity() -> dict:
    return pilot.identity(Path(__file__).resolve().parents[1] / "config/r5_tessera_pilot.json")


def student_args(roots: dict, label_dir: Path, checkpoint_dir: Path, *, epochs: int) -> list[str]:
    """The control's train_unified.py arguments with R5's labels and output."""
    paths = {**retrain.PATHS, "data_dir": roots["data_dir"], "frac_dir": roots["frac_dir"],
             "r2_label_dir": str(label_dir)}
    return retrain.train_args(CONTROL_VARIANT, epochs, str(checkpoint_dir), paths)


def resolved_cohort(stdout: str) -> list[tuple[int, int]]:
    """The (train, val) tile counts train_unified.py reported for its datasets."""
    return [(int(train), int(val)) for train, val in _COHORT_LINE.findall(stdout)]


def recipe_differences(student: dict, control: dict) -> list[str]:
    return sorted(key for key in student.keys() | control.keys()
                  if student.get(key, object()) != control.get(key, object()))


def validate_production(bundle: dict, produced: dict, bundle_sha256: str) -> Path:
    """Check the produced label directory; return it."""
    if (produced.get("schema") != pilot.SCHEMA
            or produced.get("bundle_sha256") != bundle_sha256
            or produced.get("state") != "sidecars_produced_not_training_approved"
            or set(produced["training_labels"]) != set(bundle["splits"]["train"])
            or set(produced["validation_labels"]) != set(bundle["splits"]["val"])):
        raise ValueError("crop production does not match the prepared bundle")
    for name, record in produced["validation_labels"].items():
        original = bundle["inventory"][name]["label"]
        if (record["sha256"], record["size"]) != (original["sha256"], original["size"]):
            raise ValueError("validation labels differ from the control's")
    records = {**produced["training_labels"], **produced["validation_labels"]}
    for name, record in records.items():
        if Path(record["path"]).name != f"{name}.npz":
            raise ValueError("label sidecar basename differs from its bound tile")
        if pilot.identity(Path(record["path"])) != record:
            raise ValueError("label sidecar changed after production")
    parents = {str(Path(record["path"]).parent) for record in records.values()}
    if len(parents) != 1:
        raise ValueError("R5 labels must occupy one flat directory")
    return Path(parents.pop())


class _Tee(io.TextIOBase):
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text: str) -> int:
        for stream in self.streams:
            stream.write(text)
        return len(text)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


def _run_train_unified(args: list[str], log_path: Path) -> str:
    """Run train_unified.main() in this process, as the control's subprocess did;
    in-process so peak GPU memory is measurable. Returns its stdout."""
    import train_unified

    overridden = [key for key in IMINT_OVERRIDES if os.environ.get(key)]
    if overridden:
        raise ValueError(f"IMINT_* overrides would change the control's recipe: {overridden}")
    argv = sys.argv
    sys.argv = ["train_unified.py", *args]
    try:
        with log_path.open("w") as log, contextlib.redirect_stdout(_Tee(sys.stdout, log)):
            train_unified.main()
    finally:
        sys.argv = argv
    return log_path.read_text()


def train_arm(bundle: dict, produced: dict, out: Path, *, device: str, probe: bool,
              bundle_sha256: str, runtime: dict, overrides: Sequence[str] = ()) -> dict:
    """Train the R5 student, the only arm that trains.

    ``overrides`` are appended to the arguments (last flag wins) for the local
    CPU test only, as im023_retrain.py's arguments after ``--``. The control's
    own training log decides whether the result is still its recipe.
    """
    import torch

    labels_dir = validate_production(bundle, produced, bundle_sha256)
    if produced.get("runtime") != runtime:
        raise ValueError("producer runtime differs from student runtime")
    control = pilot.baseline_config(pilot.capture(bundle["inputs"]["baseline_training_log"]))
    if out.exists():
        raise FileExistsError("training output already exists; never restart implicitly")
    out.mkdir(parents=True)
    checkpoint_dir = out / "checkpoints"
    args = student_args(bundle["roots"], labels_dir, checkpoint_dir,
                        epochs=1 if probe else CONTROL_EPOCHS)
    if device != "cuda":
        args += ["--device", device]
    args += list(overrides)
    execution = {"schema": pilot.SCHEMA, "arm": pilot.TREATMENT_ARM, "mode": "probe" if probe else "train",
                 "bundle_sha256": bundle_sha256, "runtime": runtime,
                 "production": {"canonical_sha256": pilot.digest(pilot.json_bytes(produced)),
                                "manifest": produced},
                 "train_unified_args": args, "declaration": declaration_identity(),
                 "train_tiles": bundle["splits"]["train"], "val_tiles": bundle["splits"]["val"]}
    (out / "execution.json").write_bytes(pilot.json_bytes(execution))
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    started = time.monotonic()
    stdout = _run_train_unified(args, out / "train_unified.log")
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.monotonic() - started
    log = json.loads((checkpoint_dir / "training_log.json").read_text())
    resolved = resolved_cohort(stdout)
    differences = recipe_differences(log["config"], control)
    report = {**execution, "elapsed_seconds": elapsed, "completed_epochs": len(log["epochs"]),
              "device": device,
              "gpu_name": torch.cuda.get_device_name() if device == "cuda" else None,
              "peak_gpu_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else 0,
              "resolved_cohort": resolved, "recipe_differences": differences,
              "checkpoint": pilot.identity(checkpoint_dir / "best_model.pt"),
              "training_log": pilot.identity(checkpoint_dir / "training_log.json")}
    allowed = RECIPE_DIFFERENCES | ({"epochs"} if probe else set())
    problems = []
    if resolved != [(len(bundle["splits"]["train"]), len(bundle["splits"]["val"]))]:
        problems.append("train_unified resolved a different cohort than the bundle")
    if set(differences) - allowed:
        problems.append(f"R5's recipe diverges from the control's: {sorted(set(differences) - allowed)}")
    if (not log["epochs"] or log.get("status") not in {"completed", "stopped"}
            or not all(np.isfinite(row["train_loss"]) for row in log["epochs"])):
        problems.append("student training did not complete with finite loss")
    report["state"] = ("refused" if problems else
                       "probe_complete" if probe else "training_complete")
    report["problems"] = problems
    # Persist before refusing: the run's artifacts are expensive and stay inspectable.
    (out / "manifest.json").write_bytes(pilot.json_bytes(report))
    if problems:
        raise ValueError("; ".join(problems))
    return report


def _evaluate_checkpoint(bundle: dict, checkpoint: dict, header: dict, out: Path, *,
                         bundle_sha256: str, runtime: dict, device: str) -> dict:
    """The one evaluator for R5 and the control: same points, truth and order,
    same LULC tiles, labels and masks, same runtime. ``header`` names the arm."""
    import torch
    from distill_forest_labels import _load_inference_comparison
    from imint.metrics import compute_miou
    from imint.schema.unified_schema import NUM_CLASSES_BEFORE_BARRBLANDSKOG, UNIFIED_CLASSES

    if out.exists():
        raise FileExistsError("evaluation output exists")
    pilot.capture(checkpoint)
    infcmp = _load_inference_comparison()
    model, _, _, size, config = infcmp.load_model(
        checkpoint["path"], torch.device(device), backbone_name="tessera_v1", img_size=pilot.IMAGE_SIZE,
        expected_checkpoint_sha256=checkpoint["sha256"], expected_checkpoint_size=checkpoint["size"],
        return_checkpoint_config=True,
    )
    if size != pilot.IMAGE_SIZE or config.get("num_classes") != 28:
        raise ValueError("checkpoint grid/vocabulary differs from the pilot")
    holdout = pd.read_parquet(io.BytesIO(pilot.capture(bundle["indices"]["holdout.parquet"])))
    holdout = holdout.sort_values(pilot.KEYS).reset_index(drop=True)
    off = (pilot.TILE_SIZE - pilot.IMAGE_SIZE) // 2
    val_names = set(bundle["splits"]["val"])
    all_names = sorted(val_names | set(holdout.tile_name))
    label_hash, mask_hash = hashlib.sha256(), hashlib.sha256()
    crop_cm, lulc_cm = np.zeros((28, 28), np.int64), np.zeros((28, 28), np.int64)
    point_records = []
    out.mkdir(parents=True)
    for name in all_names:
        entry = bundle["inventory"][name]
        pred = infcmp.run_inference(
            model, entry["tile"]["path"], torch.device(device), img_size=pilot.IMAGE_SIZE,
            aux_channel_names=config["enabled_aux_names"],
            expected_tile_sha256=entry["tile"]["sha256"], expected_tile_size=entry["tile"]["size"],
        )
        if pred.shape != (pilot.IMAGE_SIZE, pilot.IMAGE_SIZE):
            raise ValueError("prediction grid differs from frozen evaluation grid")
        # Cache every expensive inference before subsequent work can fail.
        np.save(out / f"{name}.npy", pred, allow_pickle=False)
        if name in val_names:
            with np.load(io.BytesIO(pilot.capture(entry["label"])), allow_pickle=False) as z:
                target = z["label"][off:-off, off:-off].astype("<i8")
            if target.shape != pred.shape or not np.isin(target, range(28)).all():
                raise ValueError("validation target violates the fixed vocabulary/grid")
            # Same v2 valid-target definition as trainer: background ignored.
            mask = target != 0
            label_hash.update(name.encode() + b"\0" + target.tobytes())
            mask_hash.update(name.encode() + b"\0" + mask.tobytes())
            lulc_cm += compute_miou(pred, target, 28)["confusion_matrix"]
        points = holdout[holdout.tile_name == name]
        for point in points.itertuples(index=False):
            predicted = int(pred[point.row - off, point.col - off])
            crop_cm[point.unified_class, predicted] += 1
            point_records.append({"tile_name": name, "point_id": int(point.point_id),
                                  "Year": int(point.Year), "truth": int(point.unified_class),
                                  "prediction": predicted})
    pd.DataFrame(point_records).to_parquet(out / "crop_predictions.parquet", index=False)
    key_columns = [*pilot.KEYS, "Year", "row", "col"]
    record = {
        "schema": pilot.SCHEMA, **header,
        "embedding_source": pilot.TESSERA_SOURCE, "metric_version": pilot.SEGMENTATION_METRIC_VERSION,
        "protocol_sha256": bundle_sha256,
        "runtime_sha256": pilot.digest(pilot.json_bytes(runtime)),
        # R4's 28-class vocabulary: the schema has since appended class 28
        # (barrblandskog, IM-023); IDs are append-only, so 0-27 keep their names.
        "vocabulary_sha256": pilot.digest(pilot.json_bytes(
            {c: UNIFIED_CLASSES[c] for c in range(NUM_CLASSES_BEFORE_BARRBLANDSKOG)})),
        "crop_keys_sha256": pilot.digest(holdout[key_columns].to_json(orient="records").encode()),
        "crop_truth_sha256": pilot.digest(holdout.unified_class.to_numpy(dtype="<i8").tobytes()),
        "lulc_samples_sha256": pilot.digest(pilot.json_bytes({"tiles": sorted(val_names), "grid": [pilot.IMAGE_SIZE, off]})),
        "lulc_masks_sha256": mask_hash.hexdigest(), "lulc_labels_sha256": label_hash.hexdigest(),
        "evaluation_inputs_sha256": pilot.digest(pilot.json_bytes({n: bundle["inventory"][n]["tile"] for n in all_names})),
        "checkpoint": checkpoint, "crop_confusion": crop_cm.tolist(), "lulc_confusion": lulc_cm.tolist(),
    }
    (out / "record.json").write_bytes(pilot.json_bytes(record))
    return record


def evaluate_arm(bundle: dict, trained: dict, out: Path, *, bundle_sha256: str,
                 runtime: dict, device: str) -> dict:
    """Evaluate an R5 training (or probe) result."""
    if (trained.get("bundle_sha256") != bundle_sha256
            or trained.get("arm") != pilot.TREATMENT_ARM
            or trained.get("state") not in {"training_complete", "probe_complete"}
            or trained.get("runtime") != runtime):
        raise ValueError("training identity/runtime does not match evaluation")
    header = {
        "arm": trained["arm"], "training_mode": trained["mode"],
        "training_manifest": {"canonical_sha256": pilot.digest(pilot.json_bytes(trained)), "manifest": trained},
        "training_cohort_sha256": pilot.digest(pilot.json_bytes(bundle["splits"])),
    }
    return _evaluate_checkpoint(bundle, trained["checkpoint"], header, out,
                                bundle_sha256=bundle_sha256, runtime=runtime, device=device)


def evaluate_baseline(bundle: dict, out: Path, *, bundle_sha256: str,
                      runtime: dict, device: str) -> dict:
    """Evaluate the bundle's IM-023 TESSERA control checkpoint as the baseline."""
    bound = bundle["roles"]["baseline"]
    checkpoint = pilot.identity(Path(bound["path"]))
    if not checkpoint["sha256"] == bound["sha256"] == pilot.CONTROL_CHECKPOINT_SHA256:
        raise ValueError("baseline is not the bound IM-023 TESSERA control checkpoint")
    header = {"arm": pilot.BASELINE_ARM, "training_mode": "baseline"}
    return _evaluate_checkpoint(bundle, checkpoint, header, out,
                                bundle_sha256=bundle_sha256, runtime=runtime, device=device)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("probe", "train", "evaluate", "evaluate-control"))
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--bundle-sha256", required=True)
    parser.add_argument("--artifact", type=Path,
                        help="produce manifest for train/probe; training manifest for evaluate; "
                             "not used by evaluate-control, which reads the bundle's baseline")
    parser.add_argument("--artifact-sha256")
    parser.add_argument("--runtime-manifest", type=Path, required=True)
    parser.add_argument("--source-git-sha", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "evaluate-control":
        if args.artifact is not None or args.artifact_sha256 is not None:
            parser.error("evaluate-control reads the bundle's baseline; --artifact is refused")
    elif args.artifact is None or args.artifact_sha256 is None:
        parser.error(f"{args.stage} requires --artifact and --artifact-sha256")
    runtime = pilot.production_runtime(args.runtime_manifest, args.source_git_sha, args.image)
    bundle = pilot.load_bundle(args.bundle, args.bundle_sha256)
    if args.stage == "evaluate-control":
        result = evaluate_baseline(bundle, args.out, bundle_sha256=args.bundle_sha256,
                                   runtime=runtime, device=args.device)
        print(json.dumps({"arm": result["arm"], "evaluation_written": True}))
        return
    artifact = json.loads(pilot.capture({"path": str(args.artifact), "sha256": args.artifact_sha256}))
    if args.stage == "evaluate":
        result = evaluate_arm(bundle, artifact, args.out, bundle_sha256=args.bundle_sha256,
                              runtime=runtime, device=args.device)
        print(json.dumps({"arm": result["arm"], "evaluation_written": True}))
    else:
        result = train_arm(bundle, artifact, args.out, device=args.device,
                           probe=args.stage == "probe", bundle_sha256=args.bundle_sha256, runtime=runtime)
        print(json.dumps({"state": result["state"], "elapsed_seconds": result["elapsed_seconds"]}))


if __name__ == "__main__":
    main()
