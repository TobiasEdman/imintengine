#!/usr/bin/env python3
"""Prepare and produce the TESSERA-only R5 crop-label treatment.

All outputs are private, create-only artifacts. This module never submits a
workload or starts student training. ``prepare`` binds the current v2 inputs;
``produce`` uses the existing extractor/MLP/dense inference pipeline. Production
execution requires a reviewed runtime and a separately approved GPU budget.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import zipfile

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_lucas_crop_split import (
    CROP_CLASSES, INDEX_NAME, VALIDATOR_HOLDOUT_INDEX_NAME, _point_id_values,
)
import im023_retrain as retrain
from imint.metrics import SEGMENTATION_METRIC_VERSION, miou_from_confusion
from imint.training.tile_time import resolve_tile_year
from imint.training.tile_bbox import resolve_tile_bbox
from imint.training.tile_config import TileConfig

SCHEMA = "r5-tessera-pilot/1"
TESSERA_SOURCE = "geotessera-0.10.2"
IMAGE_SIZE = 504
TILE_SIZE = 512
KEYS = ["tile_name", "point_id"]
INDEX_FIELDS = [*KEYS, "row", "col", "unified_class"]
SHA = re.compile(r"[0-9a-f]{64}")
# The IM-023 TESSERA control: R4's labels and recipe with the corrected
# FractionLoss (k8s/im023/train-tessera-control-job.yaml), trained on the v2
# embeddings. The comparison baseline (Tobias, 2026-12-09) and the crop head's
# teacher (Tobias, 2026-12-10): R4 trained on the retired v1 embeddings.
CONTROL_CHECKPOINT_SHA256 = "d2f3e390ceddc53ff7ca49b114740c1a058b6145bdc6ed8a34c768bc465508e8"
# Its final training_log.json: completed, 30 epochs, checkpoint_dir
# /cephfs/checkpoints/im023/tessera_control (evidence copy
# im023-full-runs-20261106/control_training_log_final.json).
CONTROL_TRAINING_LOG_SHA256 = "5548efd8cc8c1c1e3910f97ef83e58ed0e457d0f240607f811861854d9ad9c2e"
# Bundle root → the control's root in scripts/im023_retrain.py PATHS.
CONTROL_ROOTS = {"data_dir": "data_dir", "label_dir": "r2_label_dir", "frac_dir": "frac_dir"}
# Training and both evaluations run on the GPU; the device is part of the evaluation identity.
DEVICE = "cuda"
# The control's ordered aux channels (R4's flags with --enable-markfukt).
AUX_CHANNEL_NAMES = ("height", "volume", "basal_area", "diameter", "dem", "vpp_sosd",
                     "vpp_eosd", "vpp_length", "vpp_maxv", "vpp_minv", "markfukt")
# Training-tile checks counted under the declared policy (config training_tile_checks).
TRAINING_TILE_CHECKS = ("frame_2016",)
#: TESSERA defects the control's loader fed as they were, or substituted
#: (Tobias, 2026-12-14): reported on training and validation tiles, and such
#: a tile gets no crop relabel. On a holdout tile they refuse.
REPORTED_DEFECTS = ("unreadable", "missing_key", "all_zero", "has_tessera", "tessera_source",
                    "year_unresolved", "tessera_year")
#: The evaluator reads every validation tile: these refuse there too.
UNREADABLE_DEFECTS = ("unreadable", "missing_key")
#: What ``np.load`` raises for a readable zero-byte file or an archive cut
#: short; the control's loader substituted the next tile for it, so it was
#: never fed. Permission and I/O errors are faults of the environment, not of
#: the tile: they surface, like a file that is no archive at all.
UNREADABLE_ERRORS = (EOFError, zipfile.BadZipFile)
#: Each tile is checked under its kind's rule; a holdout tile is "holdout" even
#: when the loader's split also puts it in validation.
TILE_KINDS = ("train", "val", "holdout")
# Student config fields that may differ from the control's.
RECIPE_DIFFERENCES = frozenset({"checkpoint_dir"})
SOURCE_ROOT = Path(__file__).resolve().parents[1]
DECLARATION = SOURCE_ROOT / "config/r5_tessera_pilot.json"
BASELINE_ARM = "im023_control"
TREATMENT_ARM = "r5"
# What the two evaluation records must share. Training is not compared here:
# the control was trained by IM-023; R5's recipe is checked against it in run_r5_tessera.
EVALUATION_IDENTITY_FIELDS = (
    "protocol_sha256", "runtime_sha256", "vocabulary_sha256",
    "crop_keys_sha256", "crop_clean_keys_sha256", "crop_truth_sha256", "lulc_samples_sha256",
    "lulc_masks_sha256", "lulc_labels_sha256", "evaluation_inputs_sha256",
)


def digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def identity(path: Path) -> dict:
    path = path.resolve(strict=True)
    before = path.stat()
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
        raise ValueError("input changed while hashing")
    return {"path": str(path), "sha256": h.hexdigest(), "size": after.st_size}


def capture(record: dict) -> bytes:
    if not isinstance(record.get("sha256"), str) or not SHA.fullmatch(record["sha256"]):
        raise ValueError("a reviewed full SHA-256 is required for each input")
    payload = Path(record["path"]).read_bytes()
    if digest(payload) != record["sha256"]:
        raise ValueError("input bytes differ from the reviewed identity")
    return payload


def json_bytes(value: dict) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def validate_fraction_sidecar(payload, h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    """Strict original fraction contract for the bound cohort."""
    frac = np.asarray(payload["frac"])
    unreliable = np.asarray(payload["frac_unreliable"])
    if (frac.shape != (4, h, w) or not np.issubdtype(frac.dtype, np.number)
            or not np.isfinite(frac).all() or np.any(frac < 0) or np.any(frac > 100)):
        raise ValueError("fraction targets must be finite (4,H,W) percentages in [0,100]")
    if (unreliable.shape != (h, w)
            or not (np.issubdtype(unreliable.dtype, np.number) or unreliable.dtype == np.bool_)
            or not np.isin(unreliable, [0, 1]).all()):
        raise ValueError("fraction uncertainty must be an aligned binary (H,W) mask")
    return frac.astype(np.float32), unreliable.astype(bool)


def baseline_config(training_log: bytes, checkpoint_path: str) -> dict:
    """The control's resolved TrainingConfig, from its completed training_log.json."""
    log = json.loads(training_log)
    config = log.get("config")
    if (log.get("status") != "completed" or not isinstance(config, dict)
            or config.get("backbone_name") != "tessera_v1" or config.get("num_classes") != 28):
        raise ValueError("baseline training log is not a completed 28-class TESSERA run")
    if Path(str(config.get("checkpoint_dir"))) != Path(checkpoint_path).parent:
        raise ValueError("the baseline training log names another checkpoint directory")
    return config


def canonical_index(frame: pd.DataFrame, *, crops_only: bool) -> pd.DataFrame:
    required = set(INDEX_FIELDS)
    if not required <= set(frame):
        raise ValueError("LUCAS index lacks identity, coordinates or labels")
    frame = frame.copy()
    ids, problem = _point_id_values(frame.point_id.tolist(), "LUCAS index")
    if problem:
        raise ValueError(problem)
    frame["point_id"] = ids
    if frame.empty or frame.duplicated(KEYS).any():
        raise ValueError("empty or duplicate LUCAS keys")
    for name in frame.tile_name:
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise ValueError("invalid tile name")
    for column in ("row", "col", "unified_class"):
        values = frame[column].to_numpy()
        if (not np.issubdtype(values.dtype, np.integer)
                or (values < 0).any()):
            raise ValueError(f"invalid integer {column}")
    if crops_only:
        if not set(frame.unified_class) <= set(CROP_CLASSES):
            raise ValueError("frozen crop truth must use classes 11..21")
        off = (TILE_SIZE - IMAGE_SIZE) // 2
        if not frame[["row", "col"]].apply(lambda c: c.between(off, TILE_SIZE - off - 1)).all().all():
            raise ValueError(f"crop point outside the fixed {IMAGE_SIZE} centre window")
    return frame.sort_values(KEYS).reset_index(drop=True)


def join_year(frozen: pd.DataFrame, source: pd.DataFrame) -> pd.DataFrame:
    frozen = canonical_index(frozen, crops_only=True)
    merged = frozen[INDEX_FIELDS].merge(
        source[[*INDEX_FIELDS, "Year"]], on=KEYS, how="left",
        validate="one_to_one", suffixes=("", "_source"), indicator=True,
    )
    if not (merged._merge == "both").all():
        raise ValueError("frozen keys missing from the bound source index")
    for column in ("row", "col", "unified_class"):
        if not (merged[column] == merged[column + "_source"]).all():
            raise ValueError("frozen/source label or geometry mismatch")
    if not np.issubdtype(merged.Year.dtype, np.integer):
        raise ValueError("LUCAS Year must be an integer")
    return merged[[*INDEX_FIELDS, "Year"]]


def exclude_protected(distill: pd.DataFrame, holdout: pd.DataFrame,
                      source: pd.DataFrame, train_tiles: list[str]) -> tuple[pd.DataFrame, list[str], dict]:
    """Exclude point identity across years and tiles, then entire train tiles.

    The R5 student trains on the resulting train-tile set. The IM-023 control,
    teacher and baseline, trained on the unfiltered cohort.
    """
    source = canonical_index(source, crops_only=False)
    distill, holdout = join_year(distill, source), join_year(holdout, source)
    protected_ids = set(holdout.point_id)
    shared = set(distill.point_id) & protected_ids
    forbidden = set(source.loc[source.point_id.isin(protected_ids), "tile_name"])
    allowed = set(train_tiles) - forbidden
    clean = distill[~distill.point_id.isin(protected_ids) & distill.tile_name.isin(allowed)].copy()
    if set(clean.unified_class) != set(CROP_CLASSES):
        raise ValueError("clean training subset must cover all 11 crops; do not relax the holdout")
    if set(holdout.unified_class) != set(CROP_CLASSES):
        raise ValueError("protected holdout must cover all 11 crops")
    assert not set(clean.point_id) & protected_ids
    assert not set(clean.tile_name) & forbidden
    counts = {"original_distill_rows": len(distill), "protected_rows": len(holdout),
              "overlapping_point_ids": len(shared), "clean_training_rows": len(clean),
              "excluded_train_tiles": len(set(train_tiles) & forbidden)}
    return clean.reset_index(drop=True), sorted(forbidden), counts


def tile_bbox(path: Path) -> dict | None:
    """A tile's EPSG:3006 footprint, or None when it does not open (UNREADABLE_ERRORS).

    A readable tile without geometry refuses, as in validate_tile.
    """
    try:
        tile = np.load(path, allow_pickle=False)
    except UNREADABLE_ERRORS:
        return None
    with tile:
        bbox = resolve_tile_bbox(name=path.stem, tile=TileConfig(size_px=TILE_SIZE), npz_data=tile)
    if bbox is None:
        raise ValueError("tile lacks geometry for spatial partition validation")
    return bbox


def year_key(entry: dict) -> str:
    """An inventory entry's year as a count key; an unreadable tile's year is unresolved."""
    return "unresolved" if entry["year"] is None else str(entry["year"])


def validate_tile(path: Path, *, kind: str,
                  crop_years: set[int]) -> tuple[dict | None, list[str], int | None, list[str]]:
    """Check one tile of ``kind`` (TILE_KINDS): refuse what R5 cannot use,
    report what the control trained on.

    Returns its EPSG:3006 bbox, the training-tile checks (TRAINING_TILE_CHECKS)
    it fails, its year, and its TESSERA defects (REPORTED_DEFECTS). Those are
    reported on training and validation tiles, as the control's loader fed or
    substituted them (Tobias, 2026-12-14); an unreadable or missing embedding
    also refuses on a validation tile, which the evaluator reads. Any defect on
    a holdout tile, a wrong shape or non-finite values on any tile, an archive
    that opens but cannot be read, a file that is no npz archive or cannot be
    read at all, and LUCAS truth (``crop_years``) of another year on a
    defect-free tile refuse.
    """
    if kind not in TILE_KINDS:
        raise ValueError(f"unknown tile kind {kind!r}")
    defects: list[str] = []

    def report(defect: str) -> None:
        if kind == "holdout" or (kind == "val" and defect in UNREADABLE_DEFECTS):
            raise ValueError(f"tile lacks complete promoted Tessera v2 embeddings: {defect}")
        defects.append(defect)

    try:
        tile = np.load(path, allow_pickle=False)
    except UNREADABLE_ERRORS:
        report("unreadable")
        return None, [], None, defects   # the loader substitutes it: never fed, no footprint
    with tile:
        if "tessera" not in tile.files:
            report("missing_key")
        else:
            emb = tile["tessera"]
            if emb.shape != (128, TILE_SIZE, TILE_SIZE) or not np.isfinite(emb).all():
                raise ValueError("tile lacks complete promoted Tessera v2 embeddings: "
                                 "wrong shape or non-finite values")
            if not np.any(emb):
                report("all_zero")
        if int(tile.get("has_tessera", 0)) != 1:
            report("has_tessera")
        if str(tile.get("tessera_source", "")) != TESSERA_SOURCE:
            report("tessera_source")
        year = resolve_tile_year(tile)
        if year is None:
            report("year_unresolved")
        elif int(tile.get("tessera_year", -1)) != year:
            report("tessera_year")
        # LUCAS truth on a defect tile is never used: prepare leaves its rows out.
        # A holdout tile reaches this line only without defects.
        if crop_years and not defects and crop_years != {year}:
            raise ValueError("LUCAS crop year and tile year differ")
        failed = ["frame_2016"] if kind == "train" and int(tile.get("has_frame_2016", 0)) != 1 else []
        bbox = resolve_tile_bbox(name=path.stem, tile=TileConfig(size_px=TILE_SIZE), npz_data=tile)
        if bbox is None:
            raise ValueError("tile lacks geometry for spatial partition validation")
        return bbox, failed, None if year is None else int(year), defects


def verify_control_source(root: Path = SOURCE_ROOT) -> None:
    """Refuse unless the training code is byte for byte the control's (59bd048).

    The declaration records every file under the training paths; an added,
    missing or changed file refuses.
    """
    source = json.loads(DECLARATION.read_text())["control_source"]
    files = source["files"]
    for relative, sha256 in files.items():
        path = root / relative
        if not path.is_file() or identity(path)["sha256"] != sha256:
            raise ValueError(f"{relative} differs from the control's source {source['git_sha']}")
    for directory in source["directories"]:
        present = {path.relative_to(root).as_posix() for path in (root / directory).rglob("*")
                   if path.is_file() and "__pycache__" not in path.parts and not path.name.startswith(".")}
        if present != {name for name in files if name.startswith(directory + "/")}:
            raise ValueError(f"{directory} holds other files than the control's source")


def control_train_tile_range() -> tuple[int, int]:
    """The control's training-tile count, bounded by its pinned training log (see the declaration)."""
    low, high = json.loads(DECLARATION.read_text())["control_cohort"]["train_tiles"]
    return low, high


def control_class_stats() -> dict:
    """The control's class_stats.json as recorded on icekube: size and sha256 prefix."""
    return json.loads(DECLARATION.read_text())["control_class_stats"]


def lucas_years() -> set[int]:
    """The LUCAS survey years whose truth is valid crop truth (Tobias, 2026-12-10)."""
    return set(json.loads(DECLARATION.read_text())["lucas_years"]["years"])


def training_tile_policies() -> dict[str, str]:
    """The declared policy per training-tile check: "refuse" or "report"."""
    declared = json.loads(DECLARATION.read_text())["training_tile_checks"]
    policies = {check: declared[check]["policy"] for check in TRAINING_TILE_CHECKS}
    if not set(policies.values()) <= {"refuse", "report"}:
        raise ValueError(f"unknown training-tile policy in {policies}")
    return policies


def _centers(names: list[str], inventory: dict) -> np.ndarray:
    return np.asarray([((b["west"] + b["east"]) / 2, (b["south"] + b["north"]) / 2)
                       for b in (inventory[name]["bbox_3006"] for name in names)], dtype=float)


def train_val_overlaps(train: list[str], val: list[str], inventory: dict) -> int:
    """Training tiles whose footprint overlaps a validation footprint by positive area.

    Reported, not refused: the control's own split has the same overlap.
    """
    from scipy.spatial import cKDTree
    if not train or not val:
        return 0
    width = TileConfig(size_px=TILE_SIZE).size_m
    val_centers, train_centers = _centers(val, inventory), _centers(train, inventory)
    candidates = cKDTree(val_centers).query_ball_point(train_centers, r=width, p=np.inf)
    return int(sum(any(np.max(np.abs(point - val_centers[i])) < width for i in found)
                   for point, found in zip(train_centers, candidates)))


def protected_in_training_footprints(train: list[str], holdout: pd.DataFrame, inventory: dict) -> np.ndarray:
    """Per protected crop point: inside any training-tile footprint, whatever its name or year."""
    from scipy.spatial import cKDTree
    if not train or holdout.empty:
        return np.zeros(len(holdout), bool)
    gsd = TileConfig(size_px=TILE_SIZE).gsd_m
    boxes = np.asarray([[b["west"], b["south"], b["east"], b["north"]]
                        for b in (inventory[name]["bbox_3006"] for name in train)], dtype=float)
    origins = [inventory[name]["bbox_3006"] for name in holdout.tile_name]
    points = np.column_stack([
        np.asarray([b["west"] for b in origins]) + (holdout.col.to_numpy() + 0.5) * gsd,
        np.asarray([b["north"] for b in origins]) - (holdout.row.to_numpy() + 0.5) * gsd,
    ])
    half = float(np.max(boxes[:, 2:] - boxes[:, :2])) / 2
    candidates = cKDTree((boxes[:, :2] + boxes[:, 2:]) / 2).query_ball_point(points, r=half, p=np.inf)
    return np.fromiter((any(boxes[i, 0] <= x <= boxes[i, 2] and boxes[i, 1] <= y <= boxes[i, 3] for i in found)
                        for (x, y), found in zip(points, candidates)), bool, count=len(points))


def control_cohort(data_dir: Path, label_dir: Path) -> dict[str, list[str]]:
    """The control's loader membership, resolved by the loader itself.

    The control's train_unified.py built UnifiedDataset with no split_dir and no
    cohort_dir. With no split file in the data root, _load_tile_list takes every
    *.npz there and assigns it to validation when int(md5(file name)) % 100 < 10,
    otherwise to training; the label_dir gate then drops a tile without a
    sidecar. TESSERA needs no model keys. A data root the control's loader did
    not see (a tiles/ subdirectory, a split file) is refused.
    """
    from imint.training.unified_dataset import UnifiedDataset

    if (data_dir / "tiles").exists():
        raise ValueError("a tiles/ subdirectory would become the loader's tile root; refused")
    split_files = sorted(name for name in ("split_train.txt", "split_val.txt") if (data_dir / name).exists())
    if split_files:
        raise ValueError(f"the control's loader read no split files; the data root holds {split_files}")
    return {split: [name.removesuffix(".npz") for name in UnifiedDataset(
                lulc_dir=data_dir, split=split, label_dir=label_dir, backbone_family="tessera").tile_names]
            for split in ("train", "val")}


def prepare(inputs: dict, out: Path) -> dict:
    """Bind private source artifacts and emit a create-only preparation bundle.

    A refusal means stop, never filter: no check here drops a tile or a point
    to make the inputs pass.
    """
    if out.exists():
        raise FileExistsError("preparation output exists; never overwrite a bundle")
    if "teacher_checkpoint" in inputs:
        raise ValueError("the teacher is the IM-023 control (baseline_checkpoint); "
                         "a separate teacher input is refused")
    records = {key: inputs[key] for key in (
        "crop_freeze", "source_index", "nfi_freeze", "cohort",
        "baseline_checkpoint", "baseline_training_log",
    )}
    if records["baseline_checkpoint"].get("sha256") != CONTROL_CHECKPOINT_SHA256:
        raise ValueError("the baseline must be the IM-023 TESSERA control checkpoint")
    if records["baseline_training_log"].get("sha256") != CONTROL_TRAINING_LOG_SHA256:
        raise ValueError("the baseline training log must be the control's final training_log.json")
    if (Path(records["baseline_training_log"]["path"]).parent
            != Path(records["baseline_checkpoint"]["path"]).parent):
        raise ValueError("the baseline training log must sit beside its checkpoint")
    # The control's own roots and its completed R4 distillation, before any read.
    roots = {key: str(Path(inputs[key]).resolve(strict=True)) for key in CONTROL_ROOTS}
    for key, control_key in CONTROL_ROOTS.items():
        if roots[key] != str(Path(retrain.PATHS[control_key]).resolve()):
            raise ValueError(f"{key} must be the control's {retrain.PATHS[control_key]}")
    if not (Path(roots["label_dir"]) / "_GATE_OK").is_file():
        raise ValueError("label_dir has no _GATE_OK: the R4 distillation is not complete")
    captured = {key: capture(record) for key, record in records.items()}
    baseline_config(captured["baseline_training_log"], records["baseline_checkpoint"]["path"])
    freeze = json.loads(captured["crop_freeze"])
    nfi = json.loads(captured["nfi_freeze"])
    if nfi.get("schema") != "nfi-fieldtruth-freeze-v1" or not nfi.get("holdout", {}).get("observations", 0):
        raise ValueError("a completed nonempty NFI freeze is required")
    nfi_holdout = Path(records["nfi_freeze"]["path"]).parent / "holdout.parquet"
    capture({"path": str(nfi_holdout), "sha256": nfi["holdout"]["sha256"]})
    frozen_root = Path(records["crop_freeze"]["path"]).parent
    frames = {}
    for name in (INDEX_NAME, VALIDATOR_HOLDOUT_INDEX_NAME):
        bound = {"path": str(frozen_root / name), "sha256": freeze["artifacts"][name]}
        frames[name] = pd.read_parquet(io.BytesIO(capture(bound)))
        records[name] = bound
    source = canonical_index(pd.read_parquet(io.BytesIO(captured["source_index"])), crops_only=False)
    cohort = json.loads(captured["cohort"])
    for split in ("train", "val"):
        names = cohort[split]
        if not names or len(names) != len(set(names)) or any(
            not isinstance(n, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", n) for n in names
        ):
            raise ValueError("cohort must contain unique safe tile stems in each split")
    # The cohort must be exactly the control's loader membership.
    data_dir, label_dir = Path(roots["data_dir"]), Path(roots["label_dir"])
    expected = control_cohort(data_dir, label_dir)
    for split in ("train", "val"):
        if set(cohort[split]) != set(expected[split]):
            raise ValueError(f"cohort {split} is not the control's loader membership")
    low, high = control_train_tile_range()
    if not low <= len(expected["train"]) <= high:
        raise ValueError(f"{len(expected['train'])} training tiles; the control's training log "
                         f"admits {low}..{high}")
    clean, forbidden, counts = exclude_protected(
        frames[INDEX_NAME], frames[VALIDATOR_HOLDOUT_INDEX_NAME], source, cohort["train"],
    )
    train = sorted(set(cohort["train"]) - set(forbidden))
    holdout = join_year(frames[VALIDATOR_HOLDOUT_INDEX_NAME], source)
    declared_years = lucas_years()
    survey_years = set(join_year(frames[INDEX_NAME], source).Year) | set(holdout.Year)
    if survey_years != declared_years:
        raise ValueError(f"the truth's survey years {sorted(survey_years)} are not the "
                         f"declared LUCAS years {sorted(declared_years)}")
    # The control's class and tile sampling weights: <data_dir>/class_stats.json.
    # The trainer falls back to uniform weights without it, which no config check sees.
    stats_path, declared_stats = data_dir / "class_stats.json", control_class_stats()
    if not stats_path.is_file():
        raise ValueError(f"{stats_path} is missing; the control's class and sampling weights came from it")
    class_stats = identity(stats_path)
    if (class_stats["size"] != declared_stats["size"]
            or class_stats["sha256"] != declared_stats["sha256"]):
        raise ValueError(f"{stats_path} is not the class_stats.json the control read")
    student_names = set(train) | set(cohort["val"])
    holdout_names = set(holdout.tile_name)
    all_names = student_names | holdout_names
    # Year checks guard the truth R5 uses: the head's clean rows on training
    # tiles and the protected rows on evaluation tiles.
    head_years = clean.groupby("tile_name").Year.agg(set).to_dict()
    truth_years = holdout.groupby("tile_name").Year.agg(set).to_dict()
    inventory = {}
    failed_tiles = {check: [] for check in TRAINING_TILE_CHECKS}
    defect_tiles = {split: {defect: [] for defect in REPORTED_DEFECTS} for split in ("train", "val")}
    for name in sorted(all_names):
        path = data_dir / f"{name}.npz"
        # Holdout first: the loader's split may also put a holdout tile in validation.
        tile_kind = "holdout" if name in holdout_names else "train" if name in train else "val"
        years = (head_years if tile_kind == "train" else truth_years).get(name, set())
        before = identity(path)
        bbox, failed, year, defects = validate_tile(path, kind=tile_kind, crop_years=years)
        if identity(path) != before:
            raise ValueError("tile changed during preparation")
        for check in failed:
            failed_tiles[check].append(name)
        for defect in defects:   # only train and val tiles report; a holdout defect refused above
            defect_tiles[tile_kind][defect].append(name)
        entry = {"tile": before, "bbox_3006": bbox, "year": year, "tessera_defects": defects}
        if name in student_names:
            for kind, root in (("label", "label_dir"), ("fraction", "frac_dir")):
                entry[kind] = identity(Path(roots[root]) / f"{name}.npz")
            with np.load(io.BytesIO(capture(entry["fraction"])), allow_pickle=False) as fractions:
                validate_fraction_sidecar(fractions, TILE_SIZE, TILE_SIZE)
        inventory[name] = entry
    policies = training_tile_policies()
    refused = {check: len(tiles) for check, tiles in failed_tiles.items()
               if tiles and policies[check] == "refuse"}
    if refused:
        raise ValueError(f"training tiles fail {refused} under policy 'refuse'")
    # The head is fitted on real embeddings only: rows on a defect tile are left out.
    on_defect = clean.tile_name.map(lambda name: bool(inventory[name]["tessera_defects"]))
    head_rows_excluded = {str(year): int(n) for year, n in clean[on_defect].groupby("Year").size().items()}
    clean = clean[~on_defect].reset_index(drop=True)
    if set(clean.unified_class) != set(CROP_CLASSES):
        raise ValueError("clean training subset must cover all 11 crops once rows on TESSERA-defect "
                         "tiles are left out")
    counts["clean_training_rows"] = len(clean)
    # An unreadable tile has no footprint; the loader substitutes it, so it is never fed.
    located = [name for name in train if inventory[name]["bbox_3006"] is not None]
    # Reported, not refused (Tobias, 2026-12-15): every protected point is scored, and
    # crop accuracy is also reported on the points outside every footprint of R5's
    # training tiles.
    holdout["in_training_footprint"] = protected_in_training_footprints(located, holdout, inventory)
    inside = holdout[holdout.in_training_footprint]
    if set(holdout.unified_class[~holdout.in_training_footprint]) != set(CROP_CLASSES):
        raise ValueError("protected points outside R5's training footprints must cover all 11 crops")
    # The control trained on the whole cohort, including the tiles R5 leaves out: counted
    # only, so the clean subset is not read as unseen by the control.
    control_boxes = {name: {"bbox_3006": inventory[name]["bbox_3006"] if name in inventory
                            else tile_bbox(data_dir / f"{name}.npz")} for name in cohort["train"]}
    control_located = [name for name, entry in control_boxes.items() if entry["bbox_3006"] is not None]
    control_inside = holdout[protected_in_training_footprints(control_located, holdout, inventory | control_boxes)]
    by_year = Counter(year_key(inventory[name]) for name in train)
    defects_by_year = {split: dict(sorted(Counter(
        year_key(inventory[name]) for name in {tile for tiles in conditions.values() for tile in tiles}
    ).items())) for split, conditions in defect_tiles.items()}
    counts |= {"control_cohort": {split: len(expected[split]) for split in ("train", "val")},
               "training_tiles_by_year": dict(sorted(by_year.items())),
               # validate_tile and the survey-year check keep these on tiles of their own LUCAS year.
               "head_rows_by_year": {str(year): int(n) for year, n in clean.groupby("Year").size().items()},
               "train_val_footprint_overlaps": train_val_overlaps(located, sorted(cohort["val"]), inventory),
               "protected_points_in_training_footprints": len(inside),
               "protected_points_in_training_footprints_by_year": {
                   str(year): int(n) for year, n in inside.groupby("Year").size().items()},
               "protected_points_in_control_training_footprints": len(control_inside),
               "protected_points_in_control_training_footprints_by_year": {
                   str(year): int(n) for year, n in control_inside.groupby("Year").size().items()},
               "control_training_tiles_without_footprint": len(cohort["train"]) - len(control_located),
               "training_tiles_without_footprint": len(train) - len(located),
               "head_rows_excluded_on_tessera_defects": head_rows_excluded}
    for frame in (clean, holdout):
        frame["tile_path"] = frame.tile_name.map(lambda name: str(data_dir / f"{name}.npz"))
    out.mkdir(parents=True, exist_ok=False)
    clean.to_parquet(out / "train.parquet", index=False)
    holdout.to_parquet(out / "holdout.parquet", index=False)
    manifest = {
        "schema": SCHEMA, "state": "prepared_not_execution_approved", "backbone": "tessera_v1",
        "embedding_source": TESSERA_SOURCE, "image_size": IMAGE_SIZE,
        "metric_version": SEGMENTATION_METRIC_VERSION, "inputs": records, "roots": roots,
        "indices": {name: identity(out / name) for name in ("train.parquet", "holdout.parquet")},
        "splits": {"train": train, "val": sorted(cohort["val"])}, "forbidden_tiles": forbidden,
        "inventory": inventory, "counts": counts, "class_stats": class_stats,
        "lucas_years": sorted(declared_years),
        # Scored in both sets, listed here (Tobias 2026-12-15); holdout.parquet flags them.
        "protected_in_training_footprints": sorted(
            [int(point), int(year)] for point, year in zip(inside.point_id, inside.Year)),
        # Reported, never relabelled (Tobias 2026-12-14): the tiles and counts per condition and year.
        "tessera_defects": {"tiles": defect_tiles,
                            "counts": {split: {defect: len(tiles) for defect, tiles in conditions.items()}
                                       for split, conditions in defect_tiles.items()},
                            "tiles_by_year": defects_by_year},
        # Reported checks keep their tiles in training, as the control trained on them.
        "training_tile_checks": {"policies": policies,
                                 "failed": {check: len(tiles) for check, tiles in failed_tiles.items()},
                                 "tiles": failed_tiles, "declaration": identity(DECLARATION)},
        # One bound artifact, two roles: crop-head teacher and comparison baseline.
        "roles": {"teacher": records["baseline_checkpoint"], "baseline": records["baseline_checkpoint"]},
        "arms": {BASELINE_ARM: "IM-023 TESSERA control checkpoint; evaluated, not retrained",
                 TREATMENT_ARM: "the control's recipe on the filtered cohort; crop-only overlay on training labels"},
        "success": {"crop_accuracy_delta_strictly_above": 0.0, "max_lulc_miou_drop": 0.005},
    }
    for record in records.values():
        capture(record)
    (out / "manifest.json").write_bytes(json_bytes(manifest))
    return manifest


def load_bundle(path: Path, expected_sha256: str) -> dict:
    bundle = json.loads(capture({"path": str(path), "sha256": expected_sha256}))
    if bundle.get("schema") != SCHEMA or bundle.get("embedding_source") != TESSERA_SOURCE:
        raise ValueError("unsupported pilot bundle")
    for record in bundle["inputs"].values():
        capture(record)
    for record in bundle["indices"].values():
        capture(record)
    if identity(Path(bundle["class_stats"]["path"])) != bundle["class_stats"]:
        raise ValueError("class statistics changed after preparation")
    for entry in bundle["inventory"].values():
        for key in ("tile", "label", "fraction"):
            if key not in entry:
                continue
            record = entry[key]
            if identity(Path(record["path"])) != record:
                raise ValueError("bound dataset changed after preparation")
    return bundle


def fit_head(features: pd.DataFrame, expected: pd.DataFrame) -> dict:
    """Existing 128-hidden standardized MLP, fitted only on the clean partition.

    No random point-wise early-stopping validation: all clean training rows
    fit the head; the protected validator is never used for model selection.
    """
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    from train_distill_head import feature_cols, head_forward_npz

    ids, problem = _point_id_values(features.point_id.tolist(), "features")
    if problem:
        raise ValueError(problem)
    features = features.assign(point_id=ids).sort_values(KEYS).reset_index(drop=True)
    expected = expected.sort_values(KEYS).reset_index(drop=True)
    for column in (*KEYS, "unified_class"):
        if features[column].tolist() != expected[column].tolist():
            raise ValueError("feature keys/order/truth differ from clean training index")
    cols = feature_cols(features)
    if cols != [f"f{i:03d}" for i in range(128)]:
        raise ValueError("Tessera requires all 128 native features")
    X = features[cols].to_numpy(dtype=np.float32)
    y = expected.unified_class.to_numpy(dtype=np.int64)
    if not np.isfinite(X).all() or set(y) != set(CROP_CLASSES):
        raise ValueError("nonfinite features or incomplete crop vocabulary")
    scaler = StandardScaler().fit(X)
    model = MLPClassifier(hidden_layer_sizes=(128,), max_iter=500,
                          early_stopping=False, random_state=42)
    model.fit(scaler.transform(X), y)
    head = {"mean_": scaler.mean_.astype(np.float32), "scale_": scaler.scale_.astype(np.float32),
            "W1": model.coefs_[0].astype(np.float32), "b1": model.intercepts_[0].astype(np.float32),
            "W2": model.coefs_[1].astype(np.float32), "b2": model.intercepts_[1].astype(np.float32),
            "classes_": model.classes_.astype(np.int64)}
    if not np.array_equal(head_forward_npz(X, **head), model.predict(scaler.transform(X))):
        raise ValueError("exported numpy head differs from sklearn")
    return head


def crop_overlay(sidecar: dict, prediction: np.ndarray) -> dict:
    """Replace only original crop-class pixels in the centre inference window."""
    label = np.asarray(sidecar["label"])
    if label.shape != (TILE_SIZE, TILE_SIZE) or prediction.shape != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError("R5 requires a 512 label and a 504 centre prediction")
    if not np.issubdtype(label.dtype, np.integer) or not np.isin(label, range(28)).all():
        raise ValueError("invalid 28-class R4 labels")
    if not np.isin(prediction, CROP_CLASSES).all():
        raise ValueError("crop head predicted outside classes 11..21")
    result = {key: np.array(value, copy=True) for key, value in sidecar.items()}
    off = (TILE_SIZE - IMAGE_SIZE) // 2
    window = result["label"][off:-off, off:-off]
    mask = np.isin(window, CROP_CLASSES)
    window[mask] = prediction[mask]
    return result


def produce(bundle: dict, out: Path, device: str, *, runtime: dict | None = None,
            bundle_sha256: str | None = None) -> dict:
    """Extract the teacher's features, fit the crop head, and publish R5's label directory:
    crop-treated training sidecars plus copies of the control's validation labels."""
    if out.exists():
        raise FileExistsError("production output exists; use a fresh private directory")
    verify_control_source()
    import torch
    from distill_forest_labels import _load_inference_comparison, _upsample_feat_to, head_predict_dense
    from extract_plot_features import extract_feature_records, register_preclassifier_hook

    infcmp = _load_inference_comparison()
    checkpoint = bundle["roles"]["teacher"]
    if checkpoint != bundle["inputs"]["baseline_checkpoint"] or checkpoint["sha256"] != CONTROL_CHECKPOINT_SHA256:
        raise ValueError("the teacher must be the bound IM-023 TESSERA control checkpoint")
    model, _, _, size, config = infcmp.load_model(
        checkpoint["path"], torch.device(device), backbone_name="tessera_v1", img_size=IMAGE_SIZE,
        expected_checkpoint_size=Path(checkpoint["path"]).stat().st_size,
        expected_checkpoint_sha256=checkpoint["sha256"], return_checkpoint_config=True,
    )
    if size != IMAGE_SIZE or tuple(config.get("enabled_aux_names") or ()) != AUX_CHANNEL_NAMES:
        raise ValueError("the teacher must declare the pilot grid and the control's ordered aux channels")
    store = register_preclassifier_hook(model)
    if store["n_features"] != 128:
        store["handle"].remove()
        raise ValueError("the teacher must expose 128 gated pre-classifier features")
    expected = pd.read_parquet(bundle["indices"]["train.parquet"]["path"])
    lucas = set(bundle["lucas_years"])
    inventory = bundle["inventory"]
    if any(inventory[tile]["year"] not in lucas or inventory[tile]["year"] != year
           or inventory[tile]["tessera_defects"]
           for tile, year in zip(expected.tile_name, expected.Year)):
        raise ValueError("head rows lie off a defect-free LUCAS-year tile of their own year")
    # LUCAS truth is crop truth in its survey years only, and a tile without a
    # usable embedding cannot be relabelled (Tobias, 2026-12-10 and 2026-12-14).
    treated = [name for name in bundle["splits"]["train"]
               if inventory[name]["year"] in lucas and not inventory[name]["tessera_defects"]]
    index = expected.copy()
    index[["row", "col"]] -= (TILE_SIZE - IMAGE_SIZE) // 2
    identities = {entry["tile"]["path"]: (entry["tile"]["size"], entry["tile"]["sha256"])
                  for entry in bundle["inventory"].values()}
    out.mkdir(parents=True, exist_ok=False)
    try:
        records, failures, failure_details = extract_feature_records(
            index, model=model, device=torch.device(device), img_size=IMAGE_SIZE,
            crop_size=IMAGE_SIZE, infcmp=infcmp, store=store,
            feat_cols=[f"f{i:03d}" for i in range(128)], aux_names=config["enabled_aux_names"],
            truth_col="unified_class", dominant_frac=0.7, tile_identities=identities,
        )
        features = pd.DataFrame(records)
        features.to_parquet(out / "features.parquet", index=False)
        if failures:
            (out / "extraction_failures.json").write_bytes(json_bytes({"failures": failure_details}))
            raise ValueError("feature extraction was incomplete; partial features persisted")
        head = fit_head(features, expected)
        np.savez(out / "crop_head.npz", **head)
        head_identity = identity(out / "crop_head.npz")
        labels = out / "labels"
        labels.mkdir()
        outputs = {}
        for name in treated:
            entry = bundle["inventory"][name]
            store["feat"] = None
            infcmp.run_inference(
                model, entry["tile"]["path"], torch.device(device), img_size=IMAGE_SIZE,
                return_probs=True, aux_channel_names=config["enabled_aux_names"],
                expected_tile_size=entry["tile"]["size"],
                expected_tile_sha256=entry["tile"]["sha256"],
            )
            if store["feat"] is None:
                raise ValueError("dense inference did not capture a feature map")
            prediction = head_predict_dense(_upsample_feat_to(store["feat"], IMAGE_SIZE), head)
            payload = capture(entry["label"])
            with np.load(io.BytesIO(payload), allow_pickle=False) as original:
                overlay = crop_overlay(dict(original), prediction)
            overlay["r5_crop_head_sha256"] = np.str_(head_identity["sha256"])
            np.savez_compressed(labels / f"{name}.npz", **overlay)
            outputs[name] = identity(labels / f"{name}.npz")
    finally:
        store["handle"].remove()
    # LUCAS truth is crop truth only in its survey years; other training tiles
    # keep the control's labels, their crops from that year's LPIS.
    # train_unified.py reads one --label-dir for both splits, as the control
    # did: validation tiles get byte-identical copies of the control's labels.
    treated_names = set(treated)
    copied = [name for name in bundle["splits"]["train"] if name not in treated_names]

    def copy_label(name: str) -> dict:
        (labels / f"{name}.npz").write_bytes(capture(bundle["inventory"][name]["label"]))
        return identity(labels / f"{name}.npz")
    outputs |= {name: copy_label(name) for name in copied}
    validation = {name: copy_label(name) for name in bundle["splits"]["val"]}
    groups = {"treated": treated, "copied": copied,
              "copied_with_tessera_defect": [n for n in copied if inventory[n]["tessera_defects"]]}
    treatment = {"lucas_years": sorted(lucas)} | {
        kind: dict(sorted(Counter(year_key(inventory[name]) for name in names).items()))
        for kind, names in groups.items()}
    report = {"schema": SCHEMA, "state": "sidecars_produced_not_training_approved",
              "head": head_identity, "features": identity(out / "features.parquet"),
              "training_labels": outputs, "validation_labels": validation,
              "label_treatment": treatment,
              "bundle_sha256": bundle_sha256 or digest(json_bytes(bundle)),
              "runtime": runtime}
    (out / "manifest.json").write_bytes(json_bytes(report))
    return report


def accuracy(confusion: np.ndarray) -> float:
    return float(np.trace(confusion) / confusion.sum())


def compare(control: dict, r5: dict) -> dict:
    """Fail closed unless R5 and the IM-023 control bind the exact same evaluation.

    The fixed criterion's "R4" is the IM-023 TESSERA control (Tobias, 2026-12-09).
    """
    for record, arm, mode in ((control, BASELINE_ARM, "baseline"), (r5, TREATMENT_ARM, "train")):
        if (record.get("schema") != SCHEMA or record.get("arm") != arm
                or record.get("training_mode") != mode
                or record.get("embedding_source") != TESSERA_SOURCE
                or record.get("metric_version") != SEGMENTATION_METRIC_VERSION):
            raise ValueError("wrong arm, training mode, embedding source, or metric version")
    if control.get("checkpoint", {}).get("sha256") != CONTROL_CHECKPOINT_SHA256:
        raise ValueError("baseline is not the IM-023 TESSERA control checkpoint")
    if control.get("device") != DEVICE or r5.get("device") != DEVICE:
        raise ValueError(f"both evaluations must run on {DEVICE}")
    trained = r5.get("training_manifest", {})
    manifest = trained.get("manifest", {})
    if (trained.get("canonical_sha256") != digest(json_bytes(manifest))
            or manifest.get("state") != "training_complete" or manifest.get("problems") != []
            or not set(manifest.get("recipe_differences", ["?"])) <= RECIPE_DIFFERENCES
            or manifest.get("checkpoint") != r5.get("checkpoint")
            or r5["checkpoint"].get("sha256") == CONTROL_CHECKPOINT_SHA256):
        raise ValueError("R5's evaluation does not carry a clean completed training of its own checkpoint")
    for field in EVALUATION_IDENTITY_FIELDS:
        value = control.get(field)
        if not isinstance(value, str) or not SHA.fullmatch(value) or value != r5.get(field):
            raise ValueError(f"comparison requires matching {field}")
    scores = {}
    crop_keys = ("crop_confusion", "crop_confusion_clean")
    for record in (control, r5):
        cms = {}
        for key in (*crop_keys, "lulc_confusion"):
            cm = np.asarray(record[key])
            if cm.shape != (28, 28) or not np.issubdtype(cm.dtype, np.integer) or (cm < 0).any():
                raise ValueError("invalid 28-class confusion matrix")
            cms[key] = cm
        for key in crop_keys:
            crop = cms[key]
            if (crop.sum(axis=1)[list(CROP_CLASSES)] <= 0).any() or crop[:11].any() or crop[22:].any():
                raise ValueError(f"{key} must cover all 11 crops and only crop targets")
        if (cms["crop_confusion_clean"] > cms["crop_confusion"]).any():
            raise ValueError("the clean crop confusion must be a subset of all protected points")
        if cms["lulc_confusion"][1:].sum() == 0:
            raise ValueError("LULC confusion has no scored targets")
        scores[record["arm"]] = {
            "crop_accuracy": accuracy(cms["crop_confusion"]),
            "crop_accuracy_clean": accuracy(cms["crop_confusion_clean"]),
            "lulc_miou": miou_from_confusion(cms["lulc_confusion"])[0],
        }
    for key in (*crop_keys, "lulc_confusion"):
        if not np.array_equal(np.asarray(control[key]).sum(axis=1), np.asarray(r5[key]).sum(axis=1)):
            raise ValueError("paired confusion matrices have different target support")
    control_scores, r5_scores = scores[BASELINE_ARM], scores[TREATMENT_ARM]
    crop_delta = r5_scores["crop_accuracy"] - control_scores["crop_accuracy"]
    miou_delta = r5_scores["lulc_miou"] - control_scores["lulc_miou"]
    # The fixed criterion uses every protected point; the clean delta is reported beside it.
    return {"schema": SCHEMA, "scores": scores, "crop_accuracy_delta": crop_delta,
            "crop_accuracy_delta_clean": r5_scores["crop_accuracy_clean"] - control_scores["crop_accuracy_clean"],
            "lulc_miou_delta": miou_delta, "passed": bool(crop_delta > 0 and (
                miou_delta >= -0.005 or np.isclose(miou_delta, -0.005, rtol=0, atol=1e-12)))}


def production_runtime(path: Path, source_git_sha: str, image: str) -> dict:
    """Reuse the crop image's source seal and interpreter identity."""
    from crop_distill_provenance import verify_runtime, snapshot_tree, tree_payload_sha256
    runtime = verify_runtime(path, source_git_sha=source_git_sha, image_ref=image)
    root = Path(__file__).resolve().parents[1]
    if tree_payload_sha256(snapshot_tree(root)) != runtime["source"]["payload_sha256"]:
        raise ValueError("producer source differs from the sealed image payload")
    expected = Path(runtime["environments"]["model"]["python"]["path"]).absolute()
    if Path(sys.executable).absolute() != expected:
        raise ValueError("producer requires the image's pinned model interpreter")
    return {"manifest": identity(path), "source_git_sha": source_git_sha, "image": image}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--inputs", type=Path, required=True)
    prep.add_argument("--out", type=Path, required=True)
    prod = commands.add_parser("produce")
    prod.add_argument("--bundle", type=Path, required=True)
    prod.add_argument("--bundle-sha256", required=True)
    prod.add_argument("--out", type=Path, required=True)
    prod.add_argument("--device", choices=("cuda",), required=True)
    prod.add_argument("--runtime-manifest", type=Path, required=True)
    prod.add_argument("--source-git-sha", required=True)
    prod.add_argument("--image", required=True)
    score = commands.add_parser("compare")
    score.add_argument("--control", type=Path, required=True)
    score.add_argument("--r5", type=Path, required=True)
    score.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare(json.loads(args.inputs.read_text()), args.out)
        print(json.dumps({"state": result["state"], "counts": result["counts"]}))
    elif args.command == "produce":
        runtime = production_runtime(args.runtime_manifest, args.source_git_sha, args.image)
        bundle = load_bundle(args.bundle, args.bundle_sha256)
        result = produce(bundle, args.out, args.device, runtime=runtime,
                         bundle_sha256=args.bundle_sha256)
        print(json.dumps({"state": result["state"], "training_tiles": len(result["training_labels"])}))
    else:
        result = compare(json.loads(args.control.read_text()), json.loads(args.r5.read_text()))
        with args.out.open("xb") as stream:
            stream.write(json_bytes(result))
        print(json.dumps(result))
        if not result["passed"]:
            raise SystemExit(2)


if __name__ == "__main__":
    main()
