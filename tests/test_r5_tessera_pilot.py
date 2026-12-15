"""Synthetic CPU integration and fail-closed checks; no private data or GPUs."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd
import pytest

from scripts import r5_tessera_pilot as pilot

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import im023_retrain as retrain  # noqa: E402

CONTROL_JOB = ROOT / "k8s/im023/train-tessera-control-job.yaml"
# TESSERA R4 (k8s/ladder/ladder-r4-tessera-job.yaml): trained on v1, refused as teacher.
R4_SHA256 = "1270bb2af88074840020f3b481ed5e98a72f0b7ceb51befac2b8fa4675385668"
EXPECTED_R4_AUX = ("height", "volume", "basal_area", "diameter", "dem", "vpp_sosd",
                   "vpp_eosd", "vpp_length", "vpp_maxv", "vpp_minv", "markfukt")
# The local CPU grid, swapped into the control's recipe for both the synthetic
# control and R5, so the two still share every flag.
CPU = {"--patch-size": "56", "--img-size": "56", "--batch-size": "1",
       "--num-workers": "0", "--device": "cpu"}


def rows(tile, offset, *, year=2022):
    return pd.DataFrame([dict(tile_name=tile, point_id=offset + i, row=8 + i,
                              col=10, unified_class=11 + i, Year=year)
                         for i in range(11)])


def population():
    train, hold = rows("synthetic_train1", 0), rows("synthetic_hold", 100)
    overlapping = rows("synthetic_other_year", 100, year=2018)  # another LUCAS survey year
    source = pd.concat([train, hold, overlapping], ignore_index=True)
    return pd.concat([train, overlapping], ignore_index=True), hold, source


def flags(tokens: list[str]) -> dict[str, str | None]:
    """Flag → value, last flag wins (tests/test_im023_retrain.py's reading)."""
    out, i = {}, 0
    while i < len(tokens):
        value = tokens[i + 1] if i + 1 < len(tokens) and not tokens[i + 1].startswith("--") else None
        out[tokens[i]] = value
        i += 1 if value is None else 2
    return out


def recipe_with(monkeypatch, **changes: str) -> None:
    """Swap values in the control's recipe (scripts/im023_retrain.py RECIPE)."""
    tokens = list(retrain.RECIPE)
    for flag, value in changes.items():
        tokens[tokens.index(flag) + 1] = value
    monkeypatch.setattr(retrain, "RECIPE", tuple(tokens))


# The source-pin check itself, captured before any fixture replaces it.
REAL_VERIFY = pilot.verify_control_source


def test_identity_exclusion_crosses_years_and_tiles():
    train, hold, source = population()
    clean, forbidden, counts = pilot.exclude_protected(train, hold, source, train.tile_name.unique())
    assert clean.point_id.tolist() == list(range(11))
    assert set(forbidden) == {"synthetic_hold", "synthetic_other_year"}
    assert counts["overlapping_point_ids"] == 11  # recomputed, never hardcoded 404
    assert counts["excluded_train_tiles"] == 1


@pytest.mark.parametrize("bad_id", ["0100", "100.0", True, 100.0, None])
def test_identity_aliases_fail(bad_id):
    train, hold, source = population()
    source["point_id"] = source.point_id.astype(object)
    source.loc[0, "point_id"] = bad_id
    with pytest.raises(ValueError, match="point_id"):
        pilot.exclude_protected(train, hold, source, train.tile_name.unique())


def test_removed_class_does_not_relax_protection():
    train, hold, source = population()
    train = train[~((train.tile_name == "synthetic_train1") & (train.unified_class == 21))]
    with pytest.raises(ValueError, match="all 11"):
        pilot.exclude_protected(train, hold, source, train.tile_name.unique())


def test_source_truth_drift_fails():
    train, hold, source = population()
    source.loc[0, "unified_class"] = 12
    with pytest.raises(ValueError, match="mismatch"):
        pilot.exclude_protected(train, hold, source, train.tile_name.unique())


def test_crop_window_follows_the_grid_constants(monkeypatch):
    monkeypatch.setattr(pilot, "TILE_SIZE", 64)
    monkeypatch.setattr(pilot, "IMAGE_SIZE", 56)
    frame = rows("synthetic_train1", 0)
    pilot.canonical_index(frame.assign(row=4, col=59).head(1), crops_only=True)
    for row, col in ((3, 10), (60, 10), (10, 3), (10, 60)):
        with pytest.raises(ValueError, match="centre window"):
            pilot.canonical_index(frame.assign(row=row, col=col).head(1), crops_only=True)


def synthetic_checkpoint(path: Path, seed: int, aux=EXPECTED_R4_AUX) -> Path:
    """A registry TESSERA model at the fixture grid, saved as the trainer saves it."""
    import torch
    from imint.fm.registry import build_backbone
    from imint.fm.upernet import build_segmentation_from_spec
    torch.manual_seed(seed)
    enc, spec = build_backbone("tessera_v1", num_frames=1, pretrained=False)
    model = build_segmentation_from_spec(spec, encoder=enc, num_classes=28, img_size=56,
        n_aux_channels=11, enable_tradslag_head=True, num_tradslag=4, aux_fusion="gated")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "epoch": 1, "metrics": {"miou": 0.0},
                "config": {"backbone_name": "tessera_v1", "num_classes": 28,
                           "n_aux_channels": 11, "enabled_aux_names": list(aux),
                           "num_temporal_frames": 1, "enable_tradslag_head": True,
                           "aux_fusion": "gated", "img_size": 56}}, path)
    return path


def bind_control(monkeypatch, checkpoint: Path, log: dict | None = None) -> dict:
    """Write the control's log beside its checkpoint and pin both, as the real pins."""
    log_path = checkpoint.parent / "training_log.json"
    if log is not None:
        log_path.write_text(json.dumps(log))
    monkeypatch.setattr(pilot, "CONTROL_CHECKPOINT_SHA256", pilot.identity(checkpoint)["sha256"])
    monkeypatch.setattr(pilot, "CONTROL_TRAINING_LOG_SHA256", pilot.identity(log_path)["sha256"])
    return {"baseline_checkpoint": pilot.identity(checkpoint), "baseline_training_log": pilot.identity(log_path)}


def completed_log(checkpoint_dir: Path) -> dict:
    return {"status": "completed", "config": {"backbone_name": "tessera_v1", "num_classes": 28,
                                              "checkpoint_dir": str(checkpoint_dir)}}


TILES = ("synthetic_train1", "synthetic_hold", "synthetic_val19", "synthetic_2023")


def bucket(file_name: str) -> int:
    """unified_dataset._load_tile_list's split: validation below 10."""
    return int(hashlib.md5(file_name.encode()).hexdigest(), 16) % 100


def save_tile(path: Path, index: int, *, drop: tuple[str, ...] = (), **changes) -> None:
    rng = np.random.default_rng(42 + index)
    payload = dict(tessera=rng.normal(size=(128, 64, 64)).astype(np.float16),
                   tessera_source=pilot.TESSERA_SOURCE, has_tessera=1,
                   tessera_year=2022, year=2022, has_frame_2016=1,
                   easting=index * 10000, northing=0,
                   spectral=np.ones((24, 64, 64), np.float32) * 0.1)
    np.savez_compressed(path, **{key: value for key, value in (payload | changes).items() if key not in drop})


def truncated_npz(path: Path) -> None:
    """An archive cut short: np.load raises BadZipFile (unreadable)."""
    path.write_bytes(path.read_bytes()[:-100])


def reprepare(inputs: dict, tmp_path: Path, name: str, **changes) -> dict:
    return pilot.prepare({**inputs, **changes}, tmp_path / name)


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    # Same path, model and geometry rules at a small CPU fixture resolution.
    monkeypatch.setattr(pilot, "TILE_SIZE", 64)
    monkeypatch.setattr(pilot, "IMAGE_SIZE", 56)
    monkeypatch.setattr(pilot, "DEVICE", "cpu")
    monkeypatch.setattr(pilot, "control_train_tile_range", lambda: (3, 3))
    # The live tree is not the control's source and need not stay so; the pin's
    # refusal is tested on fixture trees (pinned_tree below).
    from scripts import run_r5_tessera as runner
    for module in (pilot, runner):
        monkeypatch.setattr(module, "verify_control_source", lambda *_args, **_kwargs: None)
    train, hold, source = population()
    roots = {key: tmp_path / key for key in ("data_dir", "label_dir", "frac_dir")}
    for root in roots.values():
        root.mkdir()
    # The fixture roots stand in for the control's (im023_retrain PATHS).
    for key, control_key in pilot.CONTROL_ROOTS.items():
        monkeypatch.setitem(retrain.PATHS, control_key, str(roots[key]))
    (roots["label_dir"] / "_GATE_OK").write_text("ok\n")
    # synthetic_2023: a training tile of a year without a LUCAS survey.
    for index, name in enumerate(TILES):
        year = 2023 if name == "synthetic_2023" else 2022
        save_tile(roots["data_dir"] / f"{name}.npz", index, year=year, tessera_year=year)
        label = np.full((64, 64), 11, np.uint8)
        label[20:24] = 2  # forest must survive the crop treatment
        np.savez_compressed(roots["label_dir"] / f"{name}.npz", label=label,
                            parcel_area_ha=np.ones((64, 64), np.float32),
                            label_mask=np.ones((64, 64), np.uint8),
                            custom_provenance=np.str_("synthetic-r4"))
        np.savez_compressed(roots["frac_dir"] / f"{name}.npz",
                            frac=np.ones((4, 64, 64), np.float32) * 25,
                            frac_unreliable=np.zeros((64, 64), bool))
    # No split files, as on the control's data root: the loader splits by
    # md5(file name) % 100 < 10, so the names are chosen by their hash. The
    # control trained on synthetic_hold too: it holds protected crop points.
    assert {name: bucket(f"{name}.npz") < 10 for name in TILES} == {
        "synthetic_train1": False, "synthetic_hold": False, "synthetic_val19": True, "synthetic_2023": False}
    # The control's class and sampling weights, matched by size and digest prefix.
    stats = roots["data_dir"] / "class_stats.json"
    stats.write_text(json.dumps({"class_counts": {str(c): 1000 for c in range(28)}}))
    declared_stats = {"size": stats.stat().st_size, "sha256": pilot.identity(stats)["sha256"]}
    monkeypatch.setattr(pilot, "control_class_stats", lambda: declared_stats)
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    for frame, name in ((train, pilot.INDEX_NAME), (hold, pilot.VALIDATOR_HOLDOUT_INDEX_NAME)):
        frame.drop(columns="Year").to_parquet(frozen / name, index=False)
    (frozen / "manifest.json").write_text(json.dumps({"artifacts": {
        name: pilot.identity(frozen / name)["sha256"]
        for name in (pilot.INDEX_NAME, pilot.VALIDATOR_HOLDOUT_INDEX_NAME)}}))
    source.to_parquet(tmp_path / "source.parquet", index=False)
    (tmp_path / "cohort.json").write_text(json.dumps({
        "train": ["synthetic_train1", "synthetic_hold", "synthetic_2023"], "val": ["synthetic_val19"]}))
    nfi = tmp_path / "nfi"
    nfi.mkdir()
    pd.DataFrame({"synthetic": [1]}).to_parquet(nfi / "holdout.parquet")
    (nfi / "manifest.json").write_text(json.dumps({"schema": "nfi-fieldtruth-freeze-v1",
        "holdout": {"observations": 1, "sha256": pilot.identity(nfi / "holdout.parquet")["sha256"]}}))
    import torch
    torch.set_num_threads(1)
    control = synthetic_checkpoint(tmp_path / "control" / "best_model.pt", seed=7)
    # Synthetic stand-in for the pinned IM-023 control, teacher and baseline.
    inputs = {"crop_freeze": pilot.identity(frozen / "manifest.json"),
              "source_index": pilot.identity(tmp_path / "source.parquet"),
              "nfi_freeze": pilot.identity(nfi / "manifest.json"),
              **bind_control(monkeypatch, control, completed_log(control.parent)),
              "cohort": pilot.identity(tmp_path / "cohort.json"),
              **{key: str(path) for key, path in roots.items()}}
    out = tmp_path / "bundle"
    manifest = pilot.prepare(inputs, out)
    return inputs, out, manifest


def test_prepare_readback_and_immutable_bundle(prepared):
    inputs, out, manifest = prepared
    assert manifest["splits"]["train"] == ["synthetic_2023", "synthetic_train1"]
    assert manifest["counts"]["overlapping_point_ids"] == 11
    assert manifest["counts"]["control_cohort"] == {"train": 3, "val": 1}
    assert manifest["counts"]["training_tiles_by_year"] == {"2022": 1, "2023": 1}
    assert manifest["counts"]["head_rows_by_year"] == {"2022": 11}
    assert manifest["lucas_years"] == [2018, 2022]
    assert {name: entry["year"] for name, entry in manifest["inventory"].items()} == {
        "synthetic_2023": 2023, "synthetic_train1": 2022, "synthetic_val19": 2022, "synthetic_hold": 2022}
    assert manifest["counts"]["train_val_footprint_overlaps"] == 0
    assert manifest["class_stats"] == pilot.identity(Path(inputs["data_dir"]) / "class_stats.json")
    assert manifest["training_tile_checks"]["policies"] == {"frame_2016": "report"}
    assert manifest["training_tile_checks"]["failed"] == {"frame_2016": 0}
    assert len(pd.read_parquet(out / "train.parquet")) == 11
    assert len(pd.read_parquet(out / "holdout.parquet")) == 11
    loaded = pilot.load_bundle(out / "manifest.json", pilot.identity(out / "manifest.json")["sha256"])
    assert loaded == manifest
    with pytest.raises(FileExistsError):
        pilot.prepare(inputs, out)
    path = Path(manifest["inventory"]["synthetic_train1"]["fraction"]["path"])
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        pilot.load_bundle(out / "manifest.json", pilot.identity(out / "manifest.json")["sha256"])


def test_bundle_binds_the_control_class_statistics(prepared, tmp_path):
    inputs, out, _ = prepared
    stats = Path(inputs["data_dir"]) / "class_stats.json"
    original = stats.read_bytes()
    stats.write_bytes(original.replace(b"1000", b"1001"))  # same size, other bytes
    with pytest.raises(ValueError, match="class statistics changed"):
        pilot.load_bundle(out / "manifest.json", pilot.identity(out / "manifest.json")["sha256"])
    with pytest.raises(ValueError, match="not the class_stats.json the control read"):
        reprepare(inputs, tmp_path, "other_stats")
    stats.unlink()  # the trainer would fall back to uniform weights: refused
    with pytest.raises(ValueError, match="class_stats.json is missing"):
        reprepare(inputs, tmp_path, "no_stats")
    assert not (tmp_path / "other_stats").exists() and not (tmp_path / "no_stats").exists()


def test_teacher_and_baseline_are_the_bound_control(prepared):
    inputs, _, manifest = prepared
    assert "teacher_checkpoint" not in manifest["inputs"]
    assert manifest["roles"] == {"teacher": inputs["baseline_checkpoint"],
                                 "baseline": inputs["baseline_checkpoint"]}
    assert manifest["roles"]["teacher"]["sha256"] == pilot.CONTROL_CHECKPOINT_SHA256


@pytest.mark.parametrize("change, message", [
    ("r4_teacher", "separate teacher input"),
    ("control_teacher", "separate teacher input"),
    ("unpinned_checkpoint", "must be the IM-023 TESSERA control checkpoint"),
    ("unpinned_log", "final training_log.json"),
    ("log_elsewhere", "beside its checkpoint"),
    ("log_running", "not a completed 28-class"),
    ("log_other_directory", "names another checkpoint directory"),
])
def test_prepare_binds_the_control_as_teacher_and_baseline(prepared, tmp_path, monkeypatch, change, message):
    inputs, _, _ = prepared
    inputs = dict(inputs)
    control_dir = Path(inputs["baseline_checkpoint"]["path"]).parent
    if change == "r4_teacher":
        inputs["teacher_checkpoint"] = dict(inputs["baseline_checkpoint"], sha256=R4_SHA256)
    elif change == "control_teacher":
        inputs["teacher_checkpoint"] = inputs["baseline_checkpoint"]  # roles are not inputs
    elif change == "unpinned_checkpoint":
        # Beside the bound log, so only the checkpoint pin can refuse it.
        other = synthetic_checkpoint(control_dir / "other.pt", seed=11)
        inputs["baseline_checkpoint"] = pilot.identity(other)
    elif change == "unpinned_log":
        (control_dir / "training_log.json").write_text(json.dumps(completed_log(control_dir)) + " ")
        inputs["baseline_training_log"] = pilot.identity(control_dir / "training_log.json")
    elif change == "log_elsewhere":
        moved = tmp_path / "elsewhere" / "training_log.json"
        moved.parent.mkdir()
        moved.write_bytes(Path(inputs["baseline_training_log"]["path"]).read_bytes())
        inputs["baseline_training_log"] = pilot.identity(moved)
    else:
        log = completed_log(control_dir)
        if change == "log_running":
            log["status"] = "running"
        else:
            log["config"]["checkpoint_dir"] = "/cephfs/checkpoints/im023/tessera_b28"
        inputs.update(bind_control(monkeypatch, Path(inputs["baseline_checkpoint"]["path"]), log))
    with pytest.raises(ValueError, match=message):
        pilot.prepare(inputs, tmp_path / "refused")
    assert not (tmp_path / "refused").exists()


@pytest.mark.parametrize("change, message", [
    ("data_dir", "data_dir must be the control's"),
    ("label_dir", "label_dir must be the control's"),
    ("frac_dir", "frac_dir must be the control's"),
    ("gate", "_GATE_OK"),
])
def test_prepare_requires_the_controls_roots(prepared, tmp_path, change, message):
    inputs, _, _ = prepared
    inputs = dict(inputs)
    if change == "gate":
        (Path(inputs["label_dir"]) / "_GATE_OK").unlink()
    else:
        other = tmp_path / f"other_{change}"
        other.mkdir()
        inputs[change] = str(other)
    with pytest.raises(ValueError, match=message):
        pilot.prepare(inputs, tmp_path / "refused")
    assert not (tmp_path / "refused").exists()


def write_cohort(tmp_path: Path, name: str, train: list[str], val: list[str]) -> dict:
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps({"train": train, "val": val}))
    return pilot.identity(path)


@pytest.mark.parametrize("change, message", [
    ("missing_tile", "cohort train is not the control's loader membership"),
    ("extra_tile", "cohort train is not the control's loader membership"),
    ("unlabelled", "cohort train is not the control's loader membership"),
    ("tiles_subdirectory", "tiles/ subdirectory"),
    ("split_file", "read no split files"),
])
def test_cohort_must_be_the_controls_loader_membership(prepared, tmp_path, monkeypatch, change, message):
    inputs, _, _ = prepared
    data, labels = Path(inputs["data_dir"]), Path(inputs["label_dir"])
    cohort = None
    control_train = ["synthetic_train1", "synthetic_hold", "synthetic_2023"]
    if change == "missing_tile":
        cohort = write_cohort(tmp_path, change, control_train[:2], ["synthetic_val19"])
    elif change == "extra_tile":
        cohort = write_cohort(tmp_path, change, [*control_train, "x"], ["synthetic_val19"])
    elif change == "unlabelled":
        (labels / "synthetic_hold.npz").unlink()  # the loader's label gate drops it
    elif change == "tiles_subdirectory":
        (data / "tiles").mkdir()
    else:  # the loader would read it; the control's did not exist
        (data / "split_train.txt").write_text("".join(f"{n}.npz\n" for n in control_train))
    with pytest.raises(ValueError, match=message):
        reprepare(inputs, tmp_path, "refused", **({"cohort": cohort} if cohort else {}))
    assert not (tmp_path / "refused").exists()


def test_control_cohort_is_the_loaders_filename_hash_split(prepared):
    """Every *.npz in the data root, validation when md5(file name) % 100 < 10,
    then the label gate: computed here without the loader, and by the loader."""
    from imint.training.unified_dataset import UnifiedDataset
    inputs, _, _ = prepared
    data, labels = Path(inputs["data_dir"]), Path(inputs["label_dir"])
    (data / "stray.tmp.npz").write_bytes(b"")  # no sidecar: the gate drops it, as on the real root
    expected = {"train": [], "val": []}
    for path in sorted(data.glob("*.npz")):
        if (labels / path.name).exists():
            expected["val" if bucket(path.name) < 10 else "train"].append(path.stem)
    assert pilot.control_cohort(data, labels) == expected == {
        "train": ["synthetic_2023", "synthetic_hold", "synthetic_train1"], "val": ["synthetic_val19"]}
    for split in ("train", "val"):
        loader = UnifiedDataset(lulc_dir=data, split=split, label_dir=labels, backbone_family="tessera")
        assert [name.removesuffix(".npz") for name in loader.tile_names] == expected[split]


def test_training_count_must_lie_in_the_range_the_control_log_admits(prepared, tmp_path, monkeypatch):
    inputs, _, _ = prepared
    monkeypatch.setattr(pilot, "control_train_tile_range", lambda: (4, 5))
    with pytest.raises(ValueError, match="3 training tiles; the control's training log admits 4..5"):
        reprepare(inputs, tmp_path, "refused")
    assert not (tmp_path / "refused").exists()


def test_control_train_tile_range_is_derived_from_the_trainer_and_the_pinned_log():
    """Recompute the declared range with the trainer's own warmup formula."""
    import math
    from imint.training.config import TrainingConfig
    declared = json.loads((ROOT / "config/r5_tessera_pilot.json").read_text())["control_cohort"]
    assert pilot.control_train_tile_range() == tuple(declared["train_tiles"]) == (7049, 7055)
    trainer = (ROOT / "imint/training/trainer.py").read_text()
    # The trainer's formula, loader and logged group, as the derivation reads them.
    assert "total_steps = cfg.epochs * math.ceil(len(train_dataset) / cfg.batch_size)" in trainer
    assert "warmup_steps = int(total_steps * cfg.warmup_fraction)" in trainer
    assert "lr_scale = (step + 1) / warmup_steps" in trainer
    assert "drop_last=True" in trainer and 'lr_now = optimizer.param_groups[0]["lr"]' in trainer
    assert '{"params": decoder_params, "lr": cfg.lr}' in trainer
    assert "num_samples=len(weights)" in (ROOT / "imint/training/dataset.py").read_text()
    lr, epochs, batch = 1e-4, 30, 8
    warmup = TrainingConfig().warmup_fraction
    logged = 6.659108087679517e-05  # epoch 1 in the pinned control log
    admitted = [n for n in range(1, 20000)
                if lr * ((n // batch) / int(epochs * math.ceil(n / batch) * warmup)) == logged]
    assert (min(admitted), max(admitted)) == (7049, 7055) and len(admitted) == 7


def test_protected_points_inside_training_footprints_are_flagged_listed_and_kept(prepared, tmp_path):
    """Tobias 2026-12-15: report and score both sets. Another tile name, same place: the
    protected points of synthetic_hold fall inside synthetic_train1's footprint."""
    inputs, _, base = prepared
    # The fixture's protected points lie on synthetic_hold, a control training tile that
    # R5 leaves out: inside the control's footprints, outside R5's.
    assert base["counts"]["protected_points_in_training_footprints"] == 0
    assert base["counts"]["protected_points_in_control_training_footprints"] == 11
    assert base["counts"]["control_training_tiles_without_footprint"] == 0
    save_tile(Path(inputs["data_dir"]) / "synthetic_hold.npz", 1, easting=100)
    # Every protected point is inside: the outside set lacks the crops, so it refuses.
    with pytest.raises(ValueError, match="outside R5's training footprints must cover all 11 crops"):
        reprepare(inputs, tmp_path, "refused")
    assert not (tmp_path / "refused").exists()
    # With protected points elsewhere too, the inside ones are flagged, listed and kept.
    bound = with_truth(inputs, tmp_path, "outside", protected=rows("synthetic_val19", 300))
    manifest = reprepare(bound, tmp_path, "reported")
    assert manifest["counts"]["protected_points_in_training_footprints"] == 11
    assert manifest["counts"]["protected_points_in_training_footprints_by_year"] == {"2022": 11}
    assert manifest["protected_in_training_footprints"] == [[point, 2022] for point in range(100, 111)]
    assert manifest["counts"]["protected_points_in_control_training_footprints_by_year"] == {"2022": 11}
    holdout = pd.read_parquet(manifest["indices"]["holdout.parquet"]["path"])
    assert len(holdout) == 22 and holdout.in_training_footprint.dtype == bool
    assert set(holdout.tile_name[holdout.in_training_footprint]) == {"synthetic_hold"}
    assert set(holdout.tile_name[~holdout.in_training_footprint]) == {"synthetic_val19"}


def test_train_val_footprint_overlap_is_counted_not_refused(prepared, tmp_path):
    inputs, _, _ = prepared
    save_tile(Path(inputs["data_dir"]) / "synthetic_val19.npz", 2, easting=100)
    manifest = reprepare(inputs, tmp_path, "overlap")
    assert manifest["counts"]["train_val_footprint_overlaps"] == 1
    assert manifest["counts"]["protected_points_in_training_footprints"] == 0


def test_spatial_counts_are_independent_of_tile_name_and_year():
    inventory = {
        "train": {"bbox_3006": {"west": 0, "east": 5120, "south": 0, "north": 5120}},
        "other_year": {"bbox_3006": {"west": 10, "east": 5130, "south": 0, "north": 5120}},
        "touching": {"bbox_3006": {"west": 5120, "east": 10240, "south": 0, "north": 5120}},
    }
    assert pilot.train_val_overlaps(["train"], ["other_year"], inventory) == 1
    assert pilot.train_val_overlaps(["train"], ["touching"], inventory) == 0
    points = pd.DataFrame({"tile_name": ["other_year", "touching"], "row": [5, 5], "col": [5, 5]})
    assert pilot.protected_in_training_footprints(["train"], points, inventory).tolist() == [True, False]
    # A pixel centre exactly on the east and north edges is inside: the bounds are inclusive.
    inventory["edge"] = {"bbox_3006": {"west": 5065, "east": 5705, "south": 4535, "north": 5175}}
    inventory["low_edge"] = {"bbox_3006": {"west": -55, "east": 585, "south": -585, "north": 55}}
    corners = pd.DataFrame({"tile_name": ["edge", "low_edge"], "row": [5, 5], "col": [5, 5]})
    assert pilot.protected_in_training_footprints(["train"], corners, inventory).tolist() == [True, True]
    assert pilot.protected_in_training_footprints([], points, inventory).tolist() == [False, False]


def test_missing_frame_2016_is_reported_not_refused(prepared, tmp_path):
    """Tobias 2026-12-10: R5 trains on the control's tiles, with or without the 2016 frame."""
    inputs, _, _ = prepared
    save_tile(Path(inputs["data_dir"]) / "synthetic_train1.npz", 0, has_frame_2016=0)
    manifest = reprepare(inputs, tmp_path, "reported")
    checks = manifest["training_tile_checks"]
    assert checks["failed"] == {"frame_2016": 1}
    assert checks["tiles"]["frame_2016"] == ["synthetic_train1"]
    assert manifest["splits"]["train"] == ["synthetic_2023", "synthetic_train1"]  # counted, never filtered


def test_crop_year_checks_only_the_truth_r5_uses(prepared, tmp_path):
    """A source-index point of another year on a training tile, outside the
    head's clean rows, is not R5's truth and does not refuse."""
    inputs, _, _ = prepared
    source = pd.read_parquet(inputs["source_index"]["path"])
    extra = pd.DataFrame([dict(tile_name="synthetic_train1", point_id=500, row=30, col=30,
                               unified_class=11, Year=2021)])
    path = tmp_path / "source_extra.parquet"
    pd.concat([source, extra], ignore_index=True).to_parquet(path, index=False)
    manifest = reprepare(inputs, tmp_path, "narrow", source_index=pilot.identity(path))
    assert manifest["splits"]["train"] == ["synthetic_2023", "synthetic_train1"]


def test_crop_year_mismatch_on_a_training_tile_refuses_whatever_the_policy(prepared, tmp_path, monkeypatch):
    """No policy can let the head fit on truth of another year (Tobias 2026-12-10)."""
    inputs, _, _ = prepared
    save_tile(Path(inputs["data_dir"]) / "synthetic_train1.npz", 0, year=2021, tessera_year=2021)
    monkeypatch.setattr(pilot, "training_tile_policies", lambda: {"frame_2016": "report"})
    with pytest.raises(ValueError, match="LUCAS crop year and tile year differ"):
        reprepare(inputs, tmp_path, "refused")
    assert not (tmp_path / "refused").exists()
    assert pilot.TRAINING_TILE_CHECKS == ("frame_2016",)


def test_survey_years_must_be_the_declared_lucas_years(prepared, tmp_path, monkeypatch):
    inputs, _, _ = prepared
    monkeypatch.setattr(pilot, "lucas_years", lambda: {2022})
    with pytest.raises(ValueError, match=r"survey years \[2018, 2022\] are not the declared LUCAS years \[2022\]"):
        reprepare(inputs, tmp_path, "refused")
    assert not (tmp_path / "refused").exists()


@pytest.mark.parametrize("change, defect", [
    ("source", "tessera_source"), ("empty", "all_zero"), ("year", "tessera_year"),
    ("flag", "has_tessera"), ("missing", "missing_key"), ("unreadable", "unreadable"),
    ("zero_bytes", "unreadable"),
])
def test_tessera_defects_are_reported_on_train_and_val_tiles_and_refused_on_holdout(prepared, change, defect):
    """Tobias 2026-12-14: report on training and validation tiles, refuse on holdout tiles."""
    _, _, manifest = prepared
    path = Path(manifest["inventory"]["synthetic_train1"]["tile"]["path"])
    with np.load(path) as z:
        payload = dict(z)
    if change == "source":
        payload["tessera_source"] = "old-v1"
    elif change == "empty":
        payload["tessera"] = np.zeros_like(payload["tessera"])
    elif change == "year":
        payload["tessera_year"] = 2021
    elif change == "flag":
        payload["has_tessera"] = 0
    elif change == "missing":
        del payload["tessera"]
    np.savez_compressed(path, **payload)
    if change == "unreadable":
        truncated_npz(path)
    elif change == "zero_bytes":
        path.write_bytes(b"")   # np.load raises EOFError
    bbox, failed, year, defects = pilot.validate_tile(path, kind="train", crop_years=set())
    assert defects == [defect] and failed == []
    assert (bbox is None, year is None) == ((True, True) if defect == "unreadable" else (False, False))
    with pytest.raises(ValueError, match=f"lacks complete promoted Tessera v2 embeddings: {defect}"):
        pilot.validate_tile(path, kind="holdout", crop_years=set())
    if defect in pilot.UNREADABLE_DEFECTS:   # the evaluator reads every validation tile
        with pytest.raises(ValueError, match=defect):
            pilot.validate_tile(path, kind="val", crop_years=set())
    else:
        assert pilot.validate_tile(path, kind="val", crop_years=set())[3] == [defect]


@pytest.mark.parametrize("change", ["shape", "nonfinite"])
def test_a_wrong_shape_or_nonfinite_embedding_refuses_everywhere(prepared, change):
    """The control never trained on such a tile: its loader would have failed."""
    _, _, manifest = prepared
    path = Path(manifest["inventory"]["synthetic_train1"]["tile"]["path"])
    tessera = np.ones((128, 32, 32) if change == "shape" else (128, 64, 64), np.float16)
    if change == "nonfinite":
        tessera[0, 0, 0] = np.nan
    save_tile(path, 0, tessera=tessera)
    for kind in pilot.TILE_KINDS:
        with pytest.raises(ValueError, match="wrong shape or non-finite"):
            pilot.validate_tile(path, kind=kind, crop_years=set())


def test_an_archive_that_opens_but_whose_embedding_cannot_be_read_refuses_everywhere(prepared):
    """Only a zero-byte file or an archive cut short is unreadable: the control's
    loader read the embedding outside its substitution, so it would have failed on this one."""
    _, _, manifest = prepared
    path = Path(manifest["inventory"]["synthetic_train1"]["tile"]["path"])
    tessera = np.empty(2, object)
    tessera[:] = [1, 2]
    save_tile(path, 0, tessera=tessera)
    for kind in pilot.TILE_KINDS:
        with pytest.raises(ValueError, match="allow_pickle"):
            pilot.validate_tile(path, kind=kind, crop_years=set())


def test_a_file_that_is_no_archive_refuses_and_an_unknown_kind_refuses(prepared):
    """np.load's pickle refusal is not an unreadable archive: it surfaces."""
    _, _, manifest = prepared
    path = Path(manifest["inventory"]["synthetic_train1"]["tile"]["path"])
    with pytest.raises(ValueError, match="unknown tile kind"):
        pilot.validate_tile(path, kind="student", crop_years=set())
    path.write_bytes(b"not an npz")
    with pytest.raises(ValueError, match="allow_pickle"):
        pilot.validate_tile(path, kind="train", crop_years=set())


def test_validate_tile_counts_training_checks_and_refuses_other_tiles(prepared):
    _, _, manifest = prepared
    path = Path(manifest["inventory"]["synthetic_train1"]["tile"]["path"])
    save_tile(path, 0, has_frame_2016=0)
    assert pilot.validate_tile(path, kind="train", crop_years={2022})[1:] == (["frame_2016"], 2022, [])
    for kind in ("val", "holdout"):
        assert pilot.validate_tile(path, kind=kind, crop_years=set())[1:] == ([], 2022, [])
    for kind in pilot.TILE_KINDS:
        with pytest.raises(ValueError, match="crop year"):
            pilot.validate_tile(path, kind=kind, crop_years={2021})


def train_side_name(prefix: str) -> str:
    """A tile name the loader's md5 split puts in training."""
    index = 0
    while bucket(f"{prefix}{index}.npz") < 10:
        index += 1
    return f"{prefix}{index}"


def add_student_tile(inputs: dict, name: str, index: int, **changes) -> None:
    """A training tile with the control's label and fraction sidecars, like the fixture's."""
    data, labels, fracs = (Path(inputs[key]) for key in ("data_dir", "label_dir", "frac_dir"))
    save_tile(data / f"{name}.npz", index, **changes)
    label = np.full((64, 64), 11, np.uint8)
    label[20:24] = 2
    np.savez_compressed(labels / f"{name}.npz", label=label, parcel_area_ha=np.ones((64, 64), np.float32),
                        label_mask=np.ones((64, 64), np.uint8), custom_provenance=np.str_("synthetic-r4"))
    np.savez_compressed(fracs / f"{name}.npz", frac=np.ones((4, 64, 64), np.float32) * 25,
                        frac_unreliable=np.zeros((64, 64), bool))


def test_defect_training_tiles_are_reported_and_copied_not_relabelled(prepared, tmp_path, monkeypatch):
    """An all-zero 2022 tile and an unreadable tile stay in training with the control's labels."""
    inputs, _, _ = prepared
    zero, broken = train_side_name("synthetic_zero"), train_side_name("synthetic_broken")
    add_student_tile(inputs, zero, 5, tessera=np.zeros((128, 64, 64), np.float16))
    add_student_tile(inputs, broken, 6)
    truncated_npz(Path(inputs["data_dir"]) / f"{broken}.npz")
    monkeypatch.setattr(pilot, "control_train_tile_range", lambda: (5, 5))
    cohort = write_cohort(tmp_path, "defects", ["synthetic_train1", "synthetic_hold", "synthetic_2023", zero, broken],
                          ["synthetic_val19"])
    out = tmp_path / "bundle_defects"
    manifest = pilot.prepare({**inputs, "cohort": cohort}, out)
    assert manifest["splits"]["train"] == sorted(["synthetic_2023", "synthetic_train1", zero, broken])
    defects = manifest["tessera_defects"]
    assert {k: v for k, v in defects["counts"]["train"].items() if v} == {"all_zero": 1, "unreadable": 1}
    assert defects["tiles"]["train"]["all_zero"] == [zero] and defects["tiles"]["train"]["unreadable"] == [broken]
    assert defects["tiles_by_year"] == {"train": {"2022": 1, "unresolved": 1}, "val": {}}
    assert manifest["counts"]["training_tiles_without_footprint"] == 1
    assert manifest["counts"]["head_rows_excluded_on_tessera_defects"] == {}
    produced = pilot.produce(manifest, tmp_path / "produced", "cpu")
    assert produced["label_treatment"] == {
        "lucas_years": [2018, 2022], "treated": {"2022": 1},
        "copied": {"2022": 1, "2023": 1, "unresolved": 1},
        "copied_with_tessera_defect": {"2022": 1, "unresolved": 1}}
    for name in (zero, broken):   # byte copies of the control's labels
        assert (Path(produced["training_labels"][name]["path"]).read_bytes()
                == Path(manifest["inventory"][name]["label"]["path"]).read_bytes()), name
    original = Path(manifest["inventory"]["synthetic_train1"]["label"]["path"]).read_bytes()
    assert Path(produced["training_labels"]["synthetic_train1"]["path"]).read_bytes() != original
    # The runner holds every copy to the control's bytes, whichever the reason.
    from scripts import run_r5_tessera as runner
    bundle_sha = pilot.identity(out / "manifest.json")["sha256"]
    produced = json.loads((tmp_path / "produced/manifest.json").read_text())
    produced["bundle_sha256"] = bundle_sha
    copy = Path(produced["training_labels"][zero]["path"])
    with np.load(copy) as z:
        payload = dict(z)
    payload["label"][0, 0] = 3
    np.savez_compressed(copy, **payload)
    produced["training_labels"][zero] = pilot.identity(copy)
    with pytest.raises(ValueError, match="without a crop relabel"):
        runner.validate_production(manifest, produced, bundle_sha)


def test_an_all_zero_validation_tile_is_reported(prepared, tmp_path):
    inputs, _, _ = prepared
    save_tile(Path(inputs["data_dir"]) / "synthetic_val19.npz", 2, tessera=np.zeros((128, 64, 64), np.float16))
    manifest = reprepare(inputs, tmp_path, "zero_val")
    assert manifest["tessera_defects"]["tiles"]["val"]["all_zero"] == ["synthetic_val19"]
    assert manifest["splits"]["val"] == ["synthetic_val19"]


def test_a_defect_on_a_holdout_tile_refuses(prepared, tmp_path):
    inputs, _, _ = prepared
    save_tile(Path(inputs["data_dir"]) / "synthetic_hold.npz", 1, tessera=np.zeros((128, 64, 64), np.float16))
    with pytest.raises(ValueError, match="lacks complete promoted Tessera v2 embeddings: all_zero"):
        reprepare(inputs, tmp_path, "refused")
    assert not (tmp_path / "refused").exists()


def test_head_rows_on_a_defect_tile_are_left_out_of_the_head(prepared, tmp_path):
    """The fixture's only head rows lie on synthetic_train1: zeroing it leaves no crop truth."""
    inputs, _, _ = prepared
    save_tile(Path(inputs["data_dir"]) / "synthetic_train1.npz", 0, tessera=np.zeros((128, 64, 64), np.float16))
    with pytest.raises(ValueError, match="once rows on TESSERA-defect tiles are left out"):
        reprepare(inputs, tmp_path, "refused")
    assert not (tmp_path / "refused").exists()


def with_truth(inputs: dict, tmp_path: Path, name: str, *, head: pd.DataFrame | None = None,
               protected: pd.DataFrame | None = None) -> dict:
    """The inputs with a crop freeze and source index that carry extra head or protected rows."""
    old, frozen = Path(inputs["crop_freeze"]["path"]).parent, tmp_path / f"frozen_{name}"
    frozen.mkdir()
    source = pd.read_parquet(inputs["source_index"]["path"])
    for extra, index_name in ((head, pilot.INDEX_NAME), (protected, pilot.VALIDATOR_HOLDOUT_INDEX_NAME)):
        frame = pd.read_parquet(old / index_name)
        if extra is not None:
            frame = pd.concat([frame, extra.drop(columns="Year")], ignore_index=True)
            source = pd.concat([source, extra], ignore_index=True)
        frame.to_parquet(frozen / index_name, index=False)
    (frozen / "manifest.json").write_text(json.dumps({"artifacts": {
        index_name: pilot.identity(frozen / index_name)["sha256"]
        for index_name in (pilot.INDEX_NAME, pilot.VALIDATOR_HOLDOUT_INDEX_NAME)}}))
    source.to_parquet(tmp_path / f"source_{name}.parquet", index=False)
    return {**inputs, "crop_freeze": pilot.identity(frozen / "manifest.json"),
            "source_index": pilot.identity(tmp_path / f"source_{name}.parquet")}


@pytest.mark.parametrize("change, truth_year, message", [
    ("all_zero", 2022, "lacks complete promoted Tessera v2 embeddings: all_zero"),
    ("tessera_year", 2018, "lacks complete promoted Tessera v2 embeddings: tessera_year"),
    (None, 2018, "LUCAS crop year and tile year differ"),
])
def test_a_holdout_tile_in_the_validation_split_is_checked_as_holdout(prepared, tmp_path, change, truth_year,
                                                                      message):
    """The loader's split may put a holdout tile in validation: its defects and truth years still refuse."""
    inputs, _, _ = prepared
    assert bucket("synthetic_val19.npz") < 10
    sound = with_truth(inputs, tmp_path, "sound", protected=rows("synthetic_val19", 300))
    assert reprepare(sound, tmp_path, "sound_bundle")["splits"]["val"] == ["synthetic_val19"]
    bound = with_truth(inputs, tmp_path, "bound", protected=rows("synthetic_val19", 300, year=truth_year))
    path = Path(inputs["data_dir"]) / "synthetic_val19.npz"
    if change == "all_zero":
        save_tile(path, 2, tessera=np.zeros((128, 64, 64), np.float16))
    elif change == "tessera_year":
        save_tile(path, 2, tessera_year=2021)
    with pytest.raises(ValueError, match=message):
        reprepare(bound, tmp_path, "refused")
    assert not (tmp_path / "refused").exists()


@pytest.mark.parametrize("change", ["unreadable", "missing_key"])
def test_prepare_refuses_an_unreadable_or_missing_embedding_on_a_validation_tile(prepared, tmp_path, change):
    """The evaluator reads every validation tile (accepted by Tobias, 2026-12-14)."""
    inputs, _, _ = prepared
    path = Path(inputs["data_dir"]) / "synthetic_val19.npz"
    if change == "unreadable":
        truncated_npz(path)
    else:
        save_tile(path, 2, drop=("tessera",))
    with pytest.raises(ValueError, match=f"lacks complete promoted Tessera v2 embeddings: {change}"):
        reprepare(inputs, tmp_path, "refused")
    assert not (tmp_path / "refused").exists()


@pytest.mark.parametrize("defect", ["all_zero", "year_unresolved"])
def test_head_rows_on_a_defect_tile_are_excluded_and_counted(prepared, tmp_path, monkeypatch, defect):
    """A second training tile carries all 11 crops; on a defect it leaves the head and is
    counted, and an unresolved year does not trip the crop-year check."""
    inputs, _, _ = prepared
    extra = train_side_name("synthetic_head")
    change = {"tessera": np.zeros((128, 64, 64), np.float16)} if defect == "all_zero" else {"drop": ("year",)}
    add_student_tile(inputs, extra, 5, **change)
    monkeypatch.setattr(pilot, "control_train_tile_range", lambda: (4, 4))
    bound = with_truth(inputs, tmp_path, "head", head=rows(extra, 200))
    cohort = write_cohort(tmp_path, "head", ["synthetic_train1", "synthetic_hold", "synthetic_2023", extra],
                          ["synthetic_val19"])
    manifest = reprepare({**bound, "cohort": cohort}, tmp_path, "excluded")
    assert manifest["tessera_defects"]["tiles"]["train"][defect] == [extra]
    assert manifest["counts"]["head_rows_excluded_on_tessera_defects"] == {"2022": 11}
    assert manifest["counts"]["head_rows_by_year"] == {"2022": 11}
    head = pd.read_parquet(manifest["indices"]["train.parquet"]["path"])
    assert set(head.tile_name) == {"synthetic_train1"}


def test_declared_tessera_defects_are_the_codes():
    declared = json.loads((ROOT / "config/r5_tessera_pilot.json").read_text())["tessera_defects"]
    assert declared["reported"] == list(pilot.REPORTED_DEFECTS)
    assert pilot.UNREADABLE_ERRORS == (EOFError, zipfile.BadZipFile)
    assert all(error.__name__ in declared["unreadable"] for error in pilot.UNREADABLE_ERRORS)
    assert "OSError" not in declared["unreadable"]


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root reads a mode-000 file")
def test_a_tile_the_job_cannot_read_surfaces_and_is_never_reported(prepared, tmp_path):
    """A permission error is the environment's fault, not a TESSERA defect (on ice the
    count pod's uid 2000 could not read a tile the uid-0 Jobs read)."""
    inputs, _, _ = prepared
    path = Path(inputs["data_dir"]) / "synthetic_2023.npz"
    path.chmod(0)
    try:
        for kind in pilot.TILE_KINDS:
            with pytest.raises(PermissionError):
                pilot.validate_tile(path, kind=kind, crop_years=set())
        with pytest.raises(PermissionError):
            reprepare(inputs, tmp_path, "refused")
    finally:
        path.chmod(0o644)
    assert not (tmp_path / "refused").exists()


def test_real_cpu_extraction_fit_dense_overlay_readback(prepared, tmp_path):
    _, _, manifest = prepared
    result = pilot.produce(manifest, tmp_path / "produced", "cpu")
    assert result["state"] == "sidecars_produced_not_training_approved"
    assert set(result["training_labels"]) == {"synthetic_train1", "synthetic_2023"}
    assert list(result["validation_labels"]) == ["synthetic_val19"]
    assert result["label_treatment"] == {"lucas_years": [2018, 2022], "treated": {"2022": 1},
                                         "copied": {"2023": 1}, "copied_with_tessera_defect": {}}
    # A training tile of a year without a LUCAS survey keeps the control's labels, byte for byte.
    assert (Path(result["training_labels"]["synthetic_2023"]["path"]).read_bytes()
            == Path(manifest["inventory"]["synthetic_2023"]["label"]["path"]).read_bytes())
    assert not (tmp_path / "produced/labels/synthetic_hold.npz").exists()
    # Validation labels are the control's own bytes, not pseudo-labels.
    assert (Path(result["validation_labels"]["synthetic_val19"]["path"]).read_bytes()
            == Path(manifest["inventory"]["synthetic_val19"]["label"]["path"]).read_bytes())
    original_path = manifest["inventory"]["synthetic_train1"]["label"]["path"]
    output_path = result["training_labels"]["synthetic_train1"]["path"]
    with np.load(original_path) as before, np.load(output_path) as after:
        for key in before.files:
            if key != "label":
                np.testing.assert_array_equal(before[key], after[key])
        allowed = np.zeros((64, 64), bool)
        allowed[4:-4, 4:-4] = np.isin(before["label"][4:-4, 4:-4], pilot.CROP_CLASSES)
        np.testing.assert_array_equal(before["label"][~allowed], after["label"][~allowed])
        assert np.any(before["label"][allowed] != after["label"][allowed])
        assert np.isin(after["label"][allowed], pilot.CROP_CLASSES).all()
    features = pd.read_parquet(result["features"]["path"])
    assert len(features) == 11 and len([c for c in features if c.startswith("f")]) == 128


@pytest.mark.parametrize("change", ["year", "defect"])
def test_produce_refuses_head_rows_off_a_defect_free_lucas_year_tile(prepared, tmp_path, change):
    _, _, manifest = prepared
    tampered = deepcopy(manifest)
    if change == "year":
        tampered["inventory"]["synthetic_train1"]["year"] = 2023
    else:
        tampered["inventory"]["synthetic_train1"]["tessera_defects"] = ["all_zero"]
    with pytest.raises(ValueError, match="head rows lie off a defect-free LUCAS-year tile"):
        pilot.produce(tampered, tmp_path / "produced", "cpu")
    assert not (tmp_path / "produced").exists()


@pytest.mark.parametrize("change", ["other_sha", "other_artifact"])
def test_produce_refuses_a_teacher_that_is_not_the_control(prepared, tmp_path, monkeypatch, change):
    _, _, manifest = prepared
    if change == "other_sha":
        monkeypatch.setattr(pilot, "CONTROL_CHECKPOINT_SHA256", R4_SHA256)
    else:
        manifest = dict(manifest, roles=dict(manifest["roles"], teacher=dict(
            manifest["roles"]["teacher"], sha256=R4_SHA256)))
    with pytest.raises(ValueError, match="teacher must be the bound IM-023 TESSERA control"):
        pilot.produce(manifest, tmp_path / "produced", "cpu")
    assert not (tmp_path / "produced").exists()


def test_teacher_and_evaluations_require_the_controls_aux_order(prepared, tmp_path, monkeypatch):
    from scripts import run_r5_tessera as runner
    inputs, out, bundle = prepared
    shuffled = (*EXPECTED_R4_AUX[1:], EXPECTED_R4_AUX[0])
    other = synthetic_checkpoint(tmp_path / "shuffled" / "best_model.pt", seed=3, aux=shuffled)
    with pytest.raises(ValueError, match="aux channels differ"):
        runner._evaluate_checkpoint(bundle, pilot.identity(other), {"arm": "x"}, tmp_path / "eval",
                                    bundle_sha256="0" * 64, runtime={}, device="cpu")
    rebound = reprepare(inputs, tmp_path, "shuffled_bundle",
                        **bind_control(monkeypatch, other, completed_log(other.parent)))
    with pytest.raises(ValueError, match="control's ordered aux channels"):
        pilot.produce(rebound, tmp_path / "produced", "cpu")


def test_control_footprints_include_tiles_r5_leaves_out(prepared, tmp_path, monkeypatch):
    """synthetic_other_year is a control training tile that R5 leaves out (it shares point IDs
    with the protected set) and that prepare never inventories: its footprint comes from
    tile_bbox. Placed over synthetic_val19's protected points, it puts them inside the
    control's footprints only; truncated, it has no footprint and is counted."""
    inputs, _, _ = prepared
    assert bucket("synthetic_other_year.npz") >= 10   # the loader's training side
    add_student_tile(inputs, "synthetic_other_year", 2)   # same place as synthetic_val19
    monkeypatch.setattr(pilot, "control_train_tile_range", lambda: (4, 4))
    bound = with_truth(inputs, tmp_path, "val_points", protected=rows("synthetic_val19", 300))
    cohort = write_cohort(tmp_path, "other_year", ["synthetic_train1", "synthetic_hold", "synthetic_2023",
                                                   "synthetic_other_year"], ["synthetic_val19"])
    manifest = reprepare({**bound, "cohort": cohort}, tmp_path, "control_counts")
    assert "synthetic_other_year" in manifest["forbidden_tiles"]
    assert "synthetic_other_year" not in manifest["inventory"]
    assert manifest["counts"]["protected_points_in_training_footprints"] == 0
    assert manifest["counts"]["protected_points_in_control_training_footprints"] == 22
    assert manifest["counts"]["control_training_tiles_without_footprint"] == 0
    truncated_npz(Path(inputs["data_dir"]) / "synthetic_other_year.npz")
    manifest = reprepare({**bound, "cohort": cohort}, tmp_path, "control_counts_truncated")
    assert manifest["counts"]["protected_points_in_control_training_footprints"] == 11
    assert manifest["counts"]["control_training_tiles_without_footprint"] == 1
    save_tile(Path(inputs["data_dir"]) / "synthetic_other_year.npz", 2, drop=("easting", "northing"))
    with pytest.raises(ValueError, match="lacks geometry"):
        reprepare({**bound, "cohort": cohort}, tmp_path, "refused")
    assert not (tmp_path / "refused").exists()


def test_evaluation_scores_every_protected_point_and_the_clean_subset(prepared, tmp_path):
    """Points inside a training footprint count in crop_confusion only; an unflagged
    holdout index refuses before any inference."""
    from scripts import run_r5_tessera as runner
    inputs, _, _ = prepared
    save_tile(Path(inputs["data_dir"]) / "synthetic_hold.npz", 1, easting=100)
    bound = with_truth(inputs, tmp_path, "outside", protected=rows("synthetic_val19", 300))
    bundle = reprepare(bound, tmp_path, "inside_bundle")
    runtime = {"image": "synthetic-cpu-fixture", "source_git_sha": "test-only"}
    record = runner.evaluate_baseline(bundle, tmp_path / "eval", bundle_sha256="0" * 64,
                                      runtime=runtime, device="cpu")
    every, clean = np.asarray(record["crop_confusion"]), np.asarray(record["crop_confusion_clean"])
    assert every.sum() == 22 and clean.sum() == 11 and (clean <= every).all()
    predictions = pd.read_parquet(tmp_path / "eval/crop_predictions.parquet")
    assert set(predictions.tile_name[predictions.in_training_footprint]) == {"synthetic_hold"}
    holdout = pd.read_parquet(bundle["indices"]["holdout.parquet"]["path"])
    outside = holdout[~holdout.in_training_footprint].sort_values(pilot.KEYS)
    assert record["crop_clean_keys_sha256"] == pilot.digest(
        outside[[*pilot.KEYS, "Year", "row", "col"]].to_json(orient="records").encode())
    for change in ("dropped", "int8"):
        unflagged = tmp_path / f"unflagged_{change}.parquet"
        (holdout.drop(columns="in_training_footprint") if change == "dropped"
         else holdout.astype({"in_training_footprint": "int8"})).to_parquet(unflagged, index=False)
        tampered = dict(bundle, indices=dict(bundle["indices"], **{"holdout.parquet": pilot.identity(unflagged)}))
        with pytest.raises(ValueError, match="must flag each protected point"):
            runner.evaluate_baseline(tampered, tmp_path / f"eval_{change}", bundle_sha256="0" * 64,
                                     runtime=runtime, device="cpu")
        assert not (tmp_path / f"eval_{change}").exists()


def score_pair():
    """A control record and a trained R5 record over the same evaluation."""
    cm = np.zeros((28, 28), np.int64)
    for c in pilot.CROP_CLASSES:
        cm[c, c], cm[c, 0] = 9, 1
    # Outside every training footprint: seven correct points per crop. The other two
    # correct points and the one error lie inside a footprint.
    clean = np.zeros((28, 28), np.int64)
    clean[list(pilot.CROP_CLASSES), list(pilot.CROP_CLASSES)] = 7
    base = {"schema": pilot.SCHEMA, "embedding_source": pilot.TESSERA_SOURCE,
            "metric_version": pilot.SEGMENTATION_METRIC_VERSION, "device": pilot.DEVICE,
            "crop_confusion": cm.tolist(), "crop_confusion_clean": clean.tolist(),
            "lulc_confusion": np.eye(28, dtype=int).tolist()}
    for field in pilot.EVALUATION_IDENTITY_FIELDS:
        base[field] = pilot.digest(field.encode())
    control = dict(base, arm="im023_control", training_mode="baseline",
                   checkpoint={"sha256": pilot.CONTROL_CHECKPOINT_SHA256})
    checkpoint = {"sha256": "b" * 64}
    trained = {"state": "training_complete", "problems": [],
               "recipe_differences": ["checkpoint_dir"], "checkpoint": checkpoint}
    r5 = deepcopy(dict(base, arm="r5", training_mode="train", checkpoint=checkpoint,
                       training_cohort_sha256=pilot.digest(b"r5-cohort"),
                       training_manifest={"canonical_sha256": pilot.digest(pilot.json_bytes(trained)),
                                          "manifest": trained}))
    r5["crop_confusion"][11][11] += 1
    r5["crop_confusion"][11][0] -= 1
    return control, r5


def test_acceptance_uses_fixed_success_criterion():
    control, r5 = score_pair()
    assert pilot.compare(control, r5)["passed"]
    r5["crop_confusion"] = control["crop_confusion"]
    assert not pilot.compare(control, r5)["passed"]  # strict improvement required
    control, r5 = score_pair()
    r5["lulc_confusion"][1][1] = 0
    r5["lulc_confusion"][1][0] = 1
    assert not pilot.compare(control, r5)["passed"]


def test_acceptance_reports_the_clean_subset_beside_the_fixed_criterion():
    """Crop accuracy outside training footprints is reported; the criterion uses every point."""
    control, r5 = score_pair()
    assert pilot.compare(control, r5)["crop_accuracy_delta_clean"] == 0   # R5 fixed an inside error
    # R5 also fixes a second inside error but misses one point outside every footprint.
    for key, cells in (("crop_confusion", ((13, 13, 1), (13, 0, -1), (12, 12, -1), (12, 0, 1))),
                       ("crop_confusion_clean", ((12, 12, -1), (12, 0, 1)))):
        for row, col, change in cells:
            r5[key][row][col] += change
    result = pilot.compare(control, r5)
    assert result["passed"] and result["crop_accuracy_delta"] == pytest.approx(1 / 110)
    assert result["crop_accuracy_delta_clean"] == pytest.approx(-1 / 77)
    assert result["scores"]["im023_control"]["crop_accuracy_clean"] == 1.0


@pytest.mark.parametrize("change, message", [
    ("superset", "subset of all protected points"),
    ("support", "different target support"),
    ("missing_crop", "crop_confusion_clean must cover all 11 crops"),
])
def test_acceptance_refuses_an_inconsistent_clean_confusion(change, message):
    control, r5 = score_pair()
    if change == "superset":
        for record in (control, r5):
            record["crop_confusion_clean"][13][0] += 5
    elif change == "support":
        r5["crop_confusion_clean"][13][13] -= 1
    else:
        for record in (control, r5):
            record["crop_confusion_clean"][14] = [0] * 28
    with pytest.raises(ValueError, match=message):
        pilot.compare(control, r5)


def lulc_drop(control, r5, moved: int, per_class: int) -> dict:
    baseline = np.eye(28, dtype=np.int64) * per_class
    treatment = baseline.copy()
    for c in range(1, 28):
        treatment[c, c] = per_class - moved
        treatment[c, 0] = moved
    control["lulc_confusion"], r5["lulc_confusion"] = baseline.tolist(), treatment.tolist()
    return pilot.compare(control, r5)


def test_acceptance_accepts_exact_half_point_boundary():
    result = lulc_drop(*score_pair(), moved=10, per_class=2000)
    assert result["passed"] and result["lulc_miou_delta"] == pytest.approx(-0.005)


def test_acceptance_refuses_a_drop_just_past_the_boundary():
    result = lulc_drop(*score_pair(), moved=51, per_class=10000)
    assert result["lulc_miou_delta"] == pytest.approx(-0.0051) and result["crop_accuracy_delta"] > 0
    assert not result["passed"]


@pytest.mark.parametrize("field", pilot.EVALUATION_IDENTITY_FIELDS)
def test_acceptance_rejects_unmatched_samples_masks_labels(field):
    control, r5 = score_pair()
    r5[field] = "a" * 64
    with pytest.raises(ValueError, match=field):
        pilot.compare(control, r5)
    control, r5 = score_pair()
    del control[field]
    with pytest.raises(ValueError, match=field):
        pilot.compare(control, r5)


@pytest.mark.parametrize("change", ["r5_probe", "r5_baseline", "control_trained",
                                    "r4_control_arm", "swapped"])
def test_acceptance_rejects_probes_and_wrong_arms(change):
    control, r5 = score_pair()
    if change == "r5_probe":
        r5["training_mode"] = "probe"
    elif change == "r5_baseline":
        r5["training_mode"] = "baseline"
    elif change == "control_trained":
        control["training_mode"] = "train"
    elif change == "r4_control_arm":
        control["arm"] = "r4_control"
    else:
        control, r5 = r5, control
    with pytest.raises(ValueError, match="arm, training mode"):
        pilot.compare(control, r5)


def test_acceptance_requires_the_pinned_control_checkpoint():
    control, r5 = score_pair()
    control["checkpoint"] = {"sha256": R4_SHA256}
    with pytest.raises(ValueError, match="IM-023 TESSERA control"):
        pilot.compare(control, r5)
    del control["checkpoint"]
    with pytest.raises(ValueError, match="IM-023 TESSERA control"):
        pilot.compare(control, r5)


@pytest.mark.parametrize("arm", ["control", "r5"])
def test_acceptance_requires_cuda_evaluations(arm):
    control, r5 = score_pair()
    (control if arm == "control" else r5)["device"] = "cpu"
    with pytest.raises(ValueError, match="evaluations must run on cuda"):
        pilot.compare(control, r5)


@pytest.mark.parametrize("change", ["state", "problems", "recipe", "checkpoint",
                                    "control_checkpoint", "canonical"])
def test_acceptance_checks_the_embedded_training_manifest(change):
    control, r5 = score_pair()
    trained = r5["training_manifest"]["manifest"]
    if change == "state":
        trained["state"] = "probe_complete"
    elif change == "problems":
        trained["problems"] = ["student training did not complete with finite loss"]
    elif change == "recipe":
        trained["recipe_differences"] = ["checkpoint_dir", "lr"]
    elif change == "checkpoint":
        trained["checkpoint"] = {"sha256": "c" * 64}
    elif change == "control_checkpoint":
        r5["checkpoint"] = trained["checkpoint"] = {"sha256": pilot.CONTROL_CHECKPOINT_SHA256}
    if change != "canonical":
        r5["training_manifest"]["canonical_sha256"] = pilot.digest(pilot.json_bytes(trained))
    else:
        trained["problems"] = ["edited after the run"]
    with pytest.raises(ValueError, match="clean completed training"):
        pilot.compare(control, r5)


def test_acceptance_rejects_historical_v1_and_support_mismatch():
    control, r5 = score_pair()
    control["embedding_source"] = "old-v1"
    with pytest.raises(ValueError, match="embedding"):
        pilot.compare(control, r5)
    control, r5 = score_pair()
    r5["crop_confusion"][11][11] += 1
    with pytest.raises(ValueError, match="support"):
        pilot.compare(control, r5)


def test_crop_border_and_raw_sjv_metadata_remain_unchanged(monkeypatch):
    monkeypatch.setattr(pilot, "TILE_SIZE", 12)
    monkeypatch.setattr(pilot, "IMAGE_SIZE", 4)
    labels = np.full((12, 12), 11, dtype=np.uint8)
    mask = np.ones((12, 12), dtype=np.uint8)
    mask[5, 5] = 0
    original = {"label": labels, "label_mask": mask, "forest_head_sha": np.str_("keep")}
    result = pilot.crop_overlay(original, np.full((4, 4), 12, dtype=np.uint8))
    assert result["label"][5, 5] == 12  # label_mask stores SJV codes, not validity
    assert result["label"][4, 4] == 12
    np.testing.assert_array_equal(result["label"][:4], labels[:4])
    np.testing.assert_array_equal(original["label"], labels)
    np.testing.assert_array_equal(result["label_mask"], mask)
    assert result["forest_head_sha"] == "keep"


def test_experiment_declaration_matches_executable_contract():
    from scripts import run_r5_tessera as runner
    from imint.schema.unified_schema import NUM_CLASSES_BEFORE_BARRBLANDSKOG
    declaration = json.loads((ROOT / "config/r5_tessera_pilot.json").read_text())
    assert declaration["schema"] == pilot.SCHEMA
    assert declaration["embedding_source"] == pilot.TESSERA_SOURCE
    assert declaration["metric_version"] == pilot.SEGMENTATION_METRIC_VERSION
    assert declaration["crop_classes"] == list(pilot.CROP_CLASSES)
    assert declaration["image_size"] == pilot.IMAGE_SIZE
    assert declaration["tile_size"] == pilot.TILE_SIZE
    assert declaration["queue_integration"] == "none"
    assert declaration["success"] == {"crop_accuracy_delta_strictly_above": 0.0,
                                      "max_lulc_miou_drop": 0.005}
    comparison, student = declaration["comparison"], declaration["student"]
    assert comparison["baseline_arm"] == pilot.BASELINE_ARM
    assert comparison["treatment_arm"] == student["arm"] == pilot.TREATMENT_ARM
    assert comparison["evaluation_device"] == student["device"] == pilot.DEVICE == "cuda"
    baseline = comparison["baseline_checkpoint"]
    assert baseline["sha256"] == pilot.CONTROL_CHECKPOINT_SHA256
    assert baseline["training_log_sha256"] == pilot.CONTROL_TRAINING_LOG_SHA256
    assert baseline["path"] == f"{runner.CONTROL_CHECKPOINT_DIR}/best_model.pt"
    assert baseline["training_log"] == f"{runner.CONTROL_CHECKPOINT_DIR}/training_log.json"
    assert baseline["producer"] == student["recipe_job"] == str(CONTROL_JOB.relative_to(ROOT))
    assert student["epochs"] == runner.CONTROL_EPOCHS
    assert tuple(student["aux_channel_names"]) == pilot.AUX_CHANNEL_NAMES == EXPECTED_R4_AUX
    assert pilot.training_tile_policies() == {"frame_2016": "report"}
    assert pilot.lucas_years() == {2018, 2022} and "2026-12-10" in declaration["lucas_years"]["decision"]
    assert "2026-12-10" in declaration["training_tile_checks"]["frame_2016"]["decision"]
    assert "R5-piloten" in (ROOT / "CLAUDE.md").read_text()  # the repo rule points at the exception
    # The control is the teacher too (Tobias 2026-12-10); R4 is neither.
    assert "teacher" in baseline["role"] and "comparison.baseline_checkpoint" in declaration["head"]["teacher"]
    assert R4_SHA256 not in json.dumps(declaration)
    # R4's 28-class vocabulary, not the current schema's (class 28 came later).
    assert declaration["num_classes"] == retrain.VARIANTS["control"][0] == NUM_CLASSES_BEFORE_BARRBLANDSKOG


def test_student_recipe_is_the_controls_but_labels_and_output():
    """R5's train_unified.py arguments against the control job's, flag for flag."""
    from scripts import run_r5_tessera as runner
    yaml = pytest.importorskip("yaml")
    roots = {"data_dir": retrain.PATHS["data_dir"], "frac_dir": retrain.PATHS["frac_dir"]}
    student = flags(runner.student_args(roots, Path("/r5/labels"), Path("/r5/r5_student"),
                                        epochs=runner.CONTROL_EPOCHS))
    control = flags(retrain.train_args(runner.CONTROL_VARIANT, runner.CONTROL_EPOCHS,
                                       runner.CONTROL_CHECKPOINT_DIR, retrain.PATHS))
    differing = {k for k in student.keys() | control.keys() if student.get(k) != control.get(k)}
    declared = json.loads((ROOT / "config/r5_tessera_pilot.json").read_text())["student"]
    assert differing == set(declared["differs_from_control_only_in"]) == {"--label-dir", "--checkpoint-dir"}
    assert student["--label-dir"] == "/r5/labels"
    assert control["--label-dir"] == retrain.PATHS["r2_label_dir"]
    assert "--class-stats" not in student  # <data_dir>/class_stats.json, as the control
    # The control job ran exactly that variant, epoch count and output.
    run = yaml.safe_load(CONTROL_JOB.read_text())["spec"]["template"]["spec"]["containers"][0]["command"][-1]
    assert (f'"$RETRAIN" --variant {runner.CONTROL_VARIANT} --epochs {runner.CONTROL_EPOCHS} '
            f'--checkpoint-dir {runner.CONTROL_CHECKPOINT_DIR}') in run
    # Probe and training write under distinct run ids, never the generic "checkpoints".
    assert set(runner.STUDENT_RUN.values()) == {"r5_student_probe", "r5_student"}


def test_training_code_is_the_controls_source():
    from scripts import run_r5_tessera as runner
    source = json.loads((ROOT / "config/r5_tessera_pilot.json").read_text())["control_source"]
    assert source["git_sha"] == "59bd048e71fd4fa1653ee7f477f21e33084a093c"
    assert {"scripts/train_unified.py", "scripts/im023_retrain.py", "imint/metrics.py",
            "imint/training/trainer.py", "imint/training/unified_dataset.py", "imint/__init__.py",
            "imint/config/env.py", "imint/fetch.py", "imint/tile_grid.py", "imint/utils.py",
            "imint/job.py", "imint/analyzers/__init__.py", "imint/analyzers/base.py",
            "imint/analyzers/nmd.py"} <= set(source["files"])
    assert set(source["directories"]) == {"imint/training", "imint/fm", "imint/schema"}
    assert all(pilot.SHA.fullmatch(sha256) for sha256 in source["files"].values())
    assert runner.verify_control_source is pilot.verify_control_source


def pinned_tree(tmp_path: Path, monkeypatch) -> Path:
    """A small source tree with a declaration pinning it, independent of the live tree."""
    root = tmp_path / "source"
    contents = {"scripts/train_unified.py": "MAIN = 1\n", "imint/fetch.py": "FETCH = 1\n",
                "imint/training/trainer.py": "TRAINER = 1\n", "imint/fm/registry.py": "FM = 1\n",
                "imint/schema/unified_schema.py": "SCHEMA = 1\n"}
    for relative, text in contents.items():
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_text(text)
    declaration = tmp_path / "declaration.json"
    declaration.write_text(json.dumps({"control_source": {
        "git_sha": "0" * 40, "directories": ["imint/training", "imint/fm", "imint/schema"],
        "files": {relative: pilot.identity(root / relative)["sha256"] for relative in contents}}}))
    monkeypatch.setattr(pilot, "DECLARATION", declaration)
    return root


def test_changed_or_added_training_code_is_refused(tmp_path, monkeypatch):
    root = pinned_tree(tmp_path, monkeypatch)
    pilot.verify_control_source(root)
    (root / "imint/training/extra.py").write_text("")
    with pytest.raises(ValueError, match="imint/training holds other files"):
        pilot.verify_control_source(root)
    (root / "imint/training/extra.py").unlink()
    (root / "imint/fetch.py").write_text("FETCH = 2\n")  # an imported module outside the directories
    with pytest.raises(ValueError, match="imint/fetch.py differs"):
        pilot.verify_control_source(root)
    (root / "imint/fetch.py").unlink()
    with pytest.raises(ValueError, match="imint/fetch.py differs"):
        pilot.verify_control_source(root)


def test_a_changed_pinned_file_makes_produce_and_train_arm_refuse(prepared, tmp_path, monkeypatch):
    """The runtime guard, on a pinned fixture tree: intact passes, changed refuses."""
    from scripts import run_r5_tessera as runner
    _, _, bundle = prepared
    root = pinned_tree(tmp_path, monkeypatch)
    for module in (pilot, runner):
        monkeypatch.setattr(module, "verify_control_source", lambda: REAL_VERIFY(root))
    pilot.verify_control_source()  # the intact fixture tree is accepted
    (root / "imint/training/trainer.py").write_text("TRAINER = 2\n")
    with pytest.raises(ValueError, match="imint/training/trainer.py differs"):
        pilot.produce(bundle, tmp_path / "produced", "cpu")
    with pytest.raises(ValueError, match="imint/training/trainer.py differs"):
        runner.train_arm(bundle, {}, tmp_path / "probe", device="cpu", probe=True,
                         bundle_sha256="0" * 64, runtime={})
    assert not (tmp_path / "produced").exists() and not (tmp_path / "probe").exists()


def test_declared_hardware_is_the_control_jobs():
    yaml = pytest.importorskip("yaml")
    pod = yaml.safe_load(CONTROL_JOB.read_text())["spec"]["template"]["spec"]
    hardware = json.loads((ROOT / "config/r5_tessera_pilot.json").read_text())["student"]["hardware"]
    resources = pod["containers"][0]["resources"]
    assert resources["requests"] == resources["limits"] == {
        "cpu": hardware["cpu"], "memory": hardware["memory"], "nvidia.com/gpu": str(hardware["gpus"])}
    assert pod["nodeSelector"] == {"accelerator": hardware["accelerator"]}
    excluded = pod["affinity"]["nodeAffinity"]["requiredDuringSchedulingIgnoredDuringExecution"]
    assert excluded["nodeSelectorTerms"][0]["matchExpressions"][0]["values"] == hardware["excluded_nodes"]
    assert pod["activeDeadlineSeconds"] == hardware["pod_deadline_seconds"]
    shm = next(v for v in pod["volumes"] if v["name"] == "dshm")
    assert shm["emptyDir"]["sizeLimit"] == hardware["shm"]


def test_cohort_problems_compare_the_resolved_counts():
    from scripts import run_r5_tessera as runner
    bundle = {"splits": {"train": ["a", "b"], "val": ["c"]}}
    assert runner.resolved_cohort("x\n  Train: 7 tiles, Val: 3 tiles\ny") == [(7, 3)]
    assert runner.cohort_problems("  Train: 2 tiles, Val: 1 tiles\n", bundle) == []
    for stdout in ("  Train: 1 tiles, Val: 1 tiles\n", "  Train: 2 tiles, Val: 0 tiles\n", "no dataset line"):
        assert runner.cohort_problems(stdout, bundle) == ["train_unified resolved a different cohort than the bundle"]


def test_recipe_problems_allow_epochs_only_for_the_probe():
    from scripts import run_r5_tessera as runner
    control = {"epochs": 30, "lr": 1e-4, "checkpoint_dir": "/c"}
    probe = {"epochs": 1, "lr": 1e-4, "checkpoint_dir": "/p"}
    assert runner.recipe_problems(probe, control, probe=True) == []
    assert runner.recipe_problems(probe, control, probe=False) == [
        "R5's recipe diverges from the control's: ['epochs']"]
    assert runner.recipe_problems(dict(probe, lr=2e-4), control, probe=True) == [
        "R5's recipe diverges from the control's: ['lr']"]
    assert runner.recipe_problems({**control, "seed": 7}, control, probe=False) == [
        "R5's recipe diverges from the control's: ['seed']"]


def test_validate_probe_binds_train_to_its_probe():
    from scripts import run_r5_tessera as runner
    produced = {"state": "sidecars_produced_not_training_approved"}
    args = ["--lr", "1e-4", "--epochs", "30", "--checkpoint-dir", "/r5/r5_student"]
    probe = {"schema": pilot.SCHEMA, "mode": "probe", "state": "probe_complete", "problems": [],
             "bundle_sha256": "a" * 64, "runtime": {"image": "i"},
             "production": {"canonical_sha256": pilot.digest(pilot.json_bytes(produced))},
             "train_unified_args": ["--lr", "1e-4", "--epochs", "1", "--checkpoint-dir", "/p/r5_student_probe"]}
    common = dict(bundle_sha256="a" * 64, runtime={"image": "i"}, produced=produced)
    runner.validate_probe(probe, args, **common)
    for change in ({"state": "refused"}, {"problems": ["x"]}, {"mode": "train"},
                   {"bundle_sha256": "b" * 64}, {"runtime": {"image": "j"}},
                   {"production": {"canonical_sha256": "c" * 64}},
                   {"train_unified_args": ["--lr", "2e-4", "--epochs", "1"]}):
        with pytest.raises(ValueError, match="probe_complete manifest"):
            runner.validate_probe({**probe, **change}, args, **common)


def test_training_and_evaluation_refuse_anything_but_cuda(prepared, tmp_path, monkeypatch):
    from scripts import run_r5_tessera as runner
    _, out, bundle = prepared
    monkeypatch.setattr(pilot, "DEVICE", "cuda")
    with pytest.raises(ValueError, match="trains on cuda only"):
        runner.train_arm(bundle, {}, tmp_path / "probe", device="cpu", probe=True,
                         bundle_sha256="0" * 64, runtime={})
    with pytest.raises(ValueError, match="evaluation runs on cuda only"):
        runner.evaluate_baseline(bundle, tmp_path / "control_eval", bundle_sha256="0" * 64,
                                 runtime={}, device="cpu")
    assert not (tmp_path / "probe").exists() and not (tmp_path / "control_eval").exists()


def test_train_needs_a_probe_manifest_and_probe_takes_none(prepared, tmp_path):
    from scripts import run_r5_tessera as runner
    _, _, bundle = prepared
    for probe, manifest in ((False, None), (True, {"state": "probe_complete"})):
        with pytest.raises(ValueError, match="probe's manifest"):
            runner.train_arm(bundle, {}, tmp_path / "run", device="cpu", probe=probe,
                             bundle_sha256="0" * 64, runtime={}, probe_manifest=manifest)
    assert not (tmp_path / "run").exists()


def test_train_arm_and_produce_refuse_drifted_training_code(prepared, tmp_path, monkeypatch):
    from scripts import run_r5_tessera as runner
    _, _, bundle = prepared

    def drifted(*_args, **_kwargs):
        raise ValueError("imint/training/trainer.py differs from the control's source")
    # train_arm looks the check up in its own module; patch the function there.
    monkeypatch.setattr(runner, "verify_control_source", drifted)
    with pytest.raises(ValueError, match="differs from the control's source"):
        runner.train_arm(bundle, {}, tmp_path / "probe", device="cpu", probe=True,
                         bundle_sha256="0" * 64, runtime={})
    monkeypatch.setattr(pilot, "verify_control_source", drifted)
    with pytest.raises(ValueError, match="differs from the control's source"):
        pilot.produce(bundle, tmp_path / "produced", "cpu")
    assert not (tmp_path / "probe").exists() and not (tmp_path / "produced").exists()


def test_train_refuses_an_incomplete_probe_before_creating_its_output(prepared, tmp_path):
    from scripts import run_r5_tessera as runner
    _, out, bundle = prepared
    bundle_sha = pilot.identity(out / "manifest.json")["sha256"]
    runtime = {"image": "synthetic-cpu-fixture", "source_git_sha": "test-only"}
    produced = pilot.produce(bundle, tmp_path / "produced", "cpu", runtime=runtime, bundle_sha256=bundle_sha)
    refused_probe = {"schema": pilot.SCHEMA, "mode": "probe", "state": "refused", "problems": ["x"],
                     "bundle_sha256": bundle_sha, "runtime": runtime,
                     "production": {"canonical_sha256": pilot.digest(pilot.json_bytes(produced))},
                     "train_unified_args": []}
    with pytest.raises(ValueError, match="probe_complete manifest"):
        runner.train_arm(bundle, produced, tmp_path / "train", device="cpu", probe=False,
                         bundle_sha256=bundle_sha, runtime=runtime, probe_manifest=refused_probe)
    assert not (tmp_path / "train").exists()


def test_production_checks_validation_bytes_and_runtime(prepared, tmp_path):
    from scripts import run_r5_tessera as runner
    _, out, bundle = prepared
    bundle_sha = pilot.identity(out / "manifest.json")["sha256"]
    runtime = {"image": "synthetic-cpu-fixture", "source_git_sha": "test-only"}
    produced = pilot.produce(bundle, tmp_path / "produced", "cpu", runtime=runtime, bundle_sha256=bundle_sha)
    assert runner.validate_production(bundle, produced, bundle_sha) == tmp_path / "produced/labels"
    # Runtime: the student must run where the producer ran.
    with pytest.raises(ValueError, match="producer runtime"):
        runner.train_arm(bundle, produced, tmp_path / "probe", device="cpu", probe=True,
                         bundle_sha256=bundle_sha, runtime={"image": "other"})
    assert not (tmp_path / "probe").exists()
    # Validation labels: a rewritten copy, even with a matching record, refuses.
    copy = Path(produced["validation_labels"]["synthetic_val19"]["path"])
    with np.load(copy) as z:
        payload = dict(z)
    payload["label"][0, 0] = 3
    np.savez_compressed(copy, **payload)
    tampered = deepcopy(produced)
    tampered["validation_labels"]["synthetic_val19"] = pilot.identity(copy)
    with pytest.raises(ValueError, match="validation labels differ from the control's"):
        runner.validate_production(bundle, tampered, bundle_sha)
    # The same for a training tile outside the LUCAS years.
    copy = Path(produced["training_labels"]["synthetic_2023"]["path"])
    with np.load(copy) as z:
        payload = dict(z)
    payload["label"][0, 0] = 3
    np.savez_compressed(copy, **payload)
    tampered = deepcopy(produced)
    tampered["training_labels"]["synthetic_2023"] = pilot.identity(copy)
    with pytest.raises(ValueError, match="training labels of tiles without a crop relabel"):
        runner.validate_production(bundle, tampered, bundle_sha)


def test_r5_against_the_control_through_one_evaluator(prepared, tmp_path, monkeypatch):
    """A synthetic control trained by the control's recipe; R5 trained by the
    same recipe; both evaluated by one evaluator; the comparison accepts the pair."""
    import torch
    from scripts import run_r5_tessera as runner
    from imint.schema.unified_schema import UNIFIED_CLASSES
    inputs, _, _ = prepared
    recipe_with(monkeypatch, **CPU)
    monkeypatch.setattr(runner, "CONTROL_EPOCHS", 1)
    control_dir = tmp_path / "trained_control"
    control_dir.mkdir()
    runner._run_train_unified(
        retrain.train_args("control", 1, str(control_dir), {**retrain.PATHS, "r2_label_dir": inputs["label_dir"]}),
        control_dir / "train_unified.log")
    # The control trained on the protected-point tile; R5's label gate drops it (below).
    assert runner.resolved_cohort((control_dir / "train_unified.log").read_text()) == [(3, 1)]
    out = tmp_path / "bundle_control"
    bundle = pilot.prepare({**inputs, **bind_control(monkeypatch, control_dir / "best_model.pt")}, out)
    bundle_sha = pilot.identity(out / "manifest.json")["sha256"]
    runtime = {"image": "synthetic-cpu-fixture", "source_git_sha": "test-only"}
    produced = pilot.produce(bundle, tmp_path / "produced", "cpu", runtime=runtime, bundle_sha256=bundle_sha)
    common = dict(device="cpu", bundle_sha256=bundle_sha, runtime=runtime)

    # IMINT_* overrides would change the recipe: refused before training.
    monkeypatch.setenv("IMINT_BATCH_SIZE", "4")
    with pytest.raises(ValueError, match="IMINT_"):
        runner.train_arm(bundle, produced, tmp_path / "env", probe=True, **common)
    monkeypatch.delenv("IMINT_BATCH_SIZE")

    probe = runner.train_arm(bundle, produced, tmp_path / "probe", probe=True, **common)
    trained = runner.train_arm(bundle, produced, tmp_path / "train", probe=False,
                               probe_manifest=probe, **common)
    for run, mode in ((probe, "probe"), (trained, "train")):
        assert run["arm"] == "r5" and run["mode"] == mode and run["completed_epochs"] == 1
        assert run["state"] == ("probe_complete" if mode == "probe" else "training_complete")
        assert run["recipe_differences"] == ["checkpoint_dir"] and run["problems"] == []
        assert [tuple(counts) for counts in run["resolved_cohort"]] == [(2, 1)]
        assert run["production"]["manifest"] == produced
        args = flags(run["train_unified_args"])
        assert args["--label-dir"] == str(tmp_path / "produced/labels")
        assert Path(args["--checkpoint-dir"]).name == runner.STUDENT_RUN[mode]
        checkpoint = torch.load(run["checkpoint"]["path"], weights_only=False)
        assert checkpoint["config"]["enabled_aux_names"] == list(EXPECTED_R4_AUX)
    assert trained["probe_sha256"] == pilot.digest(pilot.json_bytes(probe))
    assert trained["training_tile_checks"] == bundle["training_tile_checks"]
    evaluations = {mode: runner.evaluate_arm(bundle, run, tmp_path / f"{mode}_eval",
                                             bundle_sha256=bundle_sha, runtime=runtime, device="cpu")
                   for mode, run in (("probe", probe), ("train", trained))}
    control = runner.evaluate_baseline(bundle, tmp_path / "control_eval",
                                       bundle_sha256=bundle_sha, runtime=runtime, device="cpu")
    assert control["arm"] == "im023_control" and control["training_mode"] == "baseline"
    assert control["checkpoint"] == pilot.identity(control_dir / "best_model.pt")
    r5 = evaluations["train"]
    for record, name in ((control, "control_eval"), (r5, "train_eval")):
        assert record["device"] == "cpu"
        assert record["vocabulary_sha256"] == pilot.digest(pilot.json_bytes(
            {c: UNIFIED_CLASSES[c] for c in range(28)}))
        assert np.asarray(record["crop_confusion"]).sum() == 11
        assert record["crop_confusion_clean"] == record["crop_confusion"]
        predictions = pd.read_parquet(tmp_path / name / "crop_predictions.parquet")
        assert predictions.in_training_footprint.dtype == bool and not predictions.in_training_footprint.any()
        assert np.asarray(record["lulc_confusion"]).sum() == 56 * 56
        assert (tmp_path / name / "record.json").is_file()
    for field in pilot.EVALUATION_IDENTITY_FIELDS:
        assert control[field] == r5[field] == evaluations["probe"][field], field
    result = pilot.compare(control, r5)  # same evaluation: comparable
    assert set(result["scores"]) == {"im023_control", "r5"} and isinstance(result["passed"], bool)
    with pytest.raises(ValueError, match="training mode"):
        pilot.compare(control, evaluations["probe"])  # a one-epoch probe cannot certify pilot success
    with pytest.raises(ValueError, match="lulc_labels_sha256"):
        pilot.compare(control, dict(r5, lulc_labels_sha256="a" * 64))
    with pytest.raises(FileExistsError):
        runner.evaluate_baseline(bundle, tmp_path / "control_eval",
                                 bundle_sha256=bundle_sha, runtime=runtime, device="cpu")

    # A real recipe change is refused, with its manifest persisted for inspection.
    recipe_with(monkeypatch, **CPU, **{"--lr": "2e-4"})
    with pytest.raises(ValueError, match=r"diverges from the control's: \['lr'\]"):
        runner.train_arm(bundle, produced, tmp_path / "diverged", probe=True, **common)
    refused = json.loads((tmp_path / "diverged/manifest.json").read_text())
    assert refused["state"] == "refused" and refused["recipe_differences"] == ["checkpoint_dir", "lr"]
    with pytest.raises(ValueError, match="training identity"):
        runner.evaluate_arm(bundle, refused, tmp_path / "diverged_eval",
                            bundle_sha256=bundle_sha, runtime=runtime, device="cpu")


def test_baseline_must_be_the_bound_control(prepared, tmp_path, monkeypatch):
    from scripts import run_r5_tessera as runner
    _, out, bundle = prepared
    bundle_sha = pilot.identity(out / "manifest.json")["sha256"]
    monkeypatch.setattr(pilot, "CONTROL_CHECKPOINT_SHA256", "d" * 64)
    with pytest.raises(ValueError, match="IM-023 TESSERA control"):
        runner.evaluate_baseline(bundle, tmp_path / "control_eval", bundle_sha256=bundle_sha,
                                 runtime={}, device="cpu")
    assert not (tmp_path / "control_eval").exists()


@pytest.mark.parametrize("argv, message", [
    (["evaluate-control", "--artifact", "x.json", "--artifact-sha256", "a" * 64], "artifact"),
    (["evaluate-control", "--artifact-sha256", "a" * 64], "artifact"),
    (["train", "--artifact", "x.json"], "artifact"),
    (["evaluate"], "artifact"),
    (["train", "--artifact", "x.json", "--artifact-sha256", "a" * 64], "probe-manifest"),
    (["probe", "--artifact", "x.json", "--artifact-sha256", "a" * 64,
      "--probe-manifest", "p.json", "--probe-manifest-sha256", "a" * 64], "probe-manifest"),
    (["probe", "--artifact", "x.json", "--artifact-sha256", "a" * 64, "--device", "cpu"],
     "invalid choice: 'cpu'"),
])
def test_cli_binds_artifacts_per_stage(argv, message, monkeypatch, capsys):
    """Refused at argument parsing, before any runtime, bundle or model is read."""
    from scripts import run_r5_tessera as runner
    common = ["--bundle", "b.json", "--bundle-sha256", "a" * 64, "--runtime-manifest", "r.json",
              "--source-git-sha", "0" * 40, "--image", "img", "--device", "cuda", "--out", "o"]
    monkeypatch.setattr("sys.argv", ["run_r5_tessera.py", *common, *argv])
    with pytest.raises(SystemExit) as exc:
        runner.main()
    assert exc.value.code == 2 and message in capsys.readouterr().err


def test_runtime_archive_and_ci_include_r5_payload():
    import importlib.util
    spec = importlib.util.spec_from_file_location("pipeline_selector", ROOT / ".github/scripts/select_pipeline_images.py")
    selector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(selector)
    for path in ("scripts/r5_tessera_pilot.py", "scripts/run_r5_tessera.py",
                 "config/r5_tessera_pilot.json", "imint/training/unified_dataset.py",
                 "scripts/im023_retrain.py", "scripts/train_unified.py", "imint/training/trainer.py"):
        for event in ("pull_request", "push"):
            assert selector.select(event, "refs/heads/main", "", [path]) == ["ladder-crop-distill"]
    source = (ROOT / "docker/ladder-crop-distill/prepare_runtime.py").read_text()
    assert '"config",' in source and '"imint",' in source and '"scripts",' in source
    smoke = (ROOT / "docker/ladder-crop-distill/runtime_smoke.py").read_text()
    assert "from scripts import r5_tessera_pilot, run_r5_tessera" in smoke
    assert '_load_script(source_root / "scripts/train_unified.py")' in smoke
    assert "import imint.training.trainer" in smoke
    assert "verify_control_source" not in smoke  # the shared image is not frozen to 59bd048
    workflow = (ROOT / ".github/workflows/build-pipeline-images.yml").read_text()
    assert "cancel-in-progress: ${{ github.event_name != 'push' }}" in workflow


def test_student_aux_matches_the_r4_entrypoint():
    import ast
    assert "--enable-markfukt" in retrain.RECIPE
    # The canonical entrypoint must still enable the other ten aux channels.
    tree = ast.parse((ROOT / "scripts/train_unified.py").read_text())
    call = next(n for n in ast.walk(tree) if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Name) and n.func.id == "TrainingConfig"
                and any(k.arg == "enable_height_channel" for k in n.keywords))
    enabled = {k.arg for k in call.keywords if isinstance(k.value, ast.Constant) and k.value.value is True}
    assert {"enable_height_channel", "enable_volume_channel", "enable_basal_area_channel",
            "enable_diameter_channel", "enable_dem_channel", "enable_vpp_channels"} <= enabled


@pytest.mark.parametrize("change", ["corrupt", "shape", "nonfinite", "range", "mask", "missing"])
def test_invalid_fraction_fails_preparation(prepared, tmp_path, change):
    inputs, _, bundle = prepared
    path = Path(bundle["inventory"]["synthetic_train1"]["fraction"]["path"])
    with np.load(path) as z:
        payload = dict(z)
    if change == "corrupt":
        path.write_bytes(b"corrupt")
    else:
        if change == "shape":
            payload["frac"] = payload["frac"][:, :-1]
        elif change == "nonfinite":
            payload["frac"][0, 0, 0] = np.nan
        elif change == "range":
            payload["frac"][0, 0, 0] = 101
        elif change == "mask":
            payload["frac_unreliable"] = np.full((64, 64), 2, np.uint8)
        else:
            del payload["frac"]
        np.savez_compressed(path, **payload)
    with pytest.raises((ValueError, KeyError)):
        pilot.prepare(inputs, tmp_path / "reprepared")
    assert not (tmp_path / "reprepared").exists()
