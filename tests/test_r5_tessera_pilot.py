"""Synthetic CPU integration and fail-closed checks; no private data or GPUs."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import sys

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
# The local CPU grid, appended last as im023_retrain's arguments after "--".
CPU = ["--patch-size", "56", "--img-size", "56", "--batch-size", "1",
       "--num-workers", "0", "--device", "cpu"]


def rows(tile, offset, *, year=2022):
    return pd.DataFrame([dict(tile_name=tile, point_id=offset + i, row=8 + i,
                              col=10, unified_class=11 + i, Year=year)
                         for i in range(11)])


def population():
    train, hold = rows("synthetic_train", 0), rows("synthetic_hold", 100)
    overlapping = rows("synthetic_other_year", 100, year=2021)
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
    train = train[~((train.tile_name == "synthetic_train") & (train.unified_class == 21))]
    with pytest.raises(ValueError, match="all 11"):
        pilot.exclude_protected(train, hold, source, train.tile_name.unique())


def test_source_truth_drift_fails():
    train, hold, source = population()
    source.loc[0, "unified_class"] = 12
    with pytest.raises(ValueError, match="mismatch"):
        pilot.exclude_protected(train, hold, source, train.tile_name.unique())


def synthetic_checkpoint(path: Path, seed: int) -> Path:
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
                           "n_aux_channels": 11, "enabled_aux_names": list(EXPECTED_R4_AUX),
                           "num_temporal_frames": 1, "enable_tradslag_head": True,
                           "aux_fusion": "gated", "img_size": 56}}, path)
    return path


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    # Same path, model and geometry rules at a small CPU fixture resolution.
    monkeypatch.setattr(pilot, "TILE_SIZE", 64)
    monkeypatch.setattr(pilot, "IMAGE_SIZE", 56)
    train, hold, source = population()
    roots = {key: tmp_path / key for key in ("data_dir", "label_dir", "frac_dir")}
    for root in roots.values():
        root.mkdir()
    rng = np.random.default_rng(42)
    for index, name in enumerate(("synthetic_train", "synthetic_hold", "synthetic_val")):
        np.savez_compressed(roots["data_dir"] / f"{name}.npz",
                            tessera=rng.normal(size=(128, 64, 64)).astype(np.float16),
                            tessera_source=pilot.TESSERA_SOURCE, has_tessera=1,
                            tessera_year=2022, year=2022, has_frame_2016=1,
                            easting=index * 10000, northing=0,
                            spectral=np.ones((24, 64, 64), np.float32) * 0.1)
        label = np.full((64, 64), 11, np.uint8)
        label[20:24] = 2  # forest must survive the crop treatment
        np.savez_compressed(roots["label_dir"] / f"{name}.npz", label=label,
                            parcel_area_ha=np.ones((64, 64), np.float32),
                            label_mask=np.ones((64, 64), np.uint8),
                            custom_provenance=np.str_("synthetic-r4"))
        np.savez_compressed(roots["frac_dir"] / f"{name}.npz",
                            frac=np.ones((4, 64, 64), np.float32) * 25,
                            frac_unreliable=np.zeros((64, 64), bool))
    # The control's cohort ledger, as the data root carries split files.
    # The control trained on synthetic_hold too: it holds protected crop points.
    (roots["data_dir"] / "split_train.txt").write_text("synthetic_train.npz\nsynthetic_hold.npz\n")
    (roots["data_dir"] / "split_val.txt").write_text("synthetic_val.npz\n")
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    for frame, name in ((train, pilot.INDEX_NAME), (hold, pilot.VALIDATOR_HOLDOUT_INDEX_NAME)):
        frame.drop(columns="Year").to_parquet(frozen / name, index=False)
    (frozen / "manifest.json").write_text(json.dumps({"artifacts": {
        name: pilot.identity(frozen / name)["sha256"]
        for name in (pilot.INDEX_NAME, pilot.VALIDATOR_HOLDOUT_INDEX_NAME)}}))
    source.to_parquet(tmp_path / "source.parquet", index=False)
    (tmp_path / "cohort.json").write_text(json.dumps({
        "train": ["synthetic_train", "synthetic_hold", "synthetic_other_year"], "val": ["synthetic_val"]}))
    nfi = tmp_path / "nfi"
    nfi.mkdir()
    pd.DataFrame({"synthetic": [1]}).to_parquet(nfi / "holdout.parquet")
    (nfi / "manifest.json").write_text(json.dumps({"schema": "nfi-fieldtruth-freeze-v1",
        "holdout": {"observations": 1, "sha256": pilot.identity(nfi / "holdout.parquet")["sha256"]}}))
    import torch
    torch.set_num_threads(1)
    control = synthetic_checkpoint(tmp_path / "control" / "best_model.pt", seed=7)
    (control.parent / "training_log.json").write_text(json.dumps({
        "status": "completed", "config": {"backbone_name": "tessera_v1", "num_classes": 28}}))
    # Synthetic stand-in for the pinned IM-023 control, teacher and baseline.
    monkeypatch.setattr(pilot, "CONTROL_CHECKPOINT_SHA256", pilot.identity(control)["sha256"])
    inputs = {"crop_freeze": pilot.identity(frozen / "manifest.json"),
              "source_index": pilot.identity(tmp_path / "source.parquet"),
              "nfi_freeze": pilot.identity(nfi / "manifest.json"),
              "baseline_checkpoint": pilot.identity(control),
              "baseline_training_log": pilot.identity(control.parent / "training_log.json"),
              "cohort": pilot.identity(tmp_path / "cohort.json"),
              **{key: str(path) for key, path in roots.items()}}
    out = tmp_path / "bundle"
    manifest = pilot.prepare(inputs, out)
    return inputs, out, manifest


def test_prepare_readback_and_immutable_bundle(prepared):
    inputs, out, manifest = prepared
    assert manifest["splits"]["train"] == ["synthetic_train"]
    assert manifest["counts"]["overlapping_point_ids"] == 11
    assert manifest["class_stats"] is None  # no class_stats.json: uniform weights, as the control
    assert len(pd.read_parquet(out / "train.parquet")) == 11
    assert len(pd.read_parquet(out / "holdout.parquet")) == 11
    loaded = pilot.load_bundle(out / "manifest.json", pilot.identity(out / "manifest.json")["sha256"])
    assert loaded == manifest
    with pytest.raises(FileExistsError):
        pilot.prepare(inputs, out)
    path = Path(manifest["inventory"]["synthetic_train"]["fraction"]["path"])
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        pilot.load_bundle(out / "manifest.json", pilot.identity(out / "manifest.json")["sha256"])


def test_bundle_binds_the_control_class_statistics(prepared, tmp_path):
    inputs, _, _ = prepared
    stats = Path(inputs["data_dir"]) / "class_stats.json"
    stats.write_text(json.dumps({"pixel_counts": {"bakgrund": 1}}))
    manifest = pilot.prepare(inputs, tmp_path / "with_stats")
    assert manifest["class_stats"] == pilot.identity(stats)
    stats.write_text(json.dumps({"pixel_counts": {"bakgrund": 2}}))
    with pytest.raises(ValueError, match="class statistics"):
        pilot.load_bundle(tmp_path / "with_stats/manifest.json",
                          pilot.identity(tmp_path / "with_stats/manifest.json")["sha256"])


def test_teacher_and_baseline_are_the_bound_control(prepared):
    inputs, _, manifest = prepared
    assert "teacher_checkpoint" not in manifest["inputs"]
    assert manifest["roles"] == {"teacher": inputs["baseline_checkpoint"],
                                 "baseline": inputs["baseline_checkpoint"]}
    assert manifest["roles"]["teacher"]["sha256"] == pilot.CONTROL_CHECKPOINT_SHA256


@pytest.mark.parametrize("change", ["r4_teacher", "control_teacher", "baseline",
                                    "log_elsewhere", "log_running"])
def test_prepare_binds_the_control_as_teacher_and_baseline(prepared, tmp_path, change):
    inputs, _, _ = prepared
    inputs = dict(inputs)
    if change == "r4_teacher":
        inputs["teacher_checkpoint"] = dict(inputs["baseline_checkpoint"], sha256=R4_SHA256)
    elif change == "control_teacher":
        inputs["teacher_checkpoint"] = inputs["baseline_checkpoint"]  # roles are not inputs
    elif change == "baseline":
        inputs["baseline_checkpoint"] = inputs["cohort"]
    elif change == "log_elsewhere":
        moved = tmp_path / "elsewhere" / "training_log.json"
        moved.parent.mkdir()
        moved.write_bytes(Path(inputs["baseline_training_log"]["path"]).read_bytes())
        inputs["baseline_training_log"] = pilot.identity(moved)
    else:
        log = tmp_path / "control" / "training_log.json"
        log.write_text(json.dumps({"status": "running", "config": {
            "backbone_name": "tessera_v1", "num_classes": 28}}))
        inputs["baseline_training_log"] = pilot.identity(log)
    with pytest.raises(ValueError, match="teacher|baseline"):
        pilot.prepare(inputs, tmp_path / "refused")
    assert not (tmp_path / "refused").exists()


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


def test_real_cpu_extraction_fit_dense_overlay_readback(prepared, tmp_path):
    _, _, manifest = prepared
    result = pilot.produce(manifest, tmp_path / "produced", "cpu")
    assert result["state"] == "sidecars_produced_not_training_approved"
    assert list(result["training_labels"]) == ["synthetic_train"]
    assert list(result["validation_labels"]) == ["synthetic_val"]
    assert not (tmp_path / "produced/labels/synthetic_hold.npz").exists()
    # Validation labels are the control's own bytes, not pseudo-labels.
    assert (Path(result["validation_labels"]["synthetic_val"]["path"]).read_bytes()
            == Path(manifest["inventory"]["synthetic_val"]["label"]["path"]).read_bytes())
    original_path = manifest["inventory"]["synthetic_train"]["label"]["path"]
    output_path = result["training_labels"]["synthetic_train"]["path"]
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


@pytest.mark.parametrize("change", ["source", "empty", "year", "frame"])
def test_v2_readiness_rejects_stale_inputs(prepared, change):
    _, _, manifest = prepared
    path = Path(manifest["inventory"]["synthetic_train"]["tile"]["path"])
    with np.load(path) as z:
        payload = dict(z)
    if change == "source":
        payload["tessera_source"] = "old-v1"
    elif change == "empty":
        payload["tessera"] = np.zeros_like(payload["tessera"])
    elif change == "year":
        payload["tessera_year"] = 2021
    else:
        payload["has_frame_2016"] = 0
    np.savez_compressed(path, **payload)
    with pytest.raises(ValueError):
        pilot.validate_tile(path, training=True, crop_years={2022})


def score_pair():
    """A control record and a trained R5 record over the same evaluation."""
    cm = np.zeros((28, 28), np.int64)
    for c in pilot.CROP_CLASSES:
        cm[c, c], cm[c, 0] = 9, 1
    base = {"schema": pilot.SCHEMA, "embedding_source": pilot.TESSERA_SOURCE,
            "metric_version": pilot.SEGMENTATION_METRIC_VERSION,
            "crop_confusion": cm.tolist(), "lulc_confusion": np.eye(28, dtype=int).tolist()}
    for field in pilot.EVALUATION_IDENTITY_FIELDS:
        base[field] = pilot.digest(field.encode())
    control = dict(base, arm="im023_control", training_mode="baseline",
                   checkpoint={"sha256": pilot.CONTROL_CHECKPOINT_SHA256})
    # Only R5 trains here; the control carries no training cohort identity.
    r5 = deepcopy(dict(base, arm="r5", training_mode="train", checkpoint={"sha256": "b" * 64},
                       training_cohort_sha256=pilot.digest(b"r5-cohort")))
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


def test_acceptance_accepts_exact_half_point_boundary():
    control, r5 = score_pair()
    baseline = np.eye(28, dtype=np.int64) * 2000
    treatment = baseline.copy()
    for c in range(1, 28):
        treatment[c, c] = 1990
        treatment[c, 0] = 10
    control["lulc_confusion"], r5["lulc_confusion"] = baseline.tolist(), treatment.tolist()
    result = pilot.compare(control, r5)
    assert result["passed"] and result["lulc_miou_delta"] == pytest.approx(-0.005)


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
    baseline = comparison["baseline_checkpoint"]
    assert baseline["sha256"] == pilot.CONTROL_CHECKPOINT_SHA256
    assert baseline["path"] == f"{runner.CONTROL_CHECKPOINT_DIR}/best_model.pt"
    assert baseline["training_log"] == f"{runner.CONTROL_CHECKPOINT_DIR}/training_log.json"
    assert baseline["producer"] == student["recipe_job"] == str(CONTROL_JOB.relative_to(ROOT))
    assert student["epochs"] == runner.CONTROL_EPOCHS
    assert student["aux_channel_names"] == list(EXPECTED_R4_AUX)
    # The control is the teacher too (Tobias 2026-12-10); R4 is neither.
    assert "teacher" in baseline["role"] and "comparison.baseline_checkpoint" in declaration["head"]["teacher"]
    assert R4_SHA256 not in json.dumps(declaration)
    # R4's 28-class vocabulary, not the current schema's (class 28 came later).
    assert declaration["num_classes"] == retrain.VARIANTS["control"][0] == NUM_CLASSES_BEFORE_BARRBLANDSKOG


def test_student_recipe_is_the_controls_but_labels_cohort_and_output():
    """R5's train_unified.py arguments against the control job's, flag for flag."""
    from scripts import run_r5_tessera as runner
    yaml = pytest.importorskip("yaml")
    roots = {"data_dir": retrain.PATHS["data_dir"], "frac_dir": retrain.PATHS["frac_dir"]}
    student = flags(runner.student_args(roots, Path("/r5/labels"), Path("/r5/checkpoints"),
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


def test_resolved_cohort_reads_train_unified_counts():
    from scripts import run_r5_tessera as runner
    assert runner.resolved_cohort("x\n  Train: 7 tiles, Val: 3 tiles\ny") == [(7, 3)]
    assert runner.resolved_cohort("no dataset line") == []


def test_r5_against_the_control_through_one_evaluator(prepared, tmp_path, monkeypatch):
    """A synthetic control trained by the control's recipe; R5 trained by its
    own; both evaluated by one evaluator; the comparison accepts the pair."""
    import torch
    from scripts import run_r5_tessera as runner
    from imint.schema.unified_schema import UNIFIED_CLASSES
    inputs, _, _ = prepared
    roots = {key: inputs[key] for key in ("data_dir", "frac_dir")}
    control_dir = tmp_path / "trained_control"
    control_dir.mkdir()
    runner._run_train_unified(
        [*retrain.train_args("control", 1, str(control_dir),
                             {**retrain.PATHS, **roots, "r2_label_dir": inputs["label_dir"]}), *CPU],
        control_dir / "train_unified.log")
    # The control trained on the protected-point tile; R5's label gate drops it (below).
    assert runner.resolved_cohort((control_dir / "train_unified.log").read_text()) == [(2, 1)]
    monkeypatch.setattr(pilot, "CONTROL_CHECKPOINT_SHA256",
                        pilot.identity(control_dir / "best_model.pt")["sha256"])
    out = tmp_path / "bundle_control"
    bundle = pilot.prepare({**inputs, "baseline_checkpoint": pilot.identity(control_dir / "best_model.pt"),
                            "baseline_training_log": pilot.identity(control_dir / "training_log.json")}, out)
    bundle_sha = pilot.identity(out / "manifest.json")["sha256"]
    runtime = {"image": "synthetic-cpu-fixture", "source_git_sha": "test-only"}
    produced = pilot.produce(bundle, tmp_path / "produced", "cpu", runtime=runtime, bundle_sha256=bundle_sha)
    common = dict(device="cpu", bundle_sha256=bundle_sha, runtime=runtime)

    # IMINT_* overrides would change the recipe: refused before training.
    monkeypatch.setenv("IMINT_BATCH_SIZE", "4")
    with pytest.raises(ValueError, match="IMINT_"):
        runner.train_arm(bundle, produced, tmp_path / "env", probe=True, overrides=CPU, **common)
    monkeypatch.delenv("IMINT_BATCH_SIZE")

    runs = {}
    for mode, extra in (("probe", []), ("train", ["--epochs", "1"])):
        trained = runner.train_arm(bundle, produced, tmp_path / mode, probe=mode == "probe",
                                   overrides=[*CPU, *extra], **common)
        assert trained["arm"] == "r5" and trained["mode"] == mode and trained["completed_epochs"] == 1
        assert trained["state"] == ("probe_complete" if mode == "probe" else "training_complete")
        assert trained["recipe_differences"] == ["checkpoint_dir"]
        assert [tuple(counts) for counts in trained["resolved_cohort"]] == [(1, 1)]
        assert trained["production"]["manifest"] == produced
        assert flags(trained["train_unified_args"])["--label-dir"] == str(
            Path(produced["training_labels"]["synthetic_train"]["path"]).parent)
        checkpoint = torch.load(trained["checkpoint"]["path"], weights_only=False)
        assert checkpoint["config"]["enabled_aux_names"] == list(EXPECTED_R4_AUX)
        runs[mode] = runner.evaluate_arm(bundle, trained, tmp_path / (mode + "_eval"),
                                         bundle_sha256=bundle_sha, runtime=runtime, device="cpu")
        assert runs[mode]["training_manifest"]["manifest"] == trained
    control = runner.evaluate_baseline(bundle, tmp_path / "control_eval",
                                       bundle_sha256=bundle_sha, runtime=runtime, device="cpu")
    assert control["arm"] == "im023_control" and control["training_mode"] == "baseline"
    assert control["checkpoint"] == pilot.identity(control_dir / "best_model.pt")
    r5 = runs["train"]
    for record, name in ((control, "control_eval"), (r5, "train_eval")):
        assert record["vocabulary_sha256"] == pilot.digest(pilot.json_bytes(
            {c: UNIFIED_CLASSES[c] for c in range(28)}))
        assert np.asarray(record["crop_confusion"]).sum() == 11
        assert np.asarray(record["lulc_confusion"]).sum() == 56 * 56
        assert (tmp_path / name / "record.json").is_file()
    for field in pilot.EVALUATION_IDENTITY_FIELDS:
        assert control[field] == r5[field] == runs["probe"][field], field
    result = pilot.compare(control, r5)  # same evaluation: comparable
    assert set(result["scores"]) == {"im023_control", "r5"} and isinstance(result["passed"], bool)
    with pytest.raises(ValueError, match="training mode"):
        pilot.compare(control, runs["probe"])  # a one-epoch probe cannot certify pilot success
    with pytest.raises(ValueError, match="lulc_labels_sha256"):
        pilot.compare(control, dict(r5, lulc_labels_sha256="a" * 64))
    with pytest.raises(FileExistsError):
        runner.evaluate_baseline(bundle, tmp_path / "control_eval",
                                 bundle_sha256=bundle_sha, runtime=runtime, device="cpu")

    # A recipe that differs from the control's in anything else is refused,
    # with its manifest persisted for inspection.
    monkeypatch.setattr(runner, "RECIPE_DIFFERENCES", frozenset())
    with pytest.raises(ValueError, match="diverges from the control"):
        runner.train_arm(bundle, produced, tmp_path / "diverged", probe=True, overrides=CPU, **common)
    refused = json.loads((tmp_path / "diverged/manifest.json").read_text())
    assert refused["state"] == "refused" and refused["recipe_differences"] == ["checkpoint_dir"]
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


@pytest.mark.parametrize("argv", [
    ["evaluate-control", "--artifact", "x.json", "--artifact-sha256", "a" * 64],
    ["evaluate-control", "--artifact-sha256", "a" * 64],
    ["train", "--artifact", "x.json"],
    ["evaluate"],
])
def test_cli_binds_artifacts_per_stage(argv, monkeypatch, capsys):
    """Refused at argument parsing, before any runtime, bundle or model is read."""
    from scripts import run_r5_tessera as runner
    common = ["--bundle", "b.json", "--bundle-sha256", "a" * 64, "--runtime-manifest", "r.json",
              "--source-git-sha", "0" * 40, "--image", "img", "--device", "cpu", "--out", "o"]
    monkeypatch.setattr("sys.argv", ["run_r5_tessera.py", *argv, *common])
    with pytest.raises(SystemExit) as exc:
        runner.main()
    assert exc.value.code == 2 and "artifact" in capsys.readouterr().err


def test_spatial_identity_is_independent_of_tile_name_and_year():
    inventory = {
        "train": {"bbox_3006": {"west": 0, "east": 5120, "south": 0, "north": 5120}},
        "other_year": {"bbox_3006": {"west": 10, "east": 5130, "south": 0, "north": 5120}},
    }
    with pytest.raises(ValueError, match="footprint"):
        pilot.verify_spatial_partition(["train"], {"other_year"}, inventory)


def test_runtime_archive_and_ci_include_r5_payload():
    import importlib.util
    spec = importlib.util.spec_from_file_location("pipeline_selector", ROOT / ".github/scripts/select_pipeline_images.py")
    selector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(selector)
    for path in ("scripts/r5_tessera_pilot.py", "scripts/run_r5_tessera.py",
                 "config/r5_tessera_pilot.json", "imint/training/unified_dataset.py"):
        for event in ("pull_request", "push"):
            assert selector.select(event, "refs/heads/main", "", [path]) == ["ladder-crop-distill"]
    source = (ROOT / "docker/ladder-crop-distill/prepare_runtime.py").read_text()
    assert '"config",' in source and '"imint",' in source and '"scripts",' in source
    smoke = (ROOT / "docker/ladder-crop-distill/runtime_smoke.py").read_text()
    assert "from scripts import r5_tessera_pilot, run_r5_tessera" in smoke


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
    path = Path(bundle["inventory"]["synthetic_train"]["fraction"]["path"])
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
