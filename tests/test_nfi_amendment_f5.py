"""IM-023 amendment 2 to the 2026-10-27 NFI freeze: binding, roster, readings.

Synthetic freeze, tiles, checkpoints and plots only; no NFI data. The sealed
runtime is replaced by a fixture, as in tests/test_nfi_amendment.py, whose
plot and dump builders this reuses; the checkpoint child runs for real on a
synthetic checkpoint.
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import sys
import types

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from imint.eval import nfi_amendment as na  # noqa: E402
from imint.eval import nfi_amendment_f5 as f5  # noqa: E402
from imint.eval.fieldtruth import NFI_PROTOCOL, load_frozen_holdout, sha256_file  # noqa: E402
from tests.nfi_freeze_fixtures import complete_manifest  # noqa: E402
from tests.test_nfi_amendment import (  # noqa: E402
    CONTRACT, IMAGE, RUNTIME, RUNTIME_MANIFEST, SHARES, SOURCE_SHA, cell, plots, write_tile,
)
import infer_nfi_amendment as infer1  # noqa: E402
import infer_nfi_amendment_f5 as infer  # noqa: E402
import prepare_nfi_amendment as prepare1  # noqa: E402
import prepare_nfi_amendment_f5 as prepare  # noqa: E402
import score_nfi_amendment as score1  # noqa: E402
import score_nfi_amendment_f5 as score  # noqa: E402
from prepare_nfi_holdout import file_identity  # noqa: E402

PINNED_F5 = f5.TESSERA_F5_CHECKPOINT_SHA256      # the fixture patches the module's copy
CHECKPOINT_FILES = {"im023_f5": "f5.pt", "im023_main": "main.pt", "im023_control": "control.pt",
                    "r4": "r4.pt", "im023_prithvi_f5": "prithvi_f5.pt",
                    "im023_prithvi_control": "prithvi_control.pt"}
FRAMES = {name: 4 if name in f5.PRITHVI_PAIR else 1 for name in f5.AMENDMENT_CELLS}


# ── synthetic freeze and amendment ───────────────────────────────────────────

def base_freeze(tmp_path: Path, held: pd.DataFrame) -> Path:
    """A freeze whose tessera_r4 and prithvi600m_r4 cells name their backbones."""
    root = tmp_path / "freeze"
    root.mkdir()
    tiles = {}
    for i, name in enumerate(sorted(held["tile_name"].unique())):
        path = tmp_path / f"{name}.npz"
        write_tile(path, (i + 1) / 10)
        tiles[name] = dict(file_identity(path), geometry={"height": 8, "width": 8})
    held = held.assign(tile_path=held["tile_name"].map(lambda n: tiles[n]["path"]),
                       tile_role="campaign")
    held.to_parquet(root / "holdout.parquet", index=False)
    held[na.NFI_KEY].iloc[:0].to_parquet(root / "training.parquet", index=False)
    (tmp_path / "r4.pt").write_bytes(b"r4 checkpoint")
    (tmp_path / "frozen_prithvi_r4.pt").write_bytes(b"frozen prithvi600m_r4 checkpoint")
    (tmp_path / "nmd2023.tif").write_bytes(b"nmd raster")
    tessera = {"checkpoint": file_identity(tmp_path / "r4.pt"), "backbone": "tessera_v1",
               "img_size": 8, "num_classes": 28, "head": "class", "input_contract": CONTRACT}
    prithvi = dict(tessera, checkpoint=file_identity(tmp_path / "frozen_prithvi_r4.pt"),
                   backbone="prithvi_600m")
    manifest = complete_manifest({
        "schema": "nfi-fieldtruth-freeze-v1", "campaign": {"training_tiles": 0},
        "cells": {"tessera_r4": tessera, "prithvi600m_r4": prithvi}, "tiles": tiles,
        "baselines": {"NMD2023": file_identity(tmp_path / "nmd2023.tif")},
        "holdout": {"file": "holdout.parquet", "sha256": sha256_file(root / "holdout.parquet"),
                    "observations": len(held)},
        "training": {"file": "training.parquet", "sha256": sha256_file(root / "training.parquet"),
                     "observations": 0}})
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest))
    return path


def stub_checkpoint_metadata(monkeypatch, *, classes=None, contract=None, frames=None) -> None:
    """The child's answer: each cell's class count, a fraction head, contract and frames."""
    def metadata(cells, model_python):
        assert model_python == sys.executable
        return {name: {"num_classes": (classes or f5.AMENDMENT_CELLS)[name], "fraction_head": True,
                       "input_contract": (contract or (lambda n: dict(CONTRACT)))(name),
                       "num_temporal_frames": (frames or FRAMES)[name]} for name in cells}
    monkeypatch.setattr(prepare, "checkpoint_metadata", metadata)


def write_amendment_1(freeze, monkeypatch, manifest: dict) -> None:
    """Amendment 1's manifest at its path, its digest the approved one."""
    freeze.amendment_1.write_text(json.dumps(manifest))
    monkeypatch.setattr(f5, "AMENDMENT_1_MANIFEST_SHA256", sha256_file(freeze.amendment_1))


@pytest.fixture
def freeze(tmp_path, monkeypatch):
    """A freeze, amendment 1's manifest, the six checkpoints and the stubs prepare needs."""
    held = plots(["pine", "spruce", "barr", "bland", "lov", "none"], tiles=["t0", "t1"])
    base_path = base_freeze(tmp_path, held)
    digest = sha256_file(base_path)
    for module in (na, f5, prepare, prepare1):
        monkeypatch.setattr(module, "BASE_MANIFEST_SHA256", digest)
    for module in (f5, prepare, na, prepare1):
        monkeypatch.setattr(module, "sealed_runtime", lambda root, manifest, **kw: deepcopy(RUNTIME))
    checkpoints = {name: tmp_path / file for name, file in CHECKPOINT_FILES.items()}
    for name, path in checkpoints.items():
        if name != "r4":
            path.write_bytes(f"{name} checkpoint".encode())
    for module in (f5, prepare):
        monkeypatch.setattr(module, "TESSERA_F5_CHECKPOINT_SHA256", sha256_file(checkpoints["im023_f5"]))
    stub_checkpoint_metadata(monkeypatch)
    # Amendment 1, prepared on the same freeze from main, control and r4.
    monkeypatch.setattr(prepare1, "checkpoint_metadata", lambda cells, python: {
        n: {"num_classes": na.AMENDMENT_CELLS[n], "fraction_head": True,
            "input_contract": dict(CONTRACT)} for n in cells})
    first = prepare1.build_manifest(
        base_path, {n: checkpoints[n] for n in na.AMENDMENT_CELLS},
        runtime_manifest=RUNTIME_MANIFEST, runtime_image=IMAGE, source_git_sha=SOURCE_SHA)
    namespace = types.SimpleNamespace(tmp=tmp_path, base=base_path, held=held, checkpoints=checkpoints,
                                      amendment_1=tmp_path / "amendment1.json")
    write_amendment_1(namespace, monkeypatch, first)
    return namespace


def build(freeze, checkpoints=None) -> dict:
    return prepare.build_manifest(freeze.base, freeze.amendment_1, checkpoints or freeze.checkpoints,
                                  runtime_manifest=RUNTIME_MANIFEST, runtime_image=IMAGE,
                                  source_git_sha=SOURCE_SHA)


def write_amendment(freeze, manifest: dict | None = None) -> tuple[Path, str]:
    manifest = build(freeze) if manifest is None else manifest
    path = freeze.tmp / "amendment2.json"
    path.write_text(json.dumps(manifest))
    return path, sha256_file(path)


def prepare_argv(freeze, out: Path, checkpoints=None) -> list[str]:
    paths = checkpoints or freeze.checkpoints
    argv = ["prepare", "--base-manifest", str(freeze.base),
            "--amendment1-manifest", str(freeze.amendment_1)]
    for flag, name in prepare.CHECKPOINT_FLAGS.items():
        argv += [flag, str(paths[name])]
    return argv + ["--runtime-image", IMAGE, "--runtime-manifest", str(RUNTIME_MANIFEST),
                   "--source-git-sha", SOURCE_SHA, "--out-dir", str(out)]


# ── roster and protocol ──────────────────────────────────────────────────────

def test_roster_extends_amendment_1_and_takes_each_backbone_from_the_freeze():
    assert {n: f5.AMENDMENT_CELLS[n] for n in na.AMENDMENT_CELLS} == na.AMENDMENT_CELLS
    assert set(f5.AMENDMENT_CELLS) - set(na.AMENDMENT_CELLS) == {
        "im023_f5", "im023_prithvi_f5", "im023_prithvi_control"}
    assert {n: c for n, c in f5.AMENDMENT_CELLS.items() if c == 29} == {
        "im023_f5": 29, "im023_main": 29, "im023_prithvi_f5": 29}
    # Amendment 1 took every cell's backbone from tessera_r4; the Prithvi
    # pair takes the frozen Prithvi-600M cell's.
    assert all(f5.BACKBONE_CELL[n] == na.BASE_R4_CELL for n in na.AMENDMENT_CELLS)
    assert set(f5.BACKBONE_CELL) == set(f5.AMENDMENT_CELLS)
    assert {f5.BACKBONE_CELL[n] for n in f5.PRITHVI_PAIR} == {"prithvi600m_r4"}
    assert set(prepare.CHECKPOINT_FLAGS.values()) == set(f5.AMENDMENT_CELLS)
    # Amendment 1's sources, which amendment 2 imports, and every new file are pinned.
    assert na.AMENDMENT_SOURCE_FILES < f5.AMENDMENT_SOURCE_FILES
    added = f5.AMENDMENT_SOURCE_FILES - na.AMENDMENT_SOURCE_FILES
    assert added == {"imint/eval/nfi_amendment_f5.py", "scripts/prepare_nfi_amendment_f5.py",
                     "scripts/nfi_amendment_f5_checkpoints.py", "scripts/infer_nfi_amendment_f5.py",
                     "scripts/score_nfi_amendment_f5.py"}
    assert all((ROOT / relative).is_file() for relative in added)


def test_protocol_repeats_amendment_1_and_freezes_the_two_sided_readings():
    """Readings 1, 2 and 4 run under amendment 1's constants (Tillägg 2)."""
    assert all(f5.AMENDMENT_PROTOCOL[k] == v for k, v in na.AMENDMENT_PROTOCOL.items())
    added = {k: v for k, v in f5.AMENDMENT_PROTOCOL.items() if k not in na.AMENDMENT_PROTOCOL}
    assert added == {
        "pairwise_interval_quantiles": [0.025, 0.975], "pairwise_multiplicity": "none",
        "pairwise_rule": "better_if_interval_wholly_above_0_cost_if_wholly_below_0",
        "undefined_interval": "no_conclusion",
        "prithvi_condition_3": "f5_not_significantly_worse_than_control_by_the_paired_report_test"}
    shared = f5.AMENDMENT_PROTOCOL.keys() & NFI_PROTOCOL.keys()
    assert all(f5.AMENDMENT_PROTOCOL[k] == NFI_PROTOCOL[k] for k in shared)
    assert f5.AMENDMENT_PROTOCOL_ID != na.AMENDMENT_PROTOCOL_ID


# ── binding ──────────────────────────────────────────────────────────────────

def test_amendment_binds_the_same_frozen_holdout(freeze):
    before = {p.name: p.read_bytes() for p in freeze.base.parent.iterdir()}
    path, digest = write_amendment(freeze)
    holdout, amendment, base = f5.load_amended_holdout(path, digest)
    frozen, _ = load_frozen_holdout(freeze.base, f5.BASE_MANIFEST_SHA256)
    pd.testing.assert_frame_equal(holdout, frozen)
    assert amendment["protocol_id"] == f5.AMENDMENT_PROTOCOL_ID
    assert amendment["cells"]["r4"]["checkpoint"] == base["cells"]["tessera_r4"]["checkpoint"]
    assert amendment["amendment_1"] == {"manifest_path": str(freeze.amendment_1.resolve()),
                                        "manifest_sha256": f5.AMENDMENT_1_MANIFEST_SHA256}
    assert {n: c["num_classes"] for n, c in amendment["cells"].items()} == f5.AMENDMENT_CELLS
    assert {n: c["backbone"] for n, c in amendment["cells"].items()} == {
        n: "prithvi_600m" if n in f5.PRITHVI_PAIR else "tessera_v1" for n in f5.AMENDMENT_CELLS}
    assert {n: c["num_temporal_frames"] for n, c in amendment["cells"].items()} == FRAMES
    assert amendment["protocol"] == f5.AMENDMENT_PROTOCOL
    assert set(amendment["source_sha256"]) == f5.AMENDMENT_SOURCE_FILES
    assert amendment["execution"] == "awaiting_user_go_no_go"
    assert {p.name: p.read_bytes() for p in freeze.base.parent.iterdir()} == before
    assert f5.verify_amendment_source(amendment, environment="model")["source_git_sha"] == SOURCE_SHA


def test_the_two_amendments_refuse_each_others_manifests(freeze):
    second = build(freeze)
    with pytest.raises(ValueError, match="incomplete amendment identity"):
        na.validate_amendment_structure(second)
    first = json.loads(freeze.amendment_1.read_text())
    with pytest.raises(ValueError, match="incomplete amendment identity"):
        f5.validate_amendment_structure(first)


@pytest.mark.parametrize("edit, message", [
    (lambda m: m.update(protocol_id=na.AMENDMENT_PROTOCOL_ID), "incomplete amendment identity"),
    (lambda m: m["protocol"].update(pairwise_interval_quantiles=[0.05, 0.95]),
     "incomplete amendment identity"),
    (lambda m: m["protocol"].update(sesoi=0.03), "incomplete amendment identity"),
    (lambda m: m["cells"].pop("im023_prithvi_control"), "incomplete amendment identity"),
    (lambda m: m["source_sha256"].pop("scripts/score_nfi_amendment_f5.py"),
     "incomplete amendment identity"),
    (lambda m: m["base"].update(manifest_sha256="2" * 64), "incomplete amendment identity"),
    (lambda m: m["amendment_1"].update(manifest_sha256="3" * 64), "incomplete amendment identity"),
    (lambda m: m.pop("amendment_1"), "incomplete amendment identity"),
    (lambda m: m["cells"]["im023_f5"].update(num_classes=28), "incomplete amendment cell: im023_f5"),
    (lambda m: m["cells"]["im023_prithvi_f5"].pop("num_temporal_frames"),
     "incomplete amendment cell: im023_prithvi_f5"),
    (lambda m: m["cells"]["im023_prithvi_f5"].update(
        checkpoint=deepcopy(m["cells"]["im023_prithvi_control"]["checkpoint"])), "distinct checkpoints"),
    (lambda m: m["cells"]["im023_f5"]["checkpoint"].update(sha256="4" * 64),
     "not the pinned TESSERA f5 checkpoint"),
    (lambda m: m.update(runtime_image="registry/x:latest"), "incomplete amendment runtime identity"),
])
def test_structure_validation_rejects_each_incomplete_field(freeze, edit, message):
    manifest = deepcopy(build(freeze))       # the built manifest shares the protocol constant
    edit(manifest)
    with pytest.raises(ValueError, match=message):
        f5.validate_amendment_structure(manifest)


def test_binding_refuses_unapproved_bytes_another_holdout_and_a_foreign_r4(freeze):
    manifest = build(freeze)
    path, _ = write_amendment(freeze, manifest)
    with pytest.raises(ValueError, match="approved SHA256"):
        f5.load_amended_holdout(path, "0" * 64)
    other = deepcopy(manifest)
    other["base"]["holdout_sha256"] = "1" * 64
    with pytest.raises(ValueError, match="frozen holdout"):
        f5.load_amended_holdout(*write_amendment(freeze, other))
    other = deepcopy(manifest)
    other["cells"]["r4"]["checkpoint"], other["cells"]["im023_main"]["checkpoint"] = (
        other["cells"]["im023_main"]["checkpoint"], other["cells"]["r4"]["checkpoint"])
    with pytest.raises(ValueError, match="frozen tessera_r4"):
        f5.load_amended_holdout(*write_amendment(freeze, other))


def test_changed_runtime_or_source_fails_consumers(freeze, monkeypatch):
    path, digest = write_amendment(freeze)
    _, amendment, _ = f5.load_amended_holdout(path, digest)
    changed = deepcopy(RUNTIME)
    changed["runtime_manifest"]["sha256"] = "9" * 64
    monkeypatch.setattr(f5, "sealed_runtime", lambda root, manifest, **kw: changed)
    with pytest.raises(ValueError, match="execution runtime differs"):
        f5.verify_amendment_source(amendment, environment="model")
    edited = deepcopy(amendment)
    edited["source_sha256"]["scripts/infer_nfi_amendment_f5.py"] = "8" * 64
    with pytest.raises(ValueError, match="evaluation code differs"):
        f5.verify_amendment_source(edited, environment="model")


# ── prepare ──────────────────────────────────────────────────────────────────

def test_prepare_refuses_missing_inputs_before_hashing_any_tile(freeze, monkeypatch):
    """Not every input may be on ice yet: name all, hash nothing, write nothing."""
    first = freeze.amendment_1.read_bytes()
    freeze.amendment_1.unlink()

    def hashed(tiles):
        raise AssertionError("tiles hashed before the roster was complete")
    monkeypatch.setattr(prepare, "refuse_changed_tiles", hashed)
    out = freeze.tmp / "amendment2"
    monkeypatch.setattr(sys, "argv", prepare_argv(freeze, out))
    with pytest.raises(ValueError, match="amendment 1's manifest missing: ") as refused:
        prepare.main()
    assert "checkpoints missing" not in str(refused.value)
    freeze.checkpoints["im023_prithvi_f5"].unlink()
    freeze.checkpoints["im023_f5"].unlink()
    with pytest.raises(ValueError, match="2 of 6 checkpoints missing") as refused:
        prepare.main()
    assert "im023_f5: " in str(refused.value) and "im023_prithvi_f5: " in str(refused.value)
    assert f"amendment 1's manifest missing: {freeze.amendment_1}" in str(refused.value)
    freeze.amendment_1.write_bytes(first)
    with pytest.raises(ValueError, match="2 of 6 checkpoints missing") as refused:
        prepare.main()
    assert "amendment 1's manifest" not in str(refused.value)
    assert not out.exists()


def test_prepare_refuses_changed_tiles_and_an_existing_output(freeze, monkeypatch):
    write_tile(freeze.tmp / "t0.npz", 0.7)
    out = freeze.tmp / "amendment2"
    monkeypatch.setattr(sys, "argv", prepare_argv(freeze, out))
    with pytest.raises(ValueError, match="1 of 2 frozen tiles changed"):
        prepare.main()
    assert not out.exists()
    out.mkdir()
    with pytest.raises(ValueError, match="never overwrite"):
        prepare.main()


def test_amendment_1_and_tessera_f5_pins_are_the_approved_digests():
    """Pinned in code, not read from ice: amendment 1's approved manifest
    digest (its Jobs') and TESSERA f5's pre-registered checkpoint."""
    yaml = pytest.importorskip("yaml")
    job = yaml.safe_load((ROOT / "k8s/im023/eval/nfi-amendment-inference-job.yaml").read_text())
    pinned = {e["name"]: e["value"] for e in job["spec"]["template"]["spec"]["containers"][0]["env"]}
    assert f5.AMENDMENT_1_MANIFEST_SHA256 == pinned["MANIFEST_SHA256"] == (
        "40318a71e8c01edd302e4fafbac8ea660a530a22a7e6eb124b86395c3208ce97")
    assert f5.TESSERA_F5_CHECKPOINT_SHA256 == prepare.TESSERA_F5_CHECKPOINT_SHA256 == (
        "b5f8b3b8a9a2fb6edc174cba05ecca600eaa29fe750967225683705fb2a185ee")
    preregistered = (ROOT / "docs/experiments/class-separability/retrain_five_forest.md").read_text()
    assert f"`{f5.TESSERA_F5_CHECKPOINT_SHA256[:8]}…`" in preregistered
    assert set(f5.AMENDMENT_1_CELLS) == {"im023_main", "im023_control", "r4"}


def test_prepare_refuses_an_amendment_1_manifest_unapproved_or_incomplete(freeze, monkeypatch):
    first = json.loads(freeze.amendment_1.read_text())
    monkeypatch.setattr(f5, "AMENDMENT_1_MANIFEST_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="amendment 1's manifest differs from its approved SHA256"):
        build(freeze)
    # Approved bytes that are not amendment 1's: its own structure check refuses them.
    write_amendment_1(freeze, monkeypatch, dict(first, protocol_id=f5.AMENDMENT_PROTOCOL_ID))
    with pytest.raises(ValueError, match="incomplete amendment identity"):
        build(freeze)


@pytest.mark.parametrize("name", ["im023_main", "im023_control", "r4"])
def test_prepare_refuses_main_control_or_r4_other_than_amendment_1s(freeze, monkeypatch, name):
    """Tillägg 2: main, control and r4 "med tillägg 1:s checkpoints"."""
    first = json.loads(freeze.amendment_1.read_text())
    first["cells"][name]["checkpoint"]["sha256"] = "7" * 64
    write_amendment_1(freeze, monkeypatch, first)
    with pytest.raises(ValueError, match=rf"checkpoints other than amendment 1's: \['{name}'\]"):
        build(freeze)


def test_prepare_refuses_a_stale_copy_of_an_amendment_1_checkpoint(freeze):
    stale = freeze.tmp / "stale_main.pt"
    stale.write_bytes(b"an older im023_main checkpoint")
    with pytest.raises(ValueError, match=r"checkpoints other than amendment 1's: \['im023_main'\]"):
        build(freeze, dict(freeze.checkpoints, im023_main=stale))


def test_prepare_refuses_a_tessera_f5_other_than_the_preregistered(freeze, monkeypatch):
    for module in (f5, prepare):
        monkeypatch.setattr(module, "TESSERA_F5_CHECKPOINT_SHA256", PINNED_F5)
    with pytest.raises(ValueError, match="im023_f5 checkpoint is not the pre-registered TESSERA f5"):
        build(freeze)


def test_prepare_refuses_a_foreign_r4_and_another_roster(freeze):
    with pytest.raises(ValueError, match="frozen tessera_r4"):
        build(freeze, dict(freeze.checkpoints, r4=freeze.checkpoints["im023_control"]))
    partial = {n: p for n, p in freeze.checkpoints.items() if n != "im023_prithvi_control"}
    with pytest.raises(ValueError, match="roster differs from the fixed cells"):
        build(freeze, partial)


def test_prepare_refuses_a_checkpoint_without_its_heads(freeze, monkeypatch):
    stub_checkpoint_metadata(monkeypatch, classes=dict(f5.AMENDMENT_CELLS, im023_prithvi_f5=28))
    with pytest.raises(ValueError, match="im023_prithvi_f5: checkpoint lacks a 29-class head"):
        build(freeze)


def test_prepare_refuses_aux_outside_the_freeze_audit(freeze, monkeypatch):
    stub_checkpoint_metadata(monkeypatch, contract=lambda n: (
        {"enabled_aux_names": ["dem", "markfukt"]} if n == "im023_prithvi_f5" else dict(CONTRACT)))
    with pytest.raises(ValueError, match="im023_prithvi_f5: aux channels outside"):
        build(freeze)


def test_prepare_refuses_an_r4_contract_other_than_the_frozen_one(freeze, monkeypatch):
    stub_checkpoint_metadata(monkeypatch, contract=lambda n: (
        {"enabled_aux_names": [], "n_aux_channels": 0} if n == "r4" else dict(CONTRACT)))
    with pytest.raises(ValueError, match="r4 input contract differs"):
        build(freeze)


@pytest.mark.parametrize("field", ["num_temporal_frames", "input_contract"])
def test_prepare_refuses_a_prithvi_pair_of_two_recipes(freeze, monkeypatch, field):
    """Reading 6 compares one recipe; the pair must share contract and frames."""
    if field == "num_temporal_frames":
        stub_checkpoint_metadata(monkeypatch, frames=dict(FRAMES, im023_prithvi_control=1))
    else:
        stub_checkpoint_metadata(monkeypatch, contract=lambda n: (
            {"enabled_aux_names": [], "n_aux_channels": 0} if n == "im023_prithvi_control"
            else dict(CONTRACT)))
    with pytest.raises(ValueError, match=rf"the Prithvi pair differs in \['{field}'\]"):
        build(freeze)


def test_checkpoint_child_adds_the_frames_inference_builds_with(tmp_path):
    """The real child, as prepare calls it; absent frames fall back to the
    trainer default exactly as build_model_from_checkpoint does."""
    from imint.training.config import TrainingConfig

    path = tmp_path / "prithvi.pt"
    config = {"enabled_aux_names": ["dem"], "n_aux_channels": 1, "num_classes": 29,
              "enable_tradslag_head": True, "num_tradslag": 4, "num_temporal_frames": 4}
    state = {"lidar_branch.net.0.conv.weight": torch.ones(2, 1, 3, 3),
             "frac_head.weight": torch.ones(4, 2)}
    torch.save({"config": config, "model_state_dict": state}, path)
    cells = {"im023_prithvi_f5": {"checkpoint": file_identity(path)}}
    (meta,) = prepare.checkpoint_metadata(cells, sys.executable).values()
    assert meta["num_temporal_frames"] == 4
    assert meta["num_classes"] == 29 and meta["fraction_head"] is True
    assert meta["input_contract"]["enabled_aux_names"] == ["dem"]
    del config["num_temporal_frames"]
    torch.save({"config": config, "model_state_dict": state}, path)
    cells = {"im023_prithvi_f5": {"checkpoint": file_identity(path)}}
    (meta,) = prepare.checkpoint_metadata(cells, sys.executable).values()
    assert meta["num_temporal_frames"] == TrainingConfig().num_temporal_frames


# ── readings: synthetic moment-5 populations ─────────────────────────────────

KINDS = ["pine", "spruce", "barr", "bland", "lov", "none", "contorta"]
PERFECT = [1, 2, 28, 4, 3, 0, 1]
NO_28 = [1, 2, 1, 4, 3, 0, 1]          # a 28-class head on the barr plot
HOLDS = {"holds": True}


def roster(**changes) -> tuple[dict, dict]:
    """(hard, share) per cell: every 29-class head perfect, every 28-class
    head perfect but for barrblandskog, every share rule perfect."""
    hard = {n: list(PERFECT if c == 29 else NO_28) for n, c in f5.AMENDMENT_CELLS.items()}
    share = {n: list(PERFECT) for n in f5.AMENDMENT_CELLS}
    for key, value in changes.items():
        name, head = key.rsplit("__", 1)
        (hard if head == "hard" else share)[name] = value
    return hard, share


def mixed(*, kinds=KINDS, blocks=4, condition_3=HOLDS, held=None, **changes) -> dict:
    hard, share = roster(**changes)
    held = plots(kinds, blocks=blocks) if held is None else held
    cells = {n: cell(held, hard[n], share[n]) for n in f5.AMENDMENT_CELLS}
    return score.mixed_report(held, cells, np.ones(len(held), bool), f5.AMENDMENT_PROTOCOL,
                              condition_3)


def test_predictors_extend_amendment_1s_and_hard_heads_without_28_skip_it():
    assert {n: score.PREDICTORS[n] for n in score1.PREDICTORS} == score1.PREDICTORS
    report = mixed()
    assert set(report["primary"]["metrics"]["barrblandskog"]) == {
        "a", "c", "d", "c_r4", "e", "f", "pe", "pf", "pc"}
    assert set(report["primary"]["metrics"]["tallskog"]) == set(score.PREDICTORS)
    assert report["predictors"]["pc"] == {"cell": "im023_prithvi_control", "head": "share"}


def test_reading_2_is_amendment_1s_reading_with_f5_in_mains_place():
    """Same draws, bounds and rule: with e's predictions in a's cell,
    amendment 1's conditions are reading 2's, value for value."""
    held = plots(KINDS, blocks=5)
    # Main misses barrblandskog, so reading 2 computed from a would differ.
    hard, share = roster(im023_control__hard=[1, 2, 1, 4, 3, 0, 2], im023_main__hard=NO_28)
    cells = {n: cell(held, hard[n], share[n]) for n in f5.AMENDMENT_CELLS}
    # The share rule on control finds barrblandskog in two of five blocks.
    barr = held["PlotID"] == 3
    cells["im023_control"].loc[barr & ~held["TractID"].isin([1, 2]), na.FRACTION_COLUMNS] = SHARES[1]
    covered = np.ones(len(held), bool)
    second = score.mixed_report(held, cells, covered, f5.AMENDMENT_PROTOCOL, HOLDS)
    first = score1.mixed_report(held, dict(cells, im023_main=cells["im023_f5"]), covered,
                                na.AMENDMENT_PROTOCOL)
    reading_2 = second["primary"]["reading_2"]
    barr = first["primary"]["conditions"]["barrblandskog"]
    assert reading_2["condition_1"] == dict(barr["condition_1"], comparison="F1(c) - F1(e)")
    for cls in score.PURE:
        assert reading_2["condition_2"][cls] == dict(barr["condition_2"][cls],
                                                     comparison="F1(e) - F1(b)")
    assert reading_2["condition_2"]["holds"] == barr["condition_2"]["holds"]
    lower, upper = reading_2["condition_1"]["interval"]
    assert lower < upper and reading_2["condition_1"]["interval_quantiles"] == [0.05, 0.95]
    assert second["verdict"]["reading_2_barrblandskog"] == first["verdict"]["barrblandskog"]


def test_reading_2_reads_e_not_a_and_keeps_the_class_on_an_undefined_bound():
    # f5 predicts 28 on one more pure pine stand: condition 2 holds for e, not for a.
    kinds = KINDS + ["pine"]
    report = mixed(kinds=kinds, im023_f5__hard=PERFECT + [28], im023_main__hard=PERFECT + [1],
                   **{f"{n}__hard": NO_28 + [1] for n in ("im023_control", "r4",
                                                         "im023_prithvi_control")},
                   im023_prithvi_f5__hard=PERFECT + [1],
                   **{f"{n}__share": PERFECT + [1] for n in f5.AMENDMENT_CELLS})
    reading_2 = report["primary"]["reading_2"]
    assert reading_2["condition_1"]["holds"] is True
    assert reading_2["condition_2"]["tallskog"]["comparison"] == "F1(e) - F1(b)"
    assert reading_2["condition_2"]["holds"] is True
    assert report["verdict"]["reading_2_barrblandskog"] == "derive_from_shares"
    # No granskog anywhere and tallskog equal: condition 2 undefined, so not met.
    undefined = mixed(kinds=["pine", "barr", "bland", "none"],
                      **{f"{n}__hard": ([1, 28, 4, 0] if c == 29 else [1, 1, 4, 0])
                         for n, c in f5.AMENDMENT_CELLS.items()},
                      **{f"{n}__share": [1, 28, 4, 0] for n in f5.AMENDMENT_CELLS})
    assert undefined["primary"]["reading_2"]["condition_2"]["holds"] is None
    assert undefined["verdict"]["reading_2_barrblandskog"] == "keep_class"


def test_reading_3_better_cost_and_no_difference_on_degenerate_intervals():
    """Identical blocks: every draw equals the point estimate."""
    same = mixed()
    r3 = same["primary"]["reading_3"]
    assert r3["barrblandskog"]["comparison"] == "F1(e) - F1(a)"
    assert r3["barrblandskog"]["interval"] == [0.0, 0.0]
    assert r3["barrblandskog"]["interval_quantiles"] == [0.025, 0.975]
    assert r3["barrblandskog"]["better"] is False and r3["tallskog"]["cost"] is False
    assert r3["barrblandskog"]["worse"] is False
    assert same["verdict"]["reading_3"] == {"barrblandskog": "no_difference_shown",
                                            "pure_classes": "no_cost_shown"}
    # Main misses barrblandskog, f5 finds it: the interval is wholly above 0.
    better = mixed(im023_main__hard=NO_28)
    assert better["primary"]["reading_3"]["barrblandskog"]["interval"] == [1.0, 1.0]
    assert better["verdict"]["reading_3"]["barrblandskog"] == "better"
    # f5 misses barrblandskog, main finds it: wholly below 0, worse, not "no difference".
    worse = mixed(im023_f5__hard=NO_28)
    assert worse["primary"]["reading_3"]["barrblandskog"]["interval"] == [-1.0, -1.0]
    assert worse["primary"]["reading_3"]["barrblandskog"]["worse"] is True
    assert worse["verdict"]["reading_3"]["barrblandskog"] == "worse"
    # f5 predicts 28 on a pure pine stand main calls tallskog: a cost.
    kinds = KINDS + ["pine"]
    cost = mixed(kinds=kinds, im023_f5__hard=PERFECT + [28],
                 **{f"{n}__hard": (PERFECT if c == 29 else NO_28) + [1]
                    for n, c in f5.AMENDMENT_CELLS.items() if n != "im023_f5"},
                 **{f"{n}__share": PERFECT + [1] for n in f5.AMENDMENT_CELLS})
    tall = cost["primary"]["reading_3"]["tallskog"]
    assert tall["interval"][1] < 0 and tall["cost"] is True
    assert cost["primary"]["reading_3"]["granskog"]["cost"] is False
    assert cost["verdict"]["reading_3"]["pure_classes"] == "cost"


def test_reading_3_draws_no_conclusion_from_an_undefined_interval():
    kinds = ["pine", "bland", "none"]                    # no barrblandskog, no granskog
    hard = {f"{n}__hard": [1, 4, 0] for n in f5.AMENDMENT_CELLS}
    share = {f"{n}__share": [1, 4, 0] for n in f5.AMENDMENT_CELLS}
    report = mixed(kinds=kinds, **hard, **share)
    r3 = report["primary"]["reading_3"]
    assert r3["barrblandskog"]["interval"] == [None, None]
    assert r3["barrblandskog"]["undefined_draws"] == f5.AMENDMENT_PROTOCOL["bootstrap_samples"]
    assert r3["barrblandskog"]["better"] is None and r3["granskog"]["cost"] is None
    assert report["verdict"]["reading_3"] == {"barrblandskog": "no_conclusion",
                                              "pure_classes": "no_conclusion"}
    # A shown cost decides the pure classes even when the other interval is undefined.
    cost_hard = {f"{n}__hard": [1, 4, 0, 1] for n in f5.AMENDMENT_CELLS}
    cost_hard["im023_f5__hard"] = [1, 4, 0, 28]
    cost = mixed(kinds=["pine", "bland", "none", "pine"], **cost_hard,
                 **{k: v + [1] for k, v in share.items()})
    assert cost["primary"]["reading_3"]["granskog"]["cost"] is None
    assert cost["verdict"]["reading_3"]["pure_classes"] == "cost"


def test_reading_3_uses_two_sided_quantiles_of_the_shared_draws():
    """Eight blocks, main finding barrblandskog in four: F1(e) - F1(a) =
    1 - 2k/(k + 8) for k ~ Bin(8, 1/2) found blocks drawn. P(k >= 7) = 3.5 %
    lies between 2.5 % and 5 %, so the two quantile pairs fall on different k:
    2.5/97.5 % give [1/15, 7/9] (k = 7, 1), 5/95 % give [1/7, 3/5] (k = 6, 2)."""
    held = plots(KINDS, blocks=8)
    hard, share = roster()
    cells = {n: cell(held, hard[n], share[n]) for n in f5.AMENDMENT_CELLS}
    found = (held["PlotID"] == 3) & held["TractID"].isin([1, 2, 3, 4])
    cells["im023_main"].loc[(held["PlotID"] == 3) & ~found, "model_pred"] = 1
    report = score.mixed_report(held, cells, np.ones(len(held), bool), f5.AMENDMENT_PROTOCOL, HOLDS)
    blocks = score.block_ids(score.tract_block_frame(held), 50)
    volume = na.total_volume(held) > 0
    truth = na.derive_barrblandskog(held, species_fraction=0.7)[volume]
    sample = np.random.default_rng(20260818).integers(0, 8, size=(10000, 8))
    draws = score1.block_f1_draws(truth, {k: cells[c]["model_pred"].to_numpy()[volume] == 28
                                          for k, c in (("e", "im023_f5"), ("a", "im023_main"))},
                                  blocks[volume], sample)
    two_sided = np.quantile(draws["e"] - draws["a"], [0.025, 0.975]).tolist()
    one_sided = np.quantile(draws["e"] - draws["a"], [0.05, 0.95]).tolist()
    assert two_sided == pytest.approx([1 / 15, 7 / 9]) and one_sided == pytest.approx([1 / 7, 3 / 5])
    interval = report["primary"]["reading_3"]["barrblandskog"]["interval"]
    assert interval == pytest.approx(two_sided)
    assert interval[0] != pytest.approx(one_sided[0]) and interval[1] != pytest.approx(one_sided[1])


def straddling() -> dict:
    """Moment 5 on six blocks where each two-sided interval of readings 3 and
    6 spans 0: f5 beats its comparator in blocks 1-3 and loses in 4-6, or
    the reverse, symmetrically (equal point estimates).

    e (TESSERA f5) and pe (Prithvi f5) find barrblandskog in blocks 1-3 only,
    a (main) and pc (Prithvi control, share rule) in 4-6 only; e and pe miss
    pure pine and spruce in blocks 1-3, a and pb in 4-6.
    """
    held = plots(KINDS, blocks=6)
    hard, share = roster()
    cells = {n: cell(held, hard[n], share[n]) for n in f5.AMENDMENT_CELLS}
    first, second = held["TractID"] <= 3, held["TractID"] > 3
    barr, pure = held["PlotID"] == 3, held["PlotID"].isin([1, 2])
    for treated in ("im023_f5", "im023_prithvi_f5"):
        cells[treated].loc[barr & second, "model_pred"] = 1
        cells[treated].loc[pure & first, "model_pred"] = 3
    cells["im023_main"].loc[barr & first, "model_pred"] = 1
    cells["im023_prithvi_control"].loc[barr & first, na.FRACTION_COLUMNS] = SHARES[1]
    for compared in ("im023_main", "im023_prithvi_control"):
        cells[compared].loc[pure & second, "model_pred"] = 3
    return score.mixed_report(held, cells, np.ones(len(held), bool), f5.AMENDMENT_PROTOCOL, HOLDS)


def spans_zero(result: dict) -> bool:
    lower, upper = result["interval"]
    return lower < 0 < upper


def test_readings_3_and_6_read_the_bound_their_rule_names_on_intervals_spanning_0():
    """"Better" and condition 1 read the lower bound, "cost" and condition 2
    the upper: an interval spanning 0 shows no difference either way."""
    report = straddling()
    r3, r6 = report["primary"]["reading_3"], report["primary"]["reading_6"]
    assert all(spans_zero(r3[cls]) for cls in ("barrblandskog", *score.PURE))
    assert r3["barrblandskog"]["better"] is False and r3["barrblandskog"]["worse"] is False
    assert r3["tallskog"]["cost"] is False and r3["granskog"]["cost"] is False
    assert report["verdict"]["reading_3"] == {"barrblandskog": "no_difference_shown",
                                              "pure_classes": "no_cost_shown"}
    assert spans_zero(r6["condition_1"]) and r6["condition_1"]["comparison"] == "F1(pe) - F1(pc)"
    assert r6["condition_1"]["holds"] is False
    assert all(spans_zero(r6["condition_2"][cls]) for cls in score.PURE)
    assert r6["condition_2"]["tallskog"]["holds"] is True and r6["condition_2"]["granskog"]["holds"] is True
    assert r6["condition_2"]["holds"] is True
    assert report["verdict"]["reading_6_prithvi_f5"] == "not_good_results"


def test_reading_6_conditions_one_and_two_true_false_and_undefined():
    good = mixed(im023_prithvi_control__share=NO_28)     # pc misses barrblandskog, pe finds it
    r6 = good["primary"]["reading_6"]
    assert r6["condition_1"]["comparison"] == "F1(pe) - F1(pc)" and r6["condition_1"]["holds"] is True
    assert r6["condition_2"]["tallskog"]["comparison"] == "F1(pe) - F1(pb)"
    assert r6["condition_2"]["holds"] is True             # equal on pure classes: not below 0
    assert good["verdict"]["reading_6_prithvi_f5"] == "good_results"
    # pc as good as pe on barrblandskog: condition 1 fails.
    assert mixed()["primary"]["reading_6"]["condition_1"]["holds"] is False
    # pe predicts 28 on a pure spruce stand pb calls granskog: condition 2 fails.
    kinds = KINDS + ["spruce"]
    costly = mixed(kinds=kinds, im023_prithvi_f5__hard=PERFECT + [28],
                   im023_prithvi_control__share=NO_28 + [2],
                   **{f"{n}__hard": (PERFECT if c == 29 else NO_28) + [2]
                      for n, c in f5.AMENDMENT_CELLS.items() if n != "im023_prithvi_f5"},
                   **{f"{n}__share": PERFECT + [2] for n in f5.AMENDMENT_CELLS
                      if n != "im023_prithvi_control"})
    r6 = costly["primary"]["reading_6"]
    assert r6["condition_1"]["holds"] is True
    assert r6["condition_2"]["granskog"]["interval"][1] < 0
    assert r6["condition_2"]["granskog"]["holds"] is False and r6["condition_2"]["holds"] is False
    assert costly["verdict"]["reading_6_prithvi_f5"] == "not_good_results"
    # No granskog anywhere: condition 2 is undefined, so no conclusion.
    shares = {f"{n}__share": [1, 28, 4, 0] for n in f5.AMENDMENT_CELLS}
    shares["im023_prithvi_control__share"] = [1, 1, 4, 0]
    undefined = mixed(kinds=["pine", "barr", "bland", "none"],
                      **{f"{n}__hard": ([1, 28, 4, 0] if c == 29 else [1, 1, 4, 0])
                         for n, c in f5.AMENDMENT_CELLS.items()}, **shares)
    r6 = undefined["primary"]["reading_6"]
    assert r6["condition_1"]["holds"] is True and r6["condition_2"]["granskog"]["holds"] is None
    assert r6["condition_2"]["holds"] is None
    assert undefined["verdict"]["reading_6_prithvi_f5"] == "no_conclusion"


def test_reading_6_needs_all_three_conditions_and_a_false_one_decides():
    good = dict(im023_prithvi_control__share=NO_28)
    assert mixed(condition_3={"holds": False}, **good)["verdict"]["reading_6_prithvi_f5"] == \
        "not_good_results"
    evaluation = {"reading_2": {"condition_1": {"holds": True}, "condition_2": {"holds": True}},
                  "reading_3": {"barrblandskog": {"better": True, "worse": False},
                                "tallskog": {"cost": False}, "granskog": {"cost": False}}}
    for c1, c2, c3, verdict in [(True, True, True, "good_results"),
                                (None, True, True, "no_conclusion"),
                                (None, False, True, "not_good_results"),
                                (True, True, False, "not_good_results"),
                                (True, None, False, "not_good_results")]:
        evaluation["reading_6"] = {"condition_1": {"holds": c1}, "condition_2": {"holds": c2}}
        assert score.verdicts(evaluation, {"holds": c3})["reading_6_prithvi_f5"] == verdict


def test_reading_4_repeats_every_reading_without_contorta_plots_and_without_verdict():
    report = mixed(im023_prithvi_control__share=NO_28)
    sensitivity = report["sensitivity_without_contorta_plots"]
    assert report["support"]["excluded_in_sensitivity_contorta"] == 4
    assert report["primary"]["observations"] == {"volume": 24, "pure": 20}
    assert sensitivity["observations"] == {"volume": 20, "pure": 16}
    assert {"reading_2", "reading_3", "reading_6"} <= set(sensitivity) and "verdict" not in sensitivity
    assert report["reading_6_condition_3"] == HOLDS
    assert set(report["verdict"]) == {"reading_2_barrblandskog", "reading_3", "reading_6_prithvi_f5"}


def test_mixed_truth_must_reproduce_frozen_v1():
    held = plots(KINDS, blocks=2)
    held.loc[0, "nfi_forest"] = 2
    with pytest.raises(ValueError, match="truth v1"):
        mixed(held=held)


# ── reading 1 and reading 6, condition 3 ─────────────────────────────────────

def pair_report(a: str, b: str, lower: float, upper: float, supported: bool) -> dict:
    return {"pairs": {f"{a} vs {b}": {"oa_diff": (lower + upper) / 2, "diff_ci95": [lower, upper],
                                      "block_signflip_holm": 0.01 if supported else 0.5,
                                      "difference_supported": supported}}}


def test_condition_3_reads_the_reports_test_in_the_controls_favour_only():
    control, treated = "im023_prithvi_control", "im023_prithvi_f5"
    assert sorted((treated, control)) == [control, treated]    # OA(control) - OA(f5)
    worse = score.paired_condition(pair_report(control, treated, .02, .08, True), treated, control)
    assert worse["significantly_worse"] is True and worse["holds"] is False
    better = score.paired_condition(pair_report(control, treated, -.08, -.02, True), treated, control)
    assert better["holds"] is True
    unsupported = score.paired_condition(pair_report(control, treated, .02, .08, False), treated, control)
    assert unsupported["holds"] is True
    # The other alphabetical order: OA(treated) - OA(control).
    flipped = score.paired_condition(pair_report("a_f5", "b_control", -.08, -.02, True),
                                     "a_f5", "b_control")
    assert flipped["holds"] is False
    with pytest.raises(KeyError):
        score.paired_condition(pair_report("x", "y", 0, 0, False), treated, control)


def six_cells(held: pd.DataFrame, prithvi_f5_hard: list[int]) -> dict[str, pd.DataFrame]:
    """Every cell right on pine, spruce, bland, none, but Prithvi f5's hard head."""
    cells = {name: cell(held, [1, 2, 4, 0], [1, 2, 4, 0]) for name in f5.AMENDMENT_CELLS}
    cells["im023_prithvi_f5"] = cell(held, prithvi_f5_hard, [1, 2, 4, 0])
    return cells


def test_primary_report_covers_six_cells_and_condition_3_matches_the_mixed_path():
    held = plots(["pine", "spruce", "bland", "none"], blocks=12)
    baselines = {"NMD2023": (held["nfi_forest"].to_numpy(), np.full(len(held), 111))}
    protocol = dict(NFI_PROTOCOL, primary_population="all")
    worse = six_cells(held, [3, 3, 4, 0])                 # Prithvi f5 misses tall and gran
    report = score.primary_report(held, worse, baselines, protocol, f5.AMENDMENT_PROTOCOL)
    assert set(report["primary"]["scores"]) == set(f5.AMENDMENT_CELLS) | {"NMD2023"}
    assert len(report["primary"]["pairs"]) == 21
    assert report["schema"] == "nfi-amendment-f5-primary-v1"
    condition = report["reading_6_condition_3"]
    assert condition["pair"] == "im023_prithvi_control vs im023_prithvi_f5"
    assert condition["difference_supported"] is True and condition["holds"] is False
    assert score.prithvi_condition_3(held, worse, baselines, protocol) == condition
    equal = score.primary_report(held, six_cells(held, [1, 2, 4, 0]), baselines, protocol,
                                 f5.AMENDMENT_PROTOCOL)
    assert equal["reading_6_condition_3"]["holds"] is True
    assert "verdict" not in equal


# ── as in amendment 1: descriptive, conditions nothing ───────────────────────

def write_amendment_1_metas(directory: Path, amendment: dict, predictions: dict[str, str]) -> None:
    """Amendment 1's dump metadata, as its inference wrote it, per cell."""
    directory.mkdir(exist_ok=True)
    for name, digest in predictions.items():
        meta = {"cell": name, "amendment_protocol_id": na.AMENDMENT_PROTOCOL_ID,
                "holdout_manifest_sha256": amendment["amendment_1"]["manifest_sha256"],
                "checkpoint_sha256": amendment["cells"][name]["checkpoint"]["sha256"],
                "prediction_sha256": digest, "status": "success"}
        (directory / (na.dump_name(name) + ".meta.json")).write_text(json.dumps(meta))


def test_scorer_reports_whether_main_control_and_r4_predict_as_in_amendment_1(freeze):
    amendment = build(freeze)
    hashes = {name: f"{i:064x}" for i, name in enumerate(f5.AMENDMENT_CELLS, 1)}
    first = freeze.tmp / "amendment1_inference"
    write_amendment_1_metas(first, amendment, {"im023_main": hashes["im023_main"],
                                               "im023_control": "a" * 64, "r4": hashes["r4"]})
    report = score.amendment_1_predictions(first, amendment, hashes)
    assert report == {
        "im023_main": {"amendment_1_prediction_sha256": hashes["im023_main"],
                       "prediction_sha256": hashes["im023_main"], "prediction_sha256_equal": True},
        "im023_control": {"amendment_1_prediction_sha256": "a" * 64,
                          "prediction_sha256": hashes["im023_control"], "prediction_sha256_equal": False},
        "r4": {"amendment_1_prediction_sha256": hashes["r4"], "prediction_sha256": hashes["r4"],
               "prediction_sha256_equal": True}}


@pytest.mark.parametrize("edit", [
    {"cell": "r4"}, {"amendment_protocol_id": f5.AMENDMENT_PROTOCOL_ID},
    {"holdout_manifest_sha256": "0" * 64}, {"checkpoint_sha256": "1" * 64},
    {"prediction_sha256": "not a digest"},
])
def test_scorer_refuses_metadata_that_is_not_amendment_1s_dump_of_the_cell(freeze, edit):
    amendment = build(freeze)
    hashes = {name: "b" * 64 for name in f5.AMENDMENT_CELLS}
    first = freeze.tmp / "amendment1_inference"
    write_amendment_1_metas(first, amendment, {name: "b" * 64 for name in na.AMENDMENT_CELLS})
    path = first / (na.dump_name("im023_control") + ".meta.json")
    path.write_text(json.dumps(dict(json.loads(path.read_text()), **edit)))
    missing = first / (na.dump_name("r4") + ".meta.json")
    missing.unlink()
    with pytest.raises(ValueError, match="amendment 1's dump metadata refused") as refused:
        score.amendment_1_predictions(first, amendment, hashes)
    assert f"not amendment 1's dump of this im023_control checkpoint: {path}" in str(refused.value)
    assert f"missing: {missing}" in str(refused.value)


# ── inference and scoring CLIs on the synthetic freeze ──────────────────────

def fake_model(monkeypatch, cell_predictions: dict[int, dict[str, tuple[int, int]]], seen: dict):
    """Tile (by tessera fill) -> cell -> (hard class everywhere, share-rule label)."""
    by_file = {file: name for name, file in CHECKPOINT_FILES.items()}
    state = {}

    def load_model(checkpoint, device, **kwargs):
        state["cell"] = by_file[Path(checkpoint).name]
        state["classes"] = f5.AMENDMENT_CELLS[state["cell"]]
        seen[state["cell"]] = kwargs["backbone_name"]
        model = types.SimpleNamespace(fm_spec=types.SimpleNamespace(family="tessera"),
                                      ck_cfg={}, num_frames=1, frac_head=object())
        return model, 1, .5, 8

    def forward(model, inputs, device, return_fractions=False):
        assert return_fractions
        tile = round(float(inputs["img5d"].mean()) * 10)
        hard, share = cell_predictions[tile].get(state["cell"], (1, 1))
        logits = torch.zeros((1, state["classes"], 8, 8))
        logits[0, hard] = 5.0
        shares = torch.tensor(SHARES[share]).clamp(1e-4, 1 - 1e-4)
        frac_logits = torch.log(shares / (1 - shares)).view(1, 4, 1, 1).expand(1, 4, 8, 8)
        return logits, frac_logits

    # Amendment 1's predict function, which amendment 2 reuses, loads the model.
    monkeypatch.setattr(infer1.infcmp, "load_model", load_model)
    monkeypatch.setattr(infer1.infcmp, "_forward_from_inputs", forward)


def infer_argv(path, digest, name, checkpoint, out) -> list[str]:
    return ["infer", "--amendment-manifest", str(path), "--expected-amendment-sha256", digest,
            "--cell", name, "--checkpoint", str(checkpoint), "--out", str(out), "--device", "cpu"]


def test_preflight_refuses_every_cell_unless_all_checkpoints_are_pinned(freeze, monkeypatch, capsys):
    path, digest = write_amendment(freeze)
    argv = ["infer", "--amendment-manifest", str(path), "--expected-amendment-sha256", digest,
            "--preflight"]
    monkeypatch.setattr(sys, "argv", argv)
    infer.main()
    assert "preflight: 6 checkpoints as pinned" in capsys.readouterr().out
    freeze.checkpoints["im023_prithvi_control"].unlink()
    freeze.checkpoints["im023_main"].write_bytes(b"other bytes")
    with pytest.raises(ValueError, match="2 of 6 checkpoints missing or changed") as refused:
        infer.main()
    assert "im023_main: " in str(refused.value) and "im023_prithvi_control: " in str(refused.value)
    monkeypatch.setattr(sys, "argv", argv + ["--cell", "r4"])
    with pytest.raises(SystemExit):
        infer.main()
    monkeypatch.setattr(sys, "argv", argv[:-1] + ["--cell", "r4"])
    with pytest.raises(SystemExit):
        infer.main()


def test_inference_dumps_feed_both_scorers(freeze, monkeypatch, capsys):
    path, digest = write_amendment(freeze)
    seen = {}
    # Tile t0 (fill 0.1) holds pine, barr, lov; t1 (0.2) spruce, bland, none.
    fake_model(monkeypatch, {
        1: {"im023_f5": (28, 1), "im023_main": (28, 1), "im023_prithvi_f5": (28, 28)},
        2: {"im023_f5": (2, 2), "im023_main": (2, 2), "im023_prithvi_f5": (2, 2)}}, seen)
    dumps = freeze.tmp / "dumps"
    for name, checkpoint in freeze.checkpoints.items():
        out = dumps / na.dump_name(name)
        monkeypatch.setattr(sys, "argv", infer_argv(path, digest, name, checkpoint, out))
        infer.main()
        assert len(pd.read_parquet(out)) == len(freeze.held)
        with pytest.raises(ValueError, match="never overwrite"):
            infer.main()
    assert seen == {n: "prithvi_600m" if n in f5.PRITHVI_PAIR else "tessera_v1"
                    for n in f5.AMENDMENT_CELLS}
    _, amendment, _ = f5.load_amended_holdout(path, digest)
    for name in f5.AMENDMENT_CELLS:
        dump = na.verify_amendment_dump(dumps / na.dump_name(name), name, amendment)
        assert len(dump) == len(freeze.held)
    meta = json.loads((dumps / (na.dump_name("im023_prithvi_f5") + ".meta.json")).read_text())
    assert meta["amendment_protocol_id"] == f5.AMENDMENT_PROTOCOL_ID
    assert meta["holdout_manifest_sha256"] == digest
    assert "accuracy" not in capsys.readouterr().out
    monkeypatch.setattr(score.amendment1, "sample_nmd_unified",
                        lambda tif, e, n: (np.zeros(len(e), int), np.full(len(e), 111)))
    # Amendment 1 predicted main and r4 byte-identically, control otherwise.
    predicted = {name: json.loads((dumps / (na.dump_name(name) + ".meta.json")).read_text())
                 ["prediction_sha256"] for name in f5.AMENDMENT_CELLS}
    first = freeze.tmp / "amendment1_inference"
    write_amendment_1_metas(first, amendment, dict(
        {name: predicted[name] for name in na.AMENDMENT_CELLS}, im023_control="c" * 64))
    reports = {}
    for analysis in ("primary", "mixed"):
        out = freeze.tmp / f"{analysis}.json"
        argv = ["score", analysis, "--amendment-manifest", str(path),
                "--expected-amendment-sha256", digest, "--dump-dir", str(dumps),
                "--nmd2023", str(freeze.tmp / "nmd2023.tif"), "--out", str(out)]
        monkeypatch.setattr(sys, "argv", argv + ["--amendment1-inference-dir", str(first)])
        score.main()
        reports[analysis] = json.loads(out.read_text())
        assert reports[analysis]["protocol_id"] == f5.AMENDMENT_PROTOCOL_ID
        assert set(reports[analysis]["prediction_sha256"]) == set(f5.AMENDMENT_CELLS)
        assert {name: record["prediction_sha256_equal"] for name, record in
                reports[analysis]["amendment_1_predictions"].items()} == {
            "im023_main": True, "im023_control": False, "r4": True}
        with pytest.raises(ValueError, match="already exists"):
            score.main()
    # Without the directory nothing is compared, and the report says so.
    unpaired = freeze.tmp / "primary-unpaired.json"
    monkeypatch.setattr(sys, "argv", ["score", "primary", "--amendment-manifest", str(path),
                                      "--expected-amendment-sha256", digest, "--dump-dir", str(dumps),
                                      "--nmd2023", str(freeze.tmp / "nmd2023.tif"),
                                      "--out", str(unpaired)])
    score.main()
    assert json.loads(unpaired.read_text())["amendment_1_predictions"] is None
    assert reports["primary"]["fold_counts"]["im023_prithvi_f5"]["predicted_28"] == 3
    assert reports["mixed"]["reading_6_condition_3"] == reports["primary"]["reading_6_condition_3"]
    assert set(reports["mixed"]["verdict"]) == {"reading_2_barrblandskog", "reading_3",
                                                "reading_6_prithvi_f5"}


def test_dump_verification_binds_amendment_2(freeze, monkeypatch):
    """Amendment 1's verifier, with amendment 2 as the manifest it binds to."""
    path, digest = write_amendment(freeze)
    fake_model(monkeypatch, {1: {}, 2: {}}, {})
    out = freeze.tmp / na.dump_name("im023_prithvi_control")
    monkeypatch.setattr(sys, "argv", infer_argv(path, digest, "im023_prithvi_control",
                                                freeze.checkpoints["im023_prithvi_control"], out))
    infer.main()
    _, amendment, _ = f5.load_amended_holdout(path, digest)
    assert len(na.verify_amendment_dump(out, "im023_prithvi_control", amendment)) == len(freeze.held)
    with pytest.raises(ValueError, match="provenance"):
        na.verify_amendment_dump(out, "im023_prithvi_f5", amendment)
    meta_path = out.with_suffix(".parquet.meta.json")
    original = meta_path.read_text()
    for edit in (dict(amendment_protocol_id=na.AMENDMENT_PROTOCOL_ID),
                 dict(base_manifest_sha256="0" * 64), dict(observations=1)):
        meta_path.write_text(json.dumps(dict(json.loads(original), **edit)))
        with pytest.raises(ValueError, match="dump metadata does not match"):
            na.verify_amendment_dump(out, "im023_prithvi_control", amendment)
    meta_path.write_text(original)
    pd.read_parquet(out).assign(model_pred=28).to_parquet(out, index=False)
    meta_path.write_text(json.dumps(dict(json.loads(original), prediction_sha256=sha256_file(out))))
    with pytest.raises(ValueError, match="outside the cell's head"):
        na.verify_amendment_dump(out, "im023_prithvi_control", amendment)


def test_inference_refuses_a_checkpoint_other_than_the_cells(freeze, monkeypatch):
    path, digest = write_amendment(freeze)
    fake_model(monkeypatch, {1: {}, 2: {}}, {})
    out = freeze.tmp / "dumps" / na.dump_name("im023_prithvi_f5")
    monkeypatch.setattr(sys, "argv", infer_argv(path, digest, "im023_prithvi_f5",
                                                freeze.checkpoints["im023_prithvi_control"], out))
    with pytest.raises(ValueError, match="checkpoint differs from the amendment cell"):
        infer.main()
    assert not out.exists()
