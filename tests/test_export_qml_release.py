"""The QML release export on a synthetic plan with tiny fake models.

The world is test_prepare_qml_development's: every tile, plot, volume and
checkpoint is invented and no NFI data is read. Checkpoints and tiles pass
through the real sealed loaders; only the models are fakes.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

torch = pytest.importorskip("torch")
nn, F = torch.nn, torch.nn.functional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import export_qml_release as export
import extract_plot_features as epf
import prepare_qml_development as prep

from imint.eval import qml_export as qe
from imint.eval.fieldtruth import sha256_file
from imint.sealed_io import CheckpointIdentityError, _load_npz_for_inference
from tests.test_prepare_qml_development import (
    AUX, CROP, SIDE, WEST, build_world, pinned_consumer_check, rewrite_tile, write_tile,
)

#: The real inference module: its checkpoint loader and aux-name rule.
INFERENCE = epf._load_inference_comparison()
BACKBONES = {"prithvi600m_r2": "prithvi_600m", "tessera_r2": "tessera_v1"}
FRAMES = {"prithvi600m_r2": 4, "tessera_r2": 1}
IMAGE = "registry.invalid/imint@sha256:" + "b" * 64
ENVIRONMENT = {"source_payload_sha256": "c" * 64, "image_digest": "b" * 64, "device": "cpu"}
SOURCE = "a" * 40
#: The included plot-years of the planned world and their chosen tile.
INCLUDED = {("1", "1", 2020): "a_2020", ("1", "2", 2020): "a_2020", ("4", "1", 2020): "e_2020",
            ("4", "2", 2020): "a_2020", ("4", "3", 2020): "a_2020"}
#: A TESSERA embedding that differs at every pixel of a_2020, so a wrong crop
#: offset samples another vector.
PATTERN = (0.001 * np.arange(1, 129, dtype=np.float32)[:, None, None]
           * np.arange(1, SIDE * SIDE + 1, dtype=np.float32).reshape(SIDE, SIDE))

#: Registry name -> family, input modality and npz key, input channels, pooling.
FAMILIES = {"prithvi_600m": ("prithvi", "s2", "spectral", 24, 2),
            "tessera_v1": ("tessera", "tessera", "tessera", 128, 1)}


class FakeSegmentation(nn.Module):
    """Embed, pool as a decoder does, project to classes. The projection sits
    where find_classifier looks for each family."""

    def __init__(self, backbone: str, width: int, fill: float | None):
        super().__init__()
        self.family, modality, key, channels, self.pool = FAMILIES[backbone]
        torch.manual_seed(0)
        self.embed = nn.Conv2d(channels, width, 1, bias=False)
        if fill is not None:
            nn.init.constant_(self.embed.weight, fill)
        projection = nn.Conv2d(width, 3, 1)
        if self.family == "tessera":
            self.classifier = projection
        else:
            self.head = nn.Module()
            self.head.head = nn.Sequential(nn.Identity(), nn.Dropout2d(0.1), projection)
        self.fm_spec = SimpleNamespace(name=backbone, family=self.family, input_bands={modality: key})

    def forward(self, image):
        feature = self.embed(image)
        if self.pool > 1:
            feature = F.avg_pool2d(feature, self.pool)
        logits = (self.classifier if self.family == "tessera" else self.head.head)(feature)
        return F.interpolate(logits, size=image.shape[-2:], mode="bilinear", align_corners=False)


class FakeInference:
    """The part of inference_comparison the export calls, with tiny models."""

    inference_aux_names = staticmethod(INFERENCE.inference_aux_names)

    def __init__(self, *, widths: dict | None = None, fill: float | None = None,
                 fail: str | None = None, hookless: str | None = None):
        self.widths = {BACKBONES[arm]: width for arm, width in qe.WIDTHS.items()} | (widths or {})
        self.fill, self.fail, self.hookless = fill, fail, hookless
        self.forwarded: list[tuple[str, str, tuple[str, ...]]] = []

    def load_model(self, path, device, backbone_name=None, img_size=None, *, expected_checkpoint_sha256=None,
                   expected_checkpoint_size=None, return_checkpoint_config=False):
        checkpoint = INFERENCE._load_checkpoint_for_inference(
            path, map_location="cpu", expected_sha256=expected_checkpoint_sha256,
            expected_size=expected_checkpoint_size)
        config = checkpoint["config"]
        model = FakeSegmentation(backbone_name, self.widths[backbone_name], self.fill).eval()
        model.num_frames = config["num_temporal_frames"]
        model.n_aux_channels = len(config["enabled_aux_names"])
        assert return_checkpoint_config
        return model, 1, 0.5, img_size, dict(config)

    def run_inference(self, model, tile_path, device, img_size=224, return_probs=False, aux_channel_names=None,
                      expected_tile_sha256=None, expected_tile_size=None):
        name = Path(tile_path).stem
        self.forwarded.append((model.fm_spec.name, name, tuple(aux_channel_names)))
        if name == self.fail:
            raise ValueError("cannot build SAR input")
        data, buffer = _load_npz_for_inference(tile_path, expected_sha256=expected_tile_sha256,
                                               expected_size=expected_tile_size)
        try:
            [key] = model.fm_spec.input_bands.values()
            image = np.asarray(data[key], dtype=np.float32)
        finally:
            data.close()
            buffer.close()
        _, height, width = image.shape
        side = min(img_size, height, width)
        top, left = (height - side) // 2, (width - side) // 2
        if name == self.hookless:
            return np.full((3, side, side), 1 / 3, np.float32), None, None
        batch = torch.from_numpy(image[:, top:top + side, left:left + side].copy()).unsqueeze(0)
        with torch.no_grad():
            return torch.softmax(model(batch), 1).squeeze(0).numpy(), None, None


def save_checkpoint(path: Path, config: dict) -> dict:
    path.parent.mkdir(parents=True)
    torch.save({"config": config, "model_state_dict": {}}, path)
    return {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": sha256_file(path)}


def build_release_world(tmp_path: Path, configs: dict | None = None) -> tuple[list[str], list[str]]:
    """Plan PR1's world with R2 checkpoints in the freeze; return the plan's
    and the export's arguments, the latter without --out-dir."""
    args = build_world(tmp_path)
    rewrite_tile(tmp_path / "cohort" / "a_2020.npz", tessera=PATTERN)
    freeze = tmp_path / "freeze" / "manifest.json"
    manifest = json.loads(freeze.read_text())
    identities = {}
    for arm, backbone in BACKBONES.items():
        config = {"enabled_aux_names": AUX[arm], "num_temporal_frames": FRAMES[arm],
                  **(configs or {}).get(arm, {})}
        identities[arm] = save_checkpoint(tmp_path / "checkpoints" / arm / "best_model.pt", config)
        manifest["cells"][arm].update(checkpoint=identities[arm], backbone=backbone)
    freeze.write_text(json.dumps(manifest))
    args[args.index("--freeze-manifest-sha256") + 1] = sha256_file(freeze)
    plan = tmp_path / "plan"
    prep.main(args + ["--out-dir", str(plan)])
    checkpoints = [value for arm, identity in identities.items()
                   for value in ("--checkpoint", arm, identity["path"], str(identity["bytes"]), identity["sha256"])]
    return args, ["--plan-dir", str(plan), "--plan-sha256", sha256_file(plan / qe.PLAN_FILE),
                  "--freeze-dir", str(tmp_path / "freeze"),
                  "--checkpoint-inputs", args[args.index("--checkpoint-inputs") + 1],
                  "--plot-index", args[args.index("--plot-index") + 1], *checkpoints,
                  "--feature-cache", str(tmp_path / "feature_cache"),
                  "--runtime-manifest", str(tmp_path / "runtime.json"), "--source-git-sha", SOURCE,
                  "--runtime-image", IMAGE, "--device", "cpu"]


@pytest.fixture
def runtime(tmp_path, monkeypatch) -> dict:
    """What verify_runtime returns in a sealed image, for this interpreter."""
    freeze = tmp_path / "model-pip-freeze.txt"
    freeze.write_text("numpy==2.2.6\ntorch @ https://download.invalid/torch-2.10.0.whl\n")
    record = {"image": {"ref": IMAGE, "digest": "b" * 64}, "source": {"git_sha": SOURCE, "payload_sha256": "c" * 64},
              "environments": {"model": {"python": {"path": sys.executable},
                                         "pip_freeze": {"path": str(freeze), "sha256": sha256_file(freeze)}}}}

    def verify(path, *, source_git_sha, image_ref):
        assert (path, source_git_sha, image_ref) == (tmp_path / "runtime.json", SOURCE, IMAGE)
        return record
    monkeypatch.setattr(export, "verify_runtime", verify)
    monkeypatch.setattr(export, "snapshot_tree", lambda root: [{"path": str(root)}])
    monkeypatch.setattr(export, "tree_payload_sha256", lambda entries: record["source"]["payload_sha256"])
    return record


def run_export(monkeypatch, args: list[str], out: Path, fake: FakeInference | None = None):
    fake = fake or FakeInference()
    monkeypatch.setattr(export, "_load_inference_comparison", lambda: fake)
    return export.main(args + ["--out-dir", str(out)]), fake


def feature_rows(out: Path, representation: dict) -> pa.Table:
    return pa.concat_tables([pq.read_table(out / record["path"]) for record in representation["features"]])


def keyed_tiles(table: pa.Table) -> dict:
    return dict(zip(zip(*(table[c].to_pylist() for c in ("TractID", "PlotID", "Year")), strict=True),
                    table["tile_name"].to_pylist(), strict=True))


def test_release_holds_both_arms_on_the_chosen_tiles(tmp_path, monkeypatch, runtime):
    _, args = build_release_world(tmp_path)
    out = tmp_path / "release"
    manifest, fake = run_export(monkeypatch, args, out)
    plan_dir = tmp_path / "plan"
    plan = json.loads((plan_dir / qe.PLAN_FILE).read_text())
    assert json.loads((out / qe.MANIFEST_FILE).read_text()) == manifest
    assert sorted(p.name for p in out.iterdir()) == sorted(
        [*qe.FILE_NAMES.values(), qe.MANIFEST_FILE, "prithvi600m_r2-000.parquet", "tessera_r2-000.parquet"])
    for name in qe.FILE_NAMES.values():
        assert (out / name).read_bytes() == (plan_dir / name).read_bytes()
    assert manifest["artifacts"] == plan["artifacts"]
    assert manifest["producer"] == {
        "repository": "TobiasEdman/imintengine", "revision": SOURCE, "image": IMAGE,
        "packages": {"numpy": "2.2.6", "torch": "https://download.invalid/torch-2.10.0.whl"}}
    assert {key: manifest[key] for key in ("purpose", "inventory_partition", "holdout", "selection",
                                           "coordinates", "truth_source", "truth_rule")} == {
        key: plan[key] for key in ("purpose", "inventory_partition", "holdout", "selection",
                                   "coordinates", "truth_source", "truth_rule")}

    freeze = json.loads((tmp_path / "freeze" / "manifest.json").read_text())
    common = {"kind": "classifier-input-hook", "rung": 2, "auxiliary_source": "checkpoint-config",
              "compatibility": {"inputs_report_sha256": plan["checkpoint_inputs_sha256"]}}
    expected = {
        "prithvi600m_r2": {**common, "width": 256, "backbone": "prithvi_600m", "modalities": ["s2"],
                           "time_inputs": ["s2 frame 0: Year-1", "s2 frame 1: Year", "s2 frame 2: Year",
                                           "s2 frame 3: Year"],
                           "source_product": {
                               "name": "Copernicus Sentinel-2 MSI L2A",
                               "version": "mixed: the provider varies per tile, DES s2_msi_l2a or CDSE "
                                          "SENTINEL2_L2A; the tiles do not record which, and every tile "
                                          "is bound by its sha256 in tiles.parquet"},
                           "auxiliary_channels": ["dem", "height"]},
        "tessera_r2": {**common, "width": 128, "backbone": "tessera_v1", "modalities": ["tessera"],
                       "time_inputs": ["tessera frame 0: Year"],
                       "source_product": {"name": "geotessera", "version": "0.10.2"},
                       "auxiliary_channels": ["dem"]},
    }
    for arm, representation in manifest["representations"].items():
        cell = freeze["cells"][arm]["checkpoint"]
        assert {k: v for k, v in representation.items() if k != "features"} == {
            **expected[arm], "checkpoint": {"name": f"{arm}/best_model.pt", "bytes": cell["bytes"],
                                            "sha256": cell["sha256"]},
            "crop": {"size_px": CROP, "placement": "centre", "interpolation": "bilinear", "align_corners": True}}
        table = feature_rows(out, representation)
        assert keyed_tiles(table) == INCLUDED
        assert table["validity"].to_pylist() == ["valid"] * len(INCLUDED)
        assert table.schema.equals(qe.feature_schema(qe.WIDTHS[arm]))
    # Only the tiles of included plot-years are forwarded, each arm with its checkpoint's channels.
    assert fake.forwarded == [(BACKBONES[arm], tile, tuple(AUX[arm]))
                              for arm in qe.ARMS for tile in ("a_2020", "e_2020")]


def test_the_sampled_pixel_is_the_plot_pixel_inside_the_crop(tmp_path, monkeypatch, runtime):
    _, args = build_release_world(tmp_path)
    manifest, _ = run_export(monkeypatch, args, tmp_path / "release")
    table = feature_rows(tmp_path / "release", manifest["representations"]["tessera_r2"])
    weights = FakeSegmentation("tessera_v1", 128, None).embed.weight.detach().numpy()[:, :, 0, 0]
    vectors = np.column_stack([table[f"f{i:03d}"].to_numpy() for i in range(128)])
    rows = dict(zip(keyed_tiles(table), vectors, strict=True))
    for key, (row, col) in {("1", "1", 2020): (5, 5), ("1", "2", 2020): (6, 6), ("4", "3", 2020): (9, 9)}.items():
        np.testing.assert_allclose(rows[key], weights @ PATTERN[:, row, col], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("fake, failure", [
    (dict(fail="e_2020"), "tile-failed on e_2020"),
    (dict(hookless="a_2020"), "missing-hook on a_2020"),
    (dict(fill=0.0), "all-zero vector on a_2020"),
    (dict(fill=math.nan), "non-finite vector on a_2020"),
])
def test_a_loss_after_inference_fails_the_run_and_writes_no_manifest(tmp_path, monkeypatch, runtime,
                                                                     fake, failure):
    _, args = build_release_world(tmp_path)
    with pytest.raises(export.ReleaseFailure, match=failure):
        run_export(monkeypatch, args, tmp_path / "release", FakeInference(**fake))
    assert not (tmp_path / "release").exists()


def cache_records(tmp_path: Path) -> list[str]:
    return sorted(path.name for path in (tmp_path / "feature_cache").iterdir())


def test_a_rerun_after_a_failure_reuses_the_tiles_already_cached(tmp_path, monkeypatch, runtime):
    _, args = build_release_world(tmp_path)
    with pytest.raises(export.ReleaseFailure, match="tile-failed on e_2020"):
        run_export(monkeypatch, args, tmp_path / "failed", FakeInference(fail="e_2020"))
    assert not (tmp_path / "failed").exists()
    assert len(cache_records(tmp_path)) == 1 and not cache_records(tmp_path)[0].startswith(".")
    rerun, fake = run_export(monkeypatch, args, tmp_path / "rerun")
    # Prithvi's a_2020 survived the failed run; everything else is inferred now.
    assert fake.forwarded == [("prithvi_600m", "e_2020", ("dem", "height")),
                              ("tessera_v1", "a_2020", ("dem",)), ("tessera_v1", "e_2020", ("dem",))]
    assert len(cache_records(tmp_path)) == 4
    again, fake = run_export(monkeypatch, args, tmp_path / "again")
    assert fake.forwarded == []
    for arm in qe.ARMS:
        assert feature_rows(tmp_path / "again", again["representations"][arm]).equals(
            feature_rows(tmp_path / "rerun", rerun["representations"][arm]))


def test_a_new_source_tree_image_or_device_recomputes_every_record(tmp_path, monkeypatch, runtime):
    _, args = build_release_world(tmp_path)
    every = [(BACKBONES[arm], tile, tuple(AUX[arm])) for arm in qe.ARMS for tile in ("a_2020", "e_2020")]
    assert run_export(monkeypatch, args, tmp_path / "first")[1].forwarded == every
    assert run_export(monkeypatch, args, tmp_path / "same")[1].forwarded == []
    runtime["source"]["payload_sha256"] = "e" * 64          # any edit to the verified tree
    assert run_export(monkeypatch, args, tmp_path / "tree")[1].forwarded == every
    runtime["image"]["digest"] = "f" * 64                    # another image, so other packages
    assert run_export(monkeypatch, args, tmp_path / "image")[1].forwarded == every
    on_meta = list(args)
    on_meta[on_meta.index("--device") + 1] = "meta"
    assert run_export(monkeypatch, on_meta, tmp_path / "device")[1].forwarded == every
    assert run_export(monkeypatch, on_meta, tmp_path / "device_again")[1].forwarded == []


def cached_tile(tmp_path: Path) -> tuple[export.FeatureCache, export.TileWork, np.ndarray]:
    cache = export.FeatureCache(tmp_path / "cache", ENVIRONMENT)
    tile = export.TileWork("t", tmp_path / "t.npz", "a" * 64, 1, SIDE, SIDE,
                           np.array([[5, 5], [6, 7]]), np.array([0, 1]))
    vectors = np.random.default_rng(0).uniform(0.5, 1.0, (2, 128)).astype(np.float32)
    cache.store(cache.key("tessera_r2", "b" * 64, tile, CROP), vectors)
    return cache, tile, vectors


def test_a_cached_record_is_reused_only_under_its_exact_key(tmp_path):
    cache, tile, vectors = cached_tile(tmp_path)
    np.testing.assert_array_equal(cache.load(cache.key("tessera_r2", "b" * 64, tile, CROP)), vectors)
    changed = {
        "checkpoint": cache.key("tessera_r2", "d" * 64, tile, CROP),
        "tile": cache.key("tessera_r2", "b" * 64, export.TileWork(
            "t", tile.path, "e" * 64, 1, SIDE, SIDE, tile.pixels, tile.positions), CROP),
        "pixels": cache.key("tessera_r2", "b" * 64, export.TileWork(
            "t", tile.path, tile.sha256, 1, SIDE, SIDE, np.array([[5, 5], [7, 6]]), tile.positions), CROP),
        "crop": cache.key("tessera_r2", "b" * 64, tile, CROP - 2),
        **{f"environment {name}": export.FeatureCache(tmp_path / "cache", {**ENVIRONMENT, name: "other"}).key(
            "tessera_r2", "b" * 64, tile, CROP) for name in ENVIRONMENT},
    }
    for change, key in changed.items():
        assert cache.load(key) is None, change


def test_an_invalid_cached_record_is_refused_not_reused(tmp_path):
    cache, tile, _ = cached_tile(tmp_path)
    key = cache.key("tessera_r2", "b" * 64, tile, CROP)
    [record] = (tmp_path / "cache").glob("*.npz")
    np.savez(record, key=np.frombuffer(export.canonical(key), dtype=np.uint8),
             features=np.zeros((2, 128), np.float32))
    with pytest.raises(ValueError, match="remove it to recompute"):
        cache.load(key)
    with pytest.raises(FileExistsError):
        cache.store(key, np.ones((2, 128), np.float32))
    assert [p.name for p in (tmp_path / "cache").iterdir()] == [record.name]


def test_a_hooked_width_other_than_the_contract_is_refused(tmp_path, monkeypatch, runtime):
    _, args = build_release_world(tmp_path)
    with pytest.raises(ValueError, match="hooked width 64, the contract's is 128"):
        run_export(monkeypatch, args, tmp_path / "release", FakeInference(widths={"tessera_v1": 64}))
    assert not (tmp_path / "release").exists()


@pytest.mark.parametrize("names, message", [
    ([], "must come from the checkpoint configuration"),
    (["height"], "differ from the approved report"),
])
def test_auxiliary_channels_come_only_from_the_checkpoint_configuration(tmp_path, monkeypatch, runtime,
                                                                        names, message):
    _, args = build_release_world(tmp_path, configs={"tessera_r2": {"enabled_aux_names": names}})
    with pytest.raises(ValueError, match=message):
        run_export(monkeypatch, args, tmp_path / "release")


def test_there_is_no_auxiliary_flag_to_fall_back_on(tmp_path, monkeypatch, runtime):
    _, args = build_release_world(tmp_path)
    with pytest.raises(SystemExit) as stopped:
        run_export(monkeypatch, args + ["--enable-markfukt"], tmp_path / "release")
    assert stopped.value.code == 2


def test_a_checkpoint_other_than_its_frozen_identity_is_refused(tmp_path, monkeypatch, runtime):
    _, args = build_release_world(tmp_path)
    position = args.index("tessera_r2") + 3
    stated = list(args)
    stated[position] = "f" * 64
    with pytest.raises(ValueError, match="differs from the frozen cell"):
        run_export(monkeypatch, stated, tmp_path / "stated")
    checkpoint = Path(args[args.index("tessera_r2") + 1])
    data = checkpoint.read_bytes()
    checkpoint.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))   # same size, other bytes
    with pytest.raises(CheckpointIdentityError, match="sha256 mismatch"):
        run_export(monkeypatch, args, tmp_path / "changed")
    assert not (tmp_path / "stated").exists() and not (tmp_path / "changed").exists()


def test_an_altered_plan_is_refused(tmp_path, monkeypatch, runtime):
    _, args = build_release_world(tmp_path)
    exclusions = tmp_path / "plan" / "exclusions.parquet"
    original = exclusions.read_bytes()
    exclusions.write_bytes(original + b"\0")
    with pytest.raises(ValueError, match="exclusions: differs from the plan's record"):
        run_export(monkeypatch, args, tmp_path / "table")
    exclusions.write_bytes(original)
    plan = tmp_path / "plan" / qe.PLAN_FILE
    plan.write_text(plan.read_text().replace('"approved_by": null', '"approved_by": "someone"'))
    with pytest.raises(ValueError, match="approved SHA-256"):
        run_export(monkeypatch, args, tmp_path / "plan_json")


def reduced_bound_export(tmp_path, monkeypatch, args) -> tuple[dict, int]:
    """Export once, then again with the bound one byte under the single
    Prithvi shard, so that arm must split."""
    whole, _ = run_export(monkeypatch, args, tmp_path / "whole")
    [single] = whole["representations"]["prithvi600m_r2"]["features"]
    bound = single["bytes"] - 1
    monkeypatch.setattr(qe, "MAX_ARTIFACT_BYTES", bound)
    manifest, _ = run_export(monkeypatch, args, tmp_path / "release")
    return manifest, bound


def test_shards_split_under_a_reduced_bound_and_stay_contiguous_and_complete(tmp_path, monkeypatch, runtime):
    _, args = build_release_world(tmp_path)
    manifest, bound = reduced_bound_export(tmp_path, monkeypatch, args)
    records = manifest["representations"]["prithvi600m_r2"]["features"]
    assert len(records) > 1
    assert [r["path"] for r in records] == [f"prithvi600m_r2-{n:03d}.parquet" for n in range(len(records))]
    assert all(r["bytes"] <= bound and r["rows"] >= 1 for r in records)
    whole = feature_rows(tmp_path / "whole", json.loads(
        (tmp_path / "whole" / qe.MANIFEST_FILE).read_text())["representations"]["prithvi600m_r2"])
    assert feature_rows(tmp_path / "release", manifest["representations"]["prithvi600m_r2"]).equals(whole)
    assert list(keyed_tiles(whole)) == sorted(INCLUDED)


def test_release_passes_the_pinned_consumer_with_its_holdout_check(tmp_path, monkeypatch, runtime):
    plan_args, args = build_release_world(tmp_path)
    manifest, _ = reduced_bound_export(tmp_path, monkeypatch, args)
    assert len(manifest["representations"]["prithvi600m_r2"]["features"]) > 1
    record = pinned_consumer_check(tmp_path, tmp_path / "release", plan_args)
    assert record["holdout_check"]["result"] == "plans no frozen holdout plot-year"
    assert record["holdout_check"]["frozen_plot_years"] == 1
    plan = json.loads((tmp_path / "plan" / qe.PLAN_FILE).read_text())
    assert record["counts"]["planned"] == plan["counts"]["planned"]
    assert record["counts"]["included"] == plan["counts"]["included"] == len(INCLUDED)
    assert record["counts"]["excluded_by_stage"] == {"planned": 4}
    assert record["counts"]["zero_vectors_verified"] == {"prithvi600m_r2": 0, "tessera_r2": 0}


@pytest.mark.parametrize("family, frames", [("tessera", None), ("prithvi", 4)])
@pytest.mark.parametrize("height, width, size", [(17, 23, 12), (23, 17, 12), (9, 30, 12), (13, 13, 20)])
def test_centre_crop_is_the_crop_the_real_input_builder_applies(tmp_path, family, frames, height, width, size):
    """The fake inference copies the crop arithmetic; this pins centre_crop to
    the real builder run_inference uses for both arms, on odd and non-square tiles."""
    tile = tmp_path / "t.npz"
    np.savez(tile, spectral=np.full((24, height, width), 0.1, np.float32),
             tessera=np.ones((128, height, width), np.float32), year=2020,
             doy=np.array([280, 150, 180, 210]), easting=500_000.0, northing=6_500_000.0)
    inputs = INFERENCE._build_inference_inputs(str(tile), "cpu", size, [], family=family, num_frames=frames)
    try:
        assert (inputs["y0"], inputs["x0"], inputs["crop_sz"]) == qe.centre_crop(
            height=height, width=width, size=size)
    finally:
        INFERENCE._close_inference_inputs(inputs)


def test_sampling_declaration_is_what_sample_feature_does():
    rows, cols = np.array([0, 4, 5]), np.array([5, 2, 0])
    coarse = torch.arange(18, dtype=torch.float32).reshape(1, 2, 3, 3)
    resized = F.interpolate(coarse, size=(6, 6), mode=qe.SAMPLING["interpolation"],
                            align_corners=qe.SAMPLING["align_corners"])
    np.testing.assert_allclose(epf._sample_feature(coarse, rows, cols, 6), resized[0][:, rows, cols].T.numpy())
    full = torch.rand(1, 2, 6, 6)
    same = F.interpolate(full, size=(6, 6), mode=qe.SAMPLING["interpolation"],
                         align_corners=qe.SAMPLING["align_corners"])
    torch.testing.assert_close(same, full)   # so the declaration also holds where no resize happens
    np.testing.assert_array_equal(epf._sample_feature(full, rows, cols, 6), full[0][:, rows, cols].T.numpy())


@pytest.mark.parametrize("lag", [1, None])
def test_the_export_refuses_a_tile_whose_tessera_year_is_not_its_year(tmp_path, lag):
    tile = tmp_path / "t_2025.npz"
    write_tile(tile, year=2025, west=WEST, tessera_lag=lag)
    inventory = pa.table({"tile_name": ["t_2025"], "Year": pa.array([2025], pa.int64()),
                          "sha256": [sha256_file(tile)]})
    key = ("1", "1", 2025)
    with pytest.raises(ValueError, match="another year than its own"):
        export.tile_work([key], {key: "t_2025"}, {key: (5, 5)}, inventory, {"t_2025": tile},
                         {"tessera_r2": CROP})


def test_tessera_source_product_is_the_one_tile_readiness_requires(tmp_path):
    tile = tmp_path / "t.npz"
    write_tile(tile, year=2020, west=WEST)
    product = export.TESSERA_SOURCE_PRODUCT
    rewrite_tile(tile, tessera_source=np.str_(f"{product['name']}-{product['version']}"))
    assert prep.tile_readiness(tile)[1] is None
    rewrite_tile(tile, tessera_source=np.str_(f"{product['name']}-0.10.1"))
    with pytest.raises(ValueError, match="unpromoted Tessera source"):
        prep.tile_readiness(tile)


def test_producer_identity_is_the_verified_model_environment(tmp_path, monkeypatch, runtime):
    producer, verified = export.producer_identity(tmp_path / "runtime.json", SOURCE, IMAGE)
    assert verified is runtime
    assert producer["packages"] == {"numpy": "2.2.6", "torch": "https://download.invalid/torch-2.10.0.whl"}
    model = runtime["environments"]["model"]
    model["python"]["path"] = "/opt/venvs/model/bin/python"
    with pytest.raises(ValueError, match="verified model interpreter"):
        export.producer_identity(tmp_path / "runtime.json", SOURCE, IMAGE)
    model["python"]["path"] = sys.executable
    Path(model["pip_freeze"]["path"]).write_text("numpy==2.2.7\n")
    with pytest.raises(ValueError, match="changed after verification"):
        export.producer_identity(tmp_path / "runtime.json", SOURCE, IMAGE)
    monkeypatch.setattr(export, "tree_payload_sha256", lambda entries: "d" * 64)
    with pytest.raises(ValueError, match="verified source tree"):
        export.producer_identity(tmp_path / "runtime.json", SOURCE, IMAGE)


@pytest.mark.parametrize("freeze", [b"", b"-e git+https://x/y.git#egg=y\n", b"numpy==\n",
                                    b"numpy==1.0\nnumpy==2.0\n"])
def test_unexpected_pip_freeze_lines_are_refused(freeze):
    with pytest.raises(ValueError):
        export.freeze_packages(freeze)


def spec_model(family: str, modality: str, frames: int) -> SimpleNamespace:
    return SimpleNamespace(fm_spec=SimpleNamespace(family=family, input_bands={modality: modality}),
                           num_frames=frames)


def test_time_inputs_name_the_sar_baseline_and_refuse_tile_dependent_frames():
    assert export.time_inputs(spec_model("prithvi", "s2", 1), ["delta_vv", "dem"]) == [
        "s2 frame 0: Year", "s1_vv_vh_2016: the 2016 baseline of delta_vv"]
    with pytest.raises(ValueError, match="depend on the tile's 2016 frame"):
        export.time_inputs(spec_model("prithvi", "s2", 5), [])
    with pytest.raises(ValueError, match="no time-input rule"):
        export.time_inputs(spec_model("clay", "s2", 1), [])
