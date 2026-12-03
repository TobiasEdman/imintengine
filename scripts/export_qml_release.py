#!/usr/bin/env python3
"""Export the QML development release: both R2 arms' features for a plan.

Task 0182, step 2 of 3. The input is a plan directory written by
``prepare_qml_development.py`` and approved by the SHA-256 of its plan.json.
The output is a new release directory that qml-eo ``import-export`` accepts:
the plan's four tables copied byte for byte, each arm's feature shards
``<arm>-000.parquet`` upward, and manifest.json, written last and create-only.

Every input is authenticated before a model is built. plan.json is checked
against its approved digest and its tables against plan.json. The freeze
manifest and the checkpoint-input report are checked against the digests the
plan records. Each checkpoint must be its frozen R2 cell's, and the plot index
must be the plan's truth source. Each tile is checked against its SHA-256 in
tiles.parquet. Auxiliary channels come from the checkpoint configuration only;
there is no flag for them.

Inference reuses the sealed pieces of ``extract_plot_features``:
``load_model`` with the checkpoint identity, ``run_inference`` with the tile
identity, the hook on the input of the final class projection and
``_sample_feature``. Each arm runs over the chosen tiles of the included
plot-years. Its hooked map is sampled at each plot pixel inside the arm's
centre crop. Each tile's vectors go to ``--feature-cache`` as soon as they
exist, one create-only record per arm and tile. A record is reused only when
its whole key matches: the arm, the checkpoint and tile SHA-256, the exact
plot pixels, and a digest of the code and crop declaration that produce it.
The release is assembled from the cache alone.

A failed tile, a missing hook, or a non-finite or all-zero vector fails the
run before the release directory exists (owner decision 2026-12-02). Fix the
cause and rerun the same plan: the records already written are reused.
Nothing is reselected, and no exclusion after inference is ever written.

    python scripts/export_qml_release.py \\
        --plan-dir /data/qml/development_plan --plan-sha256 <hex> \\
        --freeze-dir <freeze> --checkpoint-inputs <r2_inputs.json> \\
        --plot-index /data/nfi/nfi_index_v5_2026-10-24.parquet \\
        --checkpoint prithvi600m_r2 <path> <bytes> <sha256> \\
        --checkpoint tessera_r2 <path> <bytes> <sha256> \\
        --feature-cache /data/qml/feature_cache \\
        --runtime-manifest /opt/provenance/runtime.json \\
        --source-git-sha <40 hex> --runtime-image <repository@sha256:...> \\
        --out-dir /data/qml/development_release
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from extract_plot_features import (
    _load_inference_comparison, _sample_feature, register_preclassifier_hook,
)
from prepare_qml_development import (
    PROGRESS_EVERY, arm_crops, arm_requirements, declared_tiles, sha256_arg,
)

from imint.crop_distill_runtime import snapshot_tree, tree_payload_sha256, verify_runtime
from imint.eval.fieldtruth import (
    NFI_KEY, load_frozen_holdout, observation_keys, read_verified_parquet, require_columns,
    sha256_file,
)
from imint.eval.qml_export import (
    ARMS, AUXILIARY_SOURCE, CONSUMER, CROP_PLACEMENT, FEATURE_KIND, FILE_NAMES,
    INVENTORY_PARTITION, PLAN_FILE, PLAN_SCHEMA, PRODUCER_REPOSITORY, PURPOSE, REASONS,
    SAMPLING, TABLE_SCHEMAS, WIDTHS, centre_crop, feature_schema, feature_table,
    in_centre_crop, publish_artifact, shard_name, write_feature_shards, write_manifest,
)
from imint.fetch import CDSE_COLLECTION, COLLECTION as DES_COLLECTION
from imint.sealed_io import _load_npz_for_inference

REPO = Path(__file__).resolve().parents[1]
#: The TESSERA product of every chosen tile: the freeze's tile_readiness,
#: which the plan ran on each, refuses any other ``tessera_source``.
TESSERA_SOURCE_PRODUCT = MappingProxyType({"name": "geotessera", "version": "0.10.2"})
#: The Prithvi arm's spectral input. Tiles were fetched from either provider
#: and none records which; the bytes of each are fixed by tiles.parquet
#: (owner decision 2026-12-02: declare it mixed).
PRITHVI_SOURCE_PRODUCT = MappingProxyType({
    "name": "Copernicus Sentinel-2 MSI L2A",
    "version": (f"mixed: the provider varies per tile, DES {DES_COLLECTION} or CDSE {CDSE_COLLECTION}; "
                "the tiles do not record which, and every tile is bound by its sha256 in tiles.parquet"),
})
SOURCE_PRODUCTS = MappingProxyType({"prithvi600m_r2": PRITHVI_SOURCE_PRODUCT,
                                    "tessera_r2": TESSERA_SOURCE_PRODUCT})
#: Frame years are read from ``_build_coords`` relative to this tile year.
_ANY_YEAR = 2020
FEATURE_CACHE_SCHEMA = "imint.qml-feature-cache.v1"
#: Code that can change a hooked vector: these files and every model
#: definition and configuration below the trees. An edit to any of it
#: makes every feature record stale.
FEATURE_SOURCES = ("scripts/export_qml_release.py", "scripts/extract_plot_features.py",
                   "scripts/inference_comparison.py", "imint/eval/qml_export.py", "imint/sealed_io.py",
                   "imint/training/unified_dataset.py")
FEATURE_SOURCE_TREES = ("imint/fm",)
FEATURE_SOURCE_PATTERNS = ("*.py", "*.json")

Key = tuple[str, str, int]


class ReleaseFailure(RuntimeError):
    """A loss after inference. It fails the run; the same plan is rerun after
    the fix, nothing is reselected and no post-inference exclusion is written."""


# ── Inputs ───────────────────────────────────────────────────────────────


def load_plan(directory: Path, expected_sha256: str) -> tuple[dict, dict[str, bytes], dict[str, pa.Table]]:
    """plan.json by its approved digest, then each table by plan.json's record.
    Returns the plan, each table's authenticated bytes and the decoded tables."""
    data = (directory / PLAN_FILE).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError("plan.json differs from the approved SHA-256")
    plan = json.loads(data)
    if (plan.get("schema") != PLAN_SCHEMA or plan.get("consumer") != dict(CONSUMER)
            or plan.get("purpose") != PURPOSE or plan.get("inventory_partition") != INVENTORY_PARTITION
            or set(plan.get("artifacts", {})) != set(TABLE_SCHEMAS)):
        raise ValueError(f"not a {PLAN_SCHEMA} plan for {CONSUMER['schema']} at {CONSUMER['revision']}")
    contents, tables = {}, {}
    for name, record in plan["artifacts"].items():
        if record["path"] != FILE_NAMES[name]:
            raise ValueError(f"{name}: the plan names another file")
        content = (directory / record["path"]).read_bytes()
        if len(content) != record["bytes"] or hashlib.sha256(content).hexdigest() != record["sha256"]:
            raise ValueError(f"{name}: differs from the plan's record")
        table = pq.read_table(pa.BufferReader(content))
        if not table.schema.equals(TABLE_SCHEMAS[name], check_metadata=False) or table.num_rows != record["rows"]:
            raise ValueError(f"{name}: schema or row count differs from the plan's record")
        contents[name], tables[name] = content, table
    return plan, contents, tables


def checkpoint_identities(entries: Sequence[Sequence[str]], manifest: dict) -> dict[str, dict]:
    """Each arm's checkpoint as given, which must be its frozen R2 cell's."""
    identities: dict[str, dict] = {}
    for arm, path, size, digest in entries:
        if arm not in ARMS or arm in identities:
            raise ValueError(f"--checkpoint must name each of {', '.join(ARMS)} once")
        identities[arm] = {"path": str(Path(path).resolve()), "bytes": int(size), "sha256": digest}
        if identities[arm] != manifest["cells"][arm]["checkpoint"]:
            raise ValueError(f"{arm}: checkpoint identity differs from the frozen cell's")
    if set(identities) != set(ARMS):
        raise ValueError(f"--checkpoint must name each of {', '.join(ARMS)} once")
    return identities


def freeze_packages(data: bytes) -> dict[str, str]:
    """Package versions from ``pip freeze --all``: ``name==version`` lines, or
    ``name @ reference`` for a direct-URL install."""
    packages: dict[str, str] = {}
    for line in data.decode("utf-8").splitlines():
        name, separator, version = line.partition("==")
        if not separator:
            name, separator, version = line.partition(" @ ")
        if not separator or not name or not version or name in packages:
            raise ValueError(f"unexpected pip freeze line: {line!r}")
        packages[name] = version
    if not packages:
        raise ValueError("the model environment's pip freeze lists no package")
    return packages


def producer_identity(runtime_manifest: Path, source_git_sha: str, image_ref: str) -> dict:
    """The manifest's producer block, from the image's verified runtime manifest.

    As ``prepare_nfi_holdout.preparation_runtime``, but inference runs under
    the model environment, so its interpreter must be this one and its
    pip freeze gives the package versions."""
    runtime = verify_runtime(runtime_manifest, source_git_sha=source_git_sha, image_ref=image_ref)
    if tree_payload_sha256(snapshot_tree(REPO)) != runtime["source"]["payload_sha256"]:
        raise ValueError("the export is not running from the verified source tree")
    environment = runtime["environments"]["model"]
    if Path(sys.executable).absolute() != Path(environment["python"]["path"]).absolute():
        raise ValueError("the export must run under the verified model interpreter")
    freeze = Path(environment["pip_freeze"]["path"]).read_bytes()
    if hashlib.sha256(freeze).hexdigest() != environment["pip_freeze"]["sha256"]:
        raise ValueError("the model environment's pip freeze changed after verification")
    return {"repository": PRODUCER_REPOSITORY, "revision": runtime["source"]["git_sha"],
            "image": runtime["image"]["ref"], "packages": freeze_packages(freeze)}


# ── Work ─────────────────────────────────────────────────────────────────


def keys_of(table: pa.Table) -> list[Key]:
    return list(zip(*(table[name].to_pylist() for name in NFI_KEY), strict=True))


def included_plot_years(tables: Mapping[str, pa.Table]) -> tuple[list[Key], dict[Key, str], dict[Key, tuple]]:
    """The included plot-years in key order, every planned plot-year's chosen
    tile and its coordinates."""
    observations = tables["observations"]
    planned = keys_of(observations)
    chosen = dict(zip(planned, observations["tile_name"].to_pylist(), strict=True))
    coordinates = dict(zip(planned, zip(observations["Easting"].to_pylist(),
                                        observations["Northing"].to_pylist(), strict=True), strict=True))
    if any(REASONS.get(reason) != "planned" for reason in tables["exclusions"]["reason"].to_pylist()):
        raise ValueError("a plan excludes plot-years only before inference")
    included = sorted(set(planned) - set(keys_of(tables["exclusions"])))
    if not included:
        raise ValueError("the plan includes no plot-year")
    if keys_of(tables["truth"]) != included:
        raise ValueError("the plan's truth must hold exactly its included plot-years")
    return included, chosen, coordinates


def plot_pixels(index: pd.DataFrame, included: Sequence[Key], chosen: Mapping[Key, str],
                coordinates: Mapping[Key, tuple]) -> dict[Key, tuple[int, int]]:
    """Each included plot-year's pixel on its chosen tile, from the plot index
    the plan read; the index must agree with the plan's coordinates."""
    require_columns(index, NFI_KEY + ["tile_name", "row", "col", "Easting", "Northing"])
    wanted = {(int(tract), int(plot), year, chosen[(tract, plot, year)]): (tract, plot, year)
              for tract, plot, year in included}
    pixels: dict[Key, tuple[int, int]] = {}
    for (tract, plot, year), name, row, col, easting, northing in zip(
            observation_keys(index), index["tile_name"].astype(str), index["row"], index["col"],
            index["Easting"], index["Northing"], strict=True):
        key = wanted.get((tract, plot, year, name))
        if key is None:
            continue
        if key in pixels:
            raise ValueError("a plot-year occurs twice on its chosen tile in the plot index")
        if (float(easting), float(northing)) != coordinates[key]:
            raise ValueError("the plot index and the plan disagree on a plot-year's coordinates")
        pixels[key] = (int(row), int(col))
    if len(pixels) != len(wanted):
        raise ValueError("an included plot-year has no plot index row on its chosen tile")
    return pixels


@dataclass(frozen=True, slots=True)
class TileWork:
    """One chosen tile: its identity, geometry and the included plot-years on it."""
    name: str
    path: Path
    sha256: str
    size: int
    height: int
    width: int
    pixels: np.ndarray      # (n, 2) row and col in tile coordinates
    positions: np.ndarray   # the plot-years' rows in the release's feature tables


def tile_facts(path: Path, sha256: str, size: int) -> tuple[int, int, int | None]:
    """A tile's height, width and stamped tessera_year (None without one),
    read from its authenticated bytes."""
    data, buffer = _load_npz_for_inference(path, expected_sha256=sha256, expected_size=size)
    try:
        height, width = data["spectral"].shape[-2:]
        stamp = data["tessera_year"] if "tessera_year" in data else None
        if stamp is not None and (stamp.shape != () or stamp.dtype.kind not in "iu"):
            raise ValueError(f"malformed tessera_year: {path}")
        return int(height), int(width), None if stamp is None else int(stamp)
    finally:
        try:
            data.close()
        finally:
            buffer.close()


def tile_work(included: Sequence[Key], chosen: Mapping[Key, str], pixels: Mapping[Key, tuple[int, int]],
              inventory: pa.Table, paths: Mapping[str, Path], crops: Mapping[str, int]) -> list[TileWork]:
    """The included plot-years grouped by chosen tile, in tile-name order.

    As the plan's eligibility test established, every tile's tessera_year
    must be its Year, every crop its arm's full size and every plot pixel
    inside it."""
    identities = dict(zip(inventory["tile_name"].to_pylist(),
                          zip(inventory["Year"].to_pylist(), inventory["sha256"].to_pylist(), strict=True),
                          strict=True))
    groups: dict[str, list[int]] = {}
    for position, key in enumerate(included):
        name = chosen[key]
        if name not in identities or identities[name][0] != key[2]:
            raise ValueError("an included plot-year's tile is not in the inventory for its year")
        groups.setdefault(name, []).append(position)
    work = []
    for name in sorted(groups):
        if name not in paths:
            raise ValueError(f"chosen tile {name} is absent from the plan's tile roots")
        path, sha256 = paths[name], identities[name][1]
        size = path.stat().st_size
        height, width, tessera_year = tile_facts(path, sha256, size)
        if tessera_year != identities[name][0]:
            raise ValueError(f"tile {name} carries a TESSERA embedding of another year than its own")
        cells = np.array([pixels[included[position]] for position in groups[name]], dtype=np.int64)
        for arm, crop in crops.items():
            if centre_crop(height=height, width=width, size=crop)[2] != crop:
                raise ValueError(f"{arm}: tile {name} is smaller than the arm's crop")
            if not all(in_centre_crop(r, c, height=height, width=width, size=crop) for r, c in cells):
                raise ValueError(f"{arm}: the plan placed a plot-year outside the crop on {name}")
        work.append(TileWork(name, path, sha256, size, height, width, cells,
                             np.array(groups[name], dtype=np.int64)))
    return work


# ── Inference ────────────────────────────────────────────────────────────


def load_arm(infcmp, arm: str, checkpoint: Mapping, cell: Mapping, aux_names: Sequence[str], device):
    """An arm's model and its pre-classifier hook store, after the runtime
    checks: the frozen backbone at the frozen crop, auxiliary channels from the
    checkpoint configuration equal to the approved report's, and the hooked
    width the contract fixes."""
    model, _epoch, _miou, model_img_size, config = infcmp.load_model(
        checkpoint["path"], device, backbone_name=cell["backbone"], img_size=cell["img_size"],
        expected_checkpoint_size=checkpoint["bytes"], expected_checkpoint_sha256=checkpoint["sha256"],
        return_checkpoint_config=True)
    if model.fm_spec.name != cell["backbone"]:
        raise ValueError(f"{arm}: model backbone {model.fm_spec.name} is not the frozen cell's")
    if model_img_size != cell["img_size"]:
        raise ValueError(f"{arm}: model built for {model_img_size} px, the frozen crop is {cell['img_size']}")
    # nfi_checkpoint_inputs' names_source is "checkpoint" exactly when the config lists them.
    if not config.get("enabled_aux_names"):
        raise ValueError(f"{arm}: auxiliary channels must come from the checkpoint configuration")
    if infcmp.inference_aux_names(config, model.n_aux_channels) != list(aux_names):
        raise ValueError(f"{arm}: the checkpoint's auxiliary channels differ from the approved report's")
    store = register_preclassifier_hook(model)
    if store["n_features"] != WIDTHS[arm]:
        store["handle"].remove()
        raise ValueError(f"{arm}: hooked width {store['n_features']}, the contract's is {WIDTHS[arm]}")
    return model, store


def year_label(offset: int) -> str:
    return "Year" if offset == 0 else f"Year{offset:+d}"


def time_inputs(model, aux_names: Sequence[str]) -> list[str]:
    """What an arm reads from which year, relative to the plot-year's Year."""
    from imint.training.unified_dataset import AUX_COMPUTED_CHANNELS, UnifiedDataset

    spec = model.fm_spec
    [modality] = spec.input_bands
    if spec.family == "tessera":
        inputs = [f"{modality} frame 0: Year"]   # the plan and tile_work require tessera_year == Year
    elif spec.family == "prithvi":
        # The years run_inference passes as temporal coordinates, with and
        # without a 2016 frame; a frame count where they differ is not declarable.
        years = [UnifiedDataset._build_coords({"year": _ANY_YEAR, "has_frame_2016": flag}, None,
                                              model.num_frames)[0][:, 0].tolist() for flag in (0, 1)]
        if years[0] != years[1]:
            raise ValueError(f"{model.num_frames}-frame time inputs depend on the tile's 2016 frame")
        inputs = [f"{modality} frame {i}: {year_label(int(year) - _ANY_YEAR)}"
                  for i, year in enumerate(years[0])]
    else:
        raise ValueError(f"no time-input rule for the {spec.family} family")
    if computed := sorted(AUX_COMPUTED_CHANNELS & set(aux_names)):
        inputs.append(f"s1_vv_vh_2016: the 2016 baseline of {', '.join(computed)}")
    return inputs


def describe_arm(arm: str, model, *, checkpoint: Mapping, crop: int, aux_names: Sequence[str],
                 source_product: Mapping[str, str], inputs_report_sha256: str) -> dict:
    """An arm's representation record, all but its feature shards."""
    path = Path(checkpoint["path"])
    return {
        "width": WIDTHS[arm], "kind": FEATURE_KIND, "backbone": model.fm_spec.name,
        "rung": int(arm.rpartition("_r")[2]), "modalities": list(model.fm_spec.input_bands),
        "time_inputs": time_inputs(model, aux_names),
        "checkpoint": {"name": f"{path.parent.name}/{path.name}", "bytes": checkpoint["bytes"],
                       "sha256": checkpoint["sha256"]},
        "source_product": dict(source_product),
        "crop": {"size_px": crop, "placement": CROP_PLACEMENT, **SAMPLING},
        "auxiliary_channels": list(aux_names), "auxiliary_source": AUXILIARY_SOURCE,
        "compatibility": {"inputs_report_sha256": inputs_report_sha256},
    }


def feature_code_sha256() -> str:
    """Digest of every source in FEATURE_SOURCES and FEATURE_SOURCE_TREES."""
    files = [REPO / name for name in FEATURE_SOURCES] + sorted(
        path for tree in FEATURE_SOURCE_TREES for pattern in FEATURE_SOURCE_PATTERNS
        for path in (REPO / tree).rglob(pattern))
    digests = {path.relative_to(REPO).as_posix(): sha256_file(path) for path in files}
    return hashlib.sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest()


def canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def valid_vectors(features: np.ndarray, rows: int, width: int) -> bool:
    """float32 of the given shape, finite, and with a nonzero component in every row."""
    return (features.dtype == np.float32 and features.shape == (rows, width)
            and bool(np.isfinite(features).all()) and bool(features.any(axis=1).all()))


class FeatureCache:
    """Per-tile feature records shared across runs: one create-only .npz per
    key, named by the key's digest and repeating the key in full."""

    def __init__(self, directory: Path, code_sha256: str) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self._directory, self._code_sha256 = directory, code_sha256

    def key(self, arm: str, checkpoint_sha256: str, tile: TileWork, crop: int) -> dict:
        return {"schema": FEATURE_CACHE_SCHEMA, "arm": arm, "checkpoint_sha256": checkpoint_sha256,
                "tile_sha256": tile.sha256, "pixels": tile.pixels.tolist(), "code_sha256": self._code_sha256,
                "crop": {"size_px": crop, "placement": CROP_PLACEMENT, **SAMPLING}}

    def _path(self, key: dict) -> Path:
        return self._directory / f"{hashlib.sha256(canonical(key)).hexdigest()}.npz"

    def load(self, key: dict) -> np.ndarray | None:
        """The record's vectors, or None when no record has this key. A record
        under this key's name that is not exactly it is refused, never reused."""
        path = self._path(key)
        if not path.exists():
            return None
        with np.load(path, allow_pickle=False) as record:
            if set(record.files) != {"key", "features"}:
                raise ValueError(f"feature cache record {path.name} is malformed; remove it to recompute")
            stored, features = record["key"].tobytes(), record["features"]
        if stored != canonical(key) or not valid_vectors(features, len(key["pixels"]), WIDTHS[key["arm"]]):
            raise ValueError(f"feature cache record {path.name} is not this key's; remove it to recompute")
        return features

    def store(self, key: dict, features: np.ndarray) -> None:
        """Publish a record atomically and create-only: a private temporary
        file, fsynced, then linked to its name, which fails if it exists."""
        if not valid_vectors(features, len(key["pixels"]), WIDTHS[key["arm"]]):
            raise ValueError("only finite, nonzero vectors are cached")
        buffer = io.BytesIO()
        np.savez(buffer, key=np.frombuffer(canonical(key), dtype=np.uint8), features=features)
        path = self._path(key)
        temporary = self._directory / f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp"
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
        try:
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(buffer.getvalue())
                stream.flush()
                os.fsync(stream.fileno())
            os.link(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
        directory = os.open(self._directory, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)


def cache_arm(arm: str, *, cache: FeatureCache, checkpoint_sha256: str, infcmp, model, store: dict, device,
              crop: int, aux_names: Sequence[str], work: Sequence[TileWork]) -> int:
    """Cache every chosen tile's hooked vectors for one arm; return how many
    tiles needed inference.

    Strict: any failed tile, missing hook, or non-finite or all-zero vector
    raises ReleaseFailure; nothing is skipped, and what is cached stays."""
    width, inferred = WIDTHS[arm], 0
    for done, tile in enumerate(work, start=1):
        key = cache.key(arm, checkpoint_sha256, tile, crop)
        if cache.load(key) is not None:
            continue
        inferred += 1
        store["feat"] = None   # a forward that captures nothing cannot reuse the last tile's map
        try:
            probs, _, _ = infcmp.run_inference(
                model, str(tile.path), device, img_size=crop, return_probs=True,
                aux_channel_names=list(aux_names), expected_tile_sha256=tile.sha256,
                expected_tile_size=tile.size)
        except Exception as exc:
            raise ReleaseFailure(f"{arm}: tile-failed on {tile.name}") from exc
        feature_map = store["feat"]
        if feature_map is None:
            raise ReleaseFailure(f"{arm}: missing-hook on {tile.name}")
        top, left, side = centre_crop(height=tile.height, width=tile.width, size=crop)
        if probs.shape[-2:] != (side, side) or tuple(feature_map.shape[:2]) != (1, width):
            raise ReleaseFailure(f"{arm}: unexpected output shape on {tile.name}")
        vectors = _sample_feature(feature_map, tile.pixels[:, 0] - top, tile.pixels[:, 1] - left, side)
        if not np.isfinite(vectors).all():
            raise ReleaseFailure(f"{arm}: non-finite vector on {tile.name}")
        if not vectors.any(axis=1).all():
            raise ReleaseFailure(f"{arm}: all-zero vector on {tile.name}")
        cache.store(key, vectors)
        if inferred % PROGRESS_EVERY == 0:
            print(f"{arm}: {done}/{len(work)} tiles, {inferred} inferred", flush=True)
    print(f"{arm}: {len(work)} tiles, {inferred} inferred, {len(work) - inferred} from the cache", flush=True)
    return inferred


def assemble_arm(arm: str, *, cache: FeatureCache, checkpoint_sha256: str, crop: int,
                 work: Sequence[TileWork], rows: int) -> np.ndarray:
    """Every included plot-year's vector in feature-table row order, read
    from the cache only."""
    features = np.zeros((rows, WIDTHS[arm]), dtype=np.float32)
    for tile in work:
        vectors = cache.load(cache.key(arm, checkpoint_sha256, tile, crop))
        if vectors is None:
            raise ValueError(f"{arm}: no cached features for {tile.name}")
        features[tile.positions] = vectors
    return features


# ── Release ──────────────────────────────────────────────────────────────


def check_release(directory: Path, representations: Mapping[str, dict], included: Sequence[Key],
                  tiles: Sequence[str]) -> None:
    """Read every arm's shards back: together, in order, they must hold
    exactly the included plot-years, each on its chosen tile, so both arms
    share every tile."""
    names = [*NFI_KEY, "tile_name"]
    expected = pa.table({"TractID": [k[0] for k in included], "PlotID": [k[1] for k in included],
                         "Year": pa.array([k[2] for k in included], pa.int64()), "tile_name": list(tiles)})
    for arm, representation in representations.items():
        shards = []
        for number, record in enumerate(representation["features"]):
            data = (directory / record["path"]).read_bytes()
            if (record["path"] != shard_name(arm, number) or len(data) != record["bytes"]
                    or hashlib.sha256(data).hexdigest() != record["sha256"]):
                raise ValueError(f"{arm}: shard {number} differs from its record")
            table = pq.read_table(pa.BufferReader(data))
            if not table.schema.equals(feature_schema(WIDTHS[arm]), check_metadata=False) \
                    or table.num_rows != record["rows"]:
                raise ValueError(f"{arm}: shard {number} has another schema or row count")
            shards.append(table.select(names))
        if not pa.concat_tables(shards).equals(expected):
            raise ValueError(f"{arm}: shards do not hold exactly the included plot-years on their tiles")


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan-dir", type=Path, required=True, help="a prepare_qml_development.py output")
    ap.add_argument("--plan-sha256", type=sha256_arg, required=True, help="approved SHA-256 of its plan.json")
    ap.add_argument("--freeze-dir", type=Path, required=True,
                    help="directory of the frozen manifest.json the plan names")
    ap.add_argument("--checkpoint-inputs", type=Path, required=True,
                    help="the nfi_checkpoint_inputs.py report the plan names")
    ap.add_argument("--plot-index", type=Path, required=True, help="the plan's truth source")
    ap.add_argument("--checkpoint", nargs=4, action="append", required=True,
                    metavar=("ARM", "PATH", "BYTES", "SHA256"),
                    help="once per arm; must equal the arm's frozen R2 cell")
    ap.add_argument("--runtime-manifest", type=Path, required=True,
                    help="sealed image provenance, normally /opt/provenance/runtime.json")
    ap.add_argument("--source-git-sha", required=True, help="reviewed source SHA baked into the image")
    ap.add_argument("--runtime-image", required=True, help="this image, pinned with @sha256")
    ap.add_argument("--feature-cache", type=Path, required=True,
                    help="directory of per-tile feature records, shared across runs")
    ap.add_argument("--out-dir", type=Path, required=True, help="new release directory; never reused")
    ap.add_argument("--device", help="torch device; default cuda when available, else cpu")
    args = ap.parse_args(argv)
    if args.out_dir.exists():
        raise SystemExit(f"refusing to reuse {args.out_dir}")

    producer = producer_identity(args.runtime_manifest, args.source_git_sha, args.runtime_image)
    plan, contents, tables = load_plan(args.plan_dir, args.plan_sha256)
    holdout, freeze = load_frozen_holdout(args.freeze_dir / "manifest.json",
                                          plan["holdout"]["freeze_manifest_sha256"])
    report = arm_requirements(args.checkpoint_inputs, plan["checkpoint_inputs_sha256"], freeze)
    checkpoints = checkpoint_identities(args.checkpoint, freeze)
    crops = arm_crops(freeze)
    aux = {arm: report["cells"][arm]["enabled_aux_names"] for arm in ARMS}
    for arm in ARMS:
        if plan["arms"][arm] != {"crop": {"size_px": crops[arm], "placement": CROP_PLACEMENT},
                                 "auxiliary_channels": aux[arm]}:
            raise ValueError(f"{arm}: the plan's crop or auxiliary channels differ from the freeze's")
    if args.plot_index.name != plan["truth_source"]["name"]:
        raise ValueError("--plot-index is not the plan's truth source")
    index = read_verified_parquet(args.plot_index, plan["truth_source"]["sha256"])

    included, chosen, coordinates = included_plot_years(tables)
    frozen = {(str(tract), str(plot), int(year)) for tract, plot, year in observation_keys(holdout)}
    if frozen & set(chosen):
        raise ValueError("the plan plans a frozen holdout plot-year")
    pixels = plot_pixels(index, included, chosen, coordinates)
    paths, _, _ = declared_tiles([(root["role"], Path(root["root"])) for root in plan["tile_roots"]])
    work = tile_work(included, chosen, pixels, tables["tiles"], paths, crops)
    tiles = [chosen[key] for key in included]
    print(f"exporting {len(included)} plot-years on {len(work)} tiles", flush=True)

    import torch

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    infcmp = _load_inference_comparison()
    cache = FeatureCache(args.feature_cache, feature_code_sha256())
    descriptions = {}
    for arm in ARMS:
        model, store = load_arm(infcmp, arm, checkpoints[arm], freeze["cells"][arm], aux[arm], device)
        try:
            descriptions[arm] = describe_arm(
                arm, model, checkpoint=checkpoints[arm], crop=crops[arm], aux_names=aux[arm],
                source_product=SOURCE_PRODUCTS[arm], inputs_report_sha256=plan["checkpoint_inputs_sha256"])
            cache_arm(arm, cache=cache, checkpoint_sha256=checkpoints[arm]["sha256"], infcmp=infcmp,
                      model=model, store=store, device=device, crop=crops[arm], aux_names=aux[arm], work=work)
        finally:
            store["handle"].remove()
    features = {arm: feature_table(included, tiles, assemble_arm(
                    arm, cache=cache, checkpoint_sha256=checkpoints[arm]["sha256"], crop=crops[arm],
                    work=work, rows=len(included))) for arm in ARMS}

    args.out_dir.mkdir(parents=True, exist_ok=False)
    artifacts = {name: publish_artifact(args.out_dir, FILE_NAMES[name], contents[name], tables[name].num_rows)
                 for name in TABLE_SCHEMAS}
    if artifacts != plan["artifacts"]:
        raise ValueError("a copied plan table differs from the plan's record")
    representations = {arm: {"features": write_feature_shards(args.out_dir, arm, features[arm]),
                             **descriptions[arm]} for arm in ARMS}
    check_release(args.out_dir, representations, included, tiles)
    manifest = {
        "schema": CONSUMER["schema"],
        "producer": producer,
        **{key: plan[key] for key in ("purpose", "inventory_partition", "holdout", "selection",
                                      "coordinates", "truth_source", "truth_rule")},
        "artifacts": artifacts,
        "representations": representations,
    }
    write_manifest(args.out_dir, manifest)
    print(json.dumps({"included": len(included), "tiles": len(work),
                      "shards": {arm: len(rep["features"]) for arm, rep in representations.items()}},
                     indent=2), flush=True)
    return manifest


if __name__ == "__main__":
    main()
