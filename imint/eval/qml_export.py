"""The producer side of the QML experiment's export contract.

TobiasEdman/qml-eo-experiment imports ImintEngine releases and validates them
against ``qml-eo.producer-export.v1`` (``src/qml_eo/schemas/producer-export.json``
and ``src/qml_eo/imports.py`` at ``CONSUMER["revision"]``). This module holds
that contract's producer-side constants, the exact Arrow schemas of the four
ledger tables and of the feature shards, the truth rule, the tile choice and
create-only writers. ``scripts/prepare_qml_development.py`` plans a release
and ``scripts/export_qml_release.py`` runs its inference; both feed the pure
functions here, and nothing in this module opens a tile, an NFI file or a model.

Two invariants are structural. The tile choice sees only what was learned
from tiles, never truth: ``Candidate`` has no truth field and ``plan_tables``
accepts truth only for plot-years the choice left unexcluded. And every file
is Parquet with an explicit schema, no nulls and no dictionary encoding,
because the consumer bounds a dictionary-encoded string column at its size
times the row count.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from imint.eval.fieldtruth import NFI_PROTOCOL
from imint.schema.unified_schema import UNIFIED_CLASSES

#: The consumer contract this producer targets, pinned to the reviewed commit.
CONSUMER = MappingProxyType({
    "repository": "TobiasEdman/qml-eo-experiment",
    "revision": "07a1bd820e8a1c04497ac5c142b4bac344a31a3f",
    "schema": "qml-eo.producer-export.v1",
})
PURPOSE = "development"
INVENTORY_PARTITION = "qml-development"
#: The planning step's record, written last into its output directory.
PLAN_SCHEMA = "imint.qml-development-plan.v1"
PLAN_FILE = "plan.json"
COORDINATES = MappingProxyType({"crs": "EPSG:3006", "reference": "plot"})

#: The producer's own repository, as its clone URL names it.
PRODUCER_REPOSITORY = "TobiasEdman/imintengine"

#: The contract's representations and their feature widths (consumer
#: ``bundles.REPRESENTATIONS``); each is the frozen NFI cell of that name.
WIDTHS = MappingProxyType({"prithvi600m_r2": 256, "tessera_r2": 128})
ARMS = tuple(WIDTHS)
#: Each arm's rung on the ladder: both are the frozen R2 cells.
RUNGS = MappingProxyType({"prithvi600m_r2": 2, "tessera_r2": 2})
#: Both arms are the input of the final class projection, hooked as the
#: sealed ``extract_plot_features`` hooks it (owner decision 2026-12-02).
FEATURE_KIND = "classifier-input-hook"
AUXILIARY_SOURCE = "checkpoint-config"
#: Where an arm's crop sits: ``run_inference`` takes ``min(img_size, h, w)``
#: pixels from ``((h - size) // 2, (w - size) // 2)``.
CROP_PLACEMENT = "centre"
#: How ``extract_plot_features._sample_feature`` brings a hooked map onto the
#: crop's pixel grid. Resizing a map that already has the crop's size this way
#: is the identity, so the declaration holds for both arms.
SAMPLING = MappingProxyType({"interpolation": "bilinear", "align_corners": True})
#: The only validity a release writes: an all-zero or non-finite vector fails
#: the run instead of being marked zero-verified (owner decision 2026-12-02).
VALID = "valid"

#: The contract's fixed exclusion reasons and the stage that decides each
#: (consumer ``imports.REASONS``). This producer writes only planned ones;
#: a post-inference loss fails the run instead (owner decision 2026-12-02).
REASONS = MappingProxyType({
    "no-eligible-tile": "planned",
    "outside-tile": "planned",
    "footprint-overlap": "planned",
    "invalid-truth": "planned",
    "tile-failed": "post-inference",
    "missing-hook": "post-inference",
    "zero-vector-unverified": "post-inference",
})
#: The reasons the tile choice decides: the first two by the candidates, the
#: third by the chosen tile's footprint against the frozen holdout's.
CHOICE_REASONS = ("no-eligible-tile", "outside-tile", "footprint-overlap")
#: A plot-year carries at most one reason: the first that applies, in this
#: order. Truth is read last, after the choice.
PRECEDENCE = (*CHOICE_REASONS, "invalid-truth")

#: The root role whose tiles are preferred, as in the freeze's select_holdout.
CAMPAIGN_ROLE = "campaign"
#: Checks a candidate tile must pass to be eligible for a plot-year.
AUDIT, YEAR, CROP, TESSERA_GAP = "audit", "year", "crop", "tessera-gap"
#: The tile's stored ``tessera_year`` must be the plot-year's Year: the
#: TESSERA enricher clamps a year it lacks to the nearest it has, and that
#: embedding describes another season (owner decision 2026-12-02).
TESSERA_YEAR = "tessera-year"

SELECTION_RULE = (
    "One tile per plot-year, chosen before inference from the plot index rows "
    "of that plot-year without reading truth. A tile is eligible when it passes "
    "the NFI freeze's tile_readiness and auxiliary-input audit for both arms, "
    "its audited spectral year equals the plot-year's Year, its stored TESSERA "
    "embedding year (tessera_year) equals the plot-year's Year, so a tile "
    "without one or with a clamped one is ineligible, the plot pixel lies "
    "inside every arm's centre crop, and the TESSERA embedding at the plot "
    "pixel is not all-zero. Candidates are ordered as the freeze orders them: "
    "tiles of the campaign root first, then tiles carrying the 2016 baseline "
    "(frame_2016_on_bar), then by tile name. "
    "The first eligible tile is chosen. Without one, the first tile that fails "
    "only the crop test is chosen and the plot-year is excluded as outside-tile; "
    "otherwise the plot-year has no tile and is excluded as no-eligible-tile. "
    "A chosen tile whose footprint overlaps, with positive area, the footprint "
    "of any frozen-holdout tile of any year excludes the plot-year as "
    "footprint-overlap. A plot-year carries one reason, the first of "
    "no-eligible-tile, outside-tile, footprint-overlap, invalid-truth."
)

#: NFI per-species standing volume, summed in this order into total_volume.
VOLUME_COLUMNS = ("VolPine", "VolContorta", "VolSpruce", "VolBirch", "VolOtherDec")
#: The frozen NFI protocol's conifer/deciduous dominance threshold.
DOMINANT_FRACTION = NFI_PROTOCOL["truth_dominant_fraction"]
TREELESS_CLASS = 0
#: class_order ids 1-4, named; class 0 is the verified treeless plot.
CLASS_NAMES = MappingProxyType({
    TREELESS_CLASS: "treeless", 1: "tallskog", 2: "granskog", 3: "lövskog", 4: "blandskog",
})
#: Unified-schema forest class -> class_order id, resolved by name so a
#: renumbered unified schema cannot silently shift a class.
UNIFIED_TO_CLASS = MappingProxyType({
    unified: class_id
    for class_id, name in CLASS_NAMES.items() if class_id != TREELESS_CLASS
    for unified, unified_name in UNIFIED_CLASSES.items() if unified_name == name
})
TRUTH_RULE = MappingProxyType({
    "name": "nfi-species-volume-dominance",
    "version": "1",
    "class_order": tuple(CLASS_NAMES),
    "treeless_verification": (
        "Verified treeless, class 0, exactly when total_volume = VolPine + "
        "VolContorta + VolSpruce + VolBirch + VolOtherDec is zero. Any other "
        "plot-year takes its class from the freeze's derive_nfi_forest_class at "
        f"dominant fraction {DOMINANT_FRACTION} (1 tallskog, 2 granskog, "
        "3 lövskog, 4 blandskog). A missing, non-finite or negative volume "
        "excludes the plot-year as invalid-truth."
    ),
})

#: NFI tract and plot ids are integers, written as canonical decimal strings
#: (consumer ``imports.CANONICAL_ID``): no sign, no leading zero, no fraction.
CANONICAL_ID = re.compile(r"0|[1-9][0-9]*")
# Consumer ``imports.TABLES``: column order, types and nullability must match exactly.
KEY = (("TractID", pa.string()), ("PlotID", pa.string()), ("Year", pa.int64()))
TABLE_SCHEMAS = MappingProxyType({
    "tiles": pa.schema([("tile_name", pa.string()), ("Year", pa.int64()), ("sha256", pa.string())]),
    "observations": pa.schema(
        [*KEY, ("tile_name", pa.string()), ("Easting", pa.float64()), ("Northing", pa.float64())]),
    "exclusions": pa.schema([*KEY, ("reason", pa.string())]),
    "truth": pa.schema([*KEY, ("total_volume", pa.float64()),
                        ("treeless_verified", pa.bool_()), ("class_id", pa.int8())]),
})
FILE_NAMES = MappingProxyType({name: f"{name}.parquet" for name in TABLE_SCHEMAS})
MANIFEST_FILE = "manifest.json"
#: The consumer's bound on an artifact's bytes and on its decoded size
#: (``artifacts.MAX_PARQUET_BYTES``, ``bundles.MAX_DECODED_TABLE_BYTES``).
MAX_ARTIFACT_BYTES = 67_108_864
#: The consumer's bound on manifest.json (``artifacts.MAX_JSON_BYTES``).
MAX_MANIFEST_BYTES = 1_048_576
#: Shards are numbered ``000`` upward; the consumer's file name pattern
#: allows three digits.
MAX_SHARDS = 1000
PARQUET_COMPRESSION = "zstd"
#: Encodings the consumer can bound for a string column, less dictionaries.
PLAIN_STRING_ENCODINGS = frozenset({"PLAIN", "RLE", "BIT_PACKED"})
#: The consumer's SWEREF99 TM box over Sweden (``imports.EXTENT``).
EXTENT = MappingProxyType({"Easting": (150_000, 1_000_000), "Northing": (6_000_000, 7_800_000)})


def manifest_truth_rule() -> dict:
    """``TRUTH_RULE`` as the manifest's JSON object."""
    return {**TRUTH_RULE, "class_order": list(TRUTH_RULE["class_order"])}


# ── Truth ────────────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class Truth:
    total_volume: float
    treeless_verified: bool
    class_id: int


#: ``derive_nfi_forest_class(row, *, dominant_frac)`` from
#: ``scripts/validate_against_nfi.py``; injected because ``imint.eval`` may not
#: import ``scripts`` (tests/test_package_boundaries.py).
ForestClassifier = Callable[..., int | None]


def plot_truth(row: Mapping[str, object], classify: ForestClassifier) -> Truth | None:
    """One plot-year's truth under ``TRUTH_RULE``, or None for invalid-truth.

    A missing (None, NaN or pandas NA), non-finite or negative volume is
    invalid. Zero total is verified treeless; any other total is classified
    by ``classify``.
    """
    values = pd.array([row[name] for name in VOLUME_COLUMNS], dtype="Float64").to_numpy(
        dtype=np.float64, na_value=np.nan)
    if not np.isfinite(values).all() or (values < 0).any():
        return None
    total = sum(values.tolist())  # left to right, as the rule writes it
    if total == 0:
        return Truth(0.0, True, TREELESS_CLASS)
    unified = classify(dict(zip(VOLUME_COLUMNS, values.tolist(), strict=True)), dominant_frac=DOMINANT_FRACTION)
    if unified not in UNIFIED_TO_CLASS:
        raise ValueError(f"forest classifier returned {unified!r} for a positive volume")
    return Truth(total, False, UNIFIED_TO_CLASS[unified])


# ── Tile choice ──────────────────────────────────────────────────────────


def centre_crop(*, height: int, width: int, size: int) -> tuple[int, int, int]:
    """``run_inference``'s centre crop of a tile: its top, left and side."""
    side = min(size, height, width)
    return (height - side) // 2, (width - side) // 2, side


def in_centre_crop(row: int, col: int, *, height: int, width: int, size: int) -> bool:
    """Whether a tile pixel survives ``run_inference``'s centre crop."""
    top, left, side = centre_crop(height=height, width=width, size=size)
    return top <= row < top + side and left <= col < left + side


def overlaps_any(bbox: Sequence[float], others: np.ndarray) -> bool:
    """Whether ``(west, south, east, north)`` shares positive area with any row
    of ``others``; tiles that only touch along an edge share no pixel."""
    west, south, east, north = bbox
    if others.size == 0:
        return False
    return bool(((others[:, 0] < east) & (west < others[:, 2])
                 & (others[:, 1] < north) & (south < others[:, 3])).any())


def failed_checks(*, plot_year: int, tile_year: int | None, tessera_year: int | None,
                  in_crop: bool, tessera_at_plot: bool) -> frozenset[str]:
    """The eligibility checks one tile fails for one plot-year.

    ``tile_year`` is None when the tile failed its readiness or auxiliary
    audit; nothing else about such a tile is read, so it fails ``AUDIT`` only.
    ``tessera_year`` is None when the tile stores none; it then fails
    ``TESSERA_YEAR``.
    """
    if tile_year is None:
        return frozenset({AUDIT})
    return frozenset(name for name, failed in (
        (YEAR, tile_year != plot_year), (TESSERA_YEAR, tessera_year != plot_year),
        (CROP, not in_crop), (TESSERA_GAP, not tessera_at_plot),
    ) if failed)


@dataclass(frozen=True, slots=True)
class Candidate:
    """A tile carrying a plot-year and what was learned about it before
    inference. There is deliberately no truth here."""
    tile_name: str
    role: str                 # the declared root the tile was found in
    failed: frozenset[str]
    has_frame_2016: bool
    overlaps_holdout: bool


@dataclass(frozen=True, slots=True)
class Choice:
    """The chosen tile, ``""`` exactly when the reason is no-eligible-tile,
    and the planned exclusion reason the choice alone decides, if any."""
    tile_name: str
    reason: str | None


def choose_tile(candidates: Sequence[Candidate]) -> Choice:
    """Apply ``SELECTION_RULE`` to one plot-year's candidate tiles, ordered as
    the freeze's ``select_holdout`` orders them (owner decision 2026-12-02)."""
    names = [c.tile_name for c in candidates]
    if not all(names) or len(set(names)) != len(names):
        raise ValueError("candidate tiles need unique, nonempty names")
    ordered = sorted(candidates,
                     key=lambda c: (c.role != CAMPAIGN_ROLE, not c.has_frame_2016, c.tile_name))
    for chosen in ordered:
        if not chosen.failed:
            return Choice(chosen.tile_name, "footprint-overlap" if chosen.overlaps_holdout else None)
    for chosen in ordered:
        if chosen.failed == {CROP}:
            return Choice(chosen.tile_name, "outside-tile")
    return Choice("", "no-eligible-tile")


# ── Tables ───────────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class PlotYear:
    tract: str
    plot: str
    year: int
    easting: float
    northing: float

    @property
    def key(self) -> tuple[str, str, int]:
        return self.tract, self.plot, self.year


@dataclass(frozen=True, slots=True)
class TileIdentity:
    name: str
    year: int
    sha256: str


def plan_tables(choices: Mapping[PlotYear, Choice], truths: Mapping[PlotYear, Truth | None],
                tiles: Mapping[str, TileIdentity]) -> dict[str, pa.Table]:
    """The four ledger tables of a plan, checked against the contract.

    ``truths`` must hold exactly the plot-years the choice left unexcluded:
    truth is read after the choice and only where it can still matter.
    """
    keys = [p.key for p in choices]
    if len(set(keys)) != len(keys):
        raise ValueError("a plot-year is planned twice")
    if not all(CANONICAL_ID.fullmatch(p.tract) and CANONICAL_ID.fullmatch(p.plot) for p in choices):
        raise ValueError("TractID and PlotID must be canonical decimal NFI ids")
    for axis, (low, high) in EXTENT.items():
        values = np.array([getattr(p, axis.lower()) for p in choices], dtype=np.float64)
        if not np.isfinite(values).all() or ((values < low) | (values > high)).any():
            raise ValueError(f"{axis} outside SWEREF99 TM over Sweden")
    if set(truths) != {p for p, c in choices.items() if c.reason is None}:
        raise ValueError("truth is read for exactly the plot-years the tile choice kept")
    chosen = {c.tile_name for c in choices.values() if c.tile_name}
    if set(tiles) != chosen or any(t.name != name for name, t in tiles.items()):
        raise ValueError("the tile inventory must be exactly the chosen tiles")
    if any(len(t.sha256) != 64 or set(t.sha256) - set("0123456789abcdef") for t in tiles.values()):
        raise ValueError("every chosen tile needs its SHA-256")
    for plot, choice in choices.items():
        if (choice.tile_name == "") != (choice.reason == "no-eligible-tile"):
            raise ValueError("only a no-eligible-tile plot-year has no chosen tile")
        if choice.reason not in (None, *CHOICE_REASONS):
            raise ValueError(f"tile choice cannot decide {choice.reason!r}")
        if choice.tile_name and tiles[choice.tile_name].year != plot.year:
            raise ValueError("a chosen tile is from another year than its plot-year")

    plots = sorted(choices, key=lambda p: p.key)
    reasons = {p: choices[p].reason or ("invalid-truth" if truths[p] is None else None) for p in plots}
    excluded = [p for p in plots if reasons[p] is not None]
    if any(REASONS[reasons[p]] != "planned" for p in excluded):
        raise ValueError("a plan writes only reasons decided before inference")
    included = [p for p in plots if reasons[p] is None]

    def key_columns(rows: list[PlotYear]) -> dict[str, list]:
        return {"TractID": [p.tract for p in rows], "PlotID": [p.plot for p in rows],
                "Year": [p.year for p in rows]}

    inventory = [tiles[name] for name in sorted(tiles)]
    columns = {
        "tiles": {"tile_name": [t.name for t in inventory], "Year": [t.year for t in inventory],
                  "sha256": [t.sha256 for t in inventory]},
        "observations": {**key_columns(plots), "tile_name": [choices[p].tile_name for p in plots],
                         "Easting": [p.easting for p in plots], "Northing": [p.northing for p in plots]},
        "exclusions": {**key_columns(excluded), "reason": [reasons[p] for p in excluded]},
        "truth": {**key_columns(included),
                  "total_volume": [truths[p].total_volume for p in included],
                  "treeless_verified": [truths[p].treeless_verified for p in included],
                  "class_id": [truths[p].class_id for p in included]},
    }
    return {name: pa.Table.from_pydict(columns[name], schema=schema)
            for name, schema in TABLE_SCHEMAS.items()}


# ── Features ─────────────────────────────────────────────────────────────


def feature_schema(width: int) -> pa.Schema:
    """A feature shard's columns (consumer ``imports._features``)."""
    return pa.schema([*KEY, ("tile_name", pa.string()), ("validity", pa.string()),
                      *((f"f{i:03d}", pa.float32()) for i in range(width))])


def valid_vectors(vectors: np.ndarray) -> bool:
    """Whether every row of ``vectors`` may be written ``VALID``: a 2-D
    float32 matrix, finite, with a nonzero component in every row."""
    return (vectors.ndim == 2 and vectors.dtype == np.float32
            and bool(np.isfinite(vectors).all()) and bool(vectors.any(axis=1).all()))


def feature_table(keys: Sequence[tuple[str, str, int]], tiles: Sequence[str],
                  vectors: np.ndarray) -> pa.Table:
    """One arm's features, a row per plot-year in ``keys`` order; every row
    is written ``VALID``, so ``vectors`` must pass ``valid_vectors``."""
    if not keys or vectors.ndim != 2 or vectors.shape[0] != len(keys) or len(tiles) != len(keys):
        raise ValueError("features need one vector and one tile per plot-year")
    if not valid_vectors(vectors):
        raise ValueError("features must be finite float32 vectors, none of them all zero")
    columns = {"TractID": [k[0] for k in keys], "PlotID": [k[1] for k in keys],
               "Year": [k[2] for k in keys], "tile_name": list(tiles), "validity": [VALID] * len(keys),
               **{f"f{i:03d}": column for i, column in enumerate(np.ascontiguousarray(vectors.T))}}
    return pa.Table.from_pydict(columns, schema=feature_schema(vectors.shape[1]))


def shard_name(arm: str, number: int) -> str:
    if arm not in WIDTHS or not 0 <= number < MAX_SHARDS:
        raise ValueError(f"no shard {number} of {arm!r} in the contract")
    return f"{arm}-{number:03d}.parquet"


# ── Create-only publication ──────────────────────────────────────────────


def decoded_bound(parquet: pq.ParquetFile, schema: pa.Schema) -> int:
    """The consumer's worst-case decoded size of a Parquet file
    (``bundles.read_table``); a string column must not be dictionary-encoded."""
    uncompressed = bound = 0
    for group_index in range(parquet.metadata.num_row_groups):
        group = parquet.metadata.row_group(group_index)
        for column_index, field in enumerate(schema):
            column = group.column(column_index)
            uncompressed += column.total_uncompressed_size
            if pa.types.is_string(field.type):
                if not set(column.encodings) <= PLAIN_STRING_ENCODINGS:
                    raise ValueError(f"string column {field.name} is not plain-encoded")
                bound += column.total_uncompressed_size + 8 * (group.num_rows + 1)
            else:
                bound += group.num_rows * (field.type.bit_width // 8 + 1)
    return max(uncompressed, bound)


def publish_create_only(path: Path, data: bytes) -> None:
    """Write ``data`` to a new file; an existing path or symlink is refused.

    A failed write leaves the new name occupied, so a rerun needs a new
    output directory rather than reusing a partial one.
    """
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
                         | getattr(os, "O_CLOEXEC", 0), 0o644)
    with os.fdopen(descriptor, "wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def _check_contents(table: pa.Table, schema: pa.Schema, label: str) -> None:
    if not table.schema.equals(schema, check_metadata=False):
        raise ValueError(f"{label}: schema differs from the contract")
    if any(column.null_count for column in table.columns):
        raise ValueError(f"{label}: null value")


def _encode(table: pa.Table, schema: pa.Schema) -> tuple[bytes, int]:
    """The Parquet bytes of ``table`` and the larger of their size and the
    consumer's decoded bound of them."""
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink, compression=PARQUET_COMPRESSION, use_dictionary=False)
    data = sink.getvalue().to_pybytes()
    return data, max(len(data), decoded_bound(pq.ParquetFile(pa.BufferReader(data)), schema))


def _check_round_trip(data: bytes, table: pa.Table, label: str) -> None:
    if not pq.ParquetFile(pa.BufferReader(data)).read(use_threads=False).equals(table):
        raise ValueError(f"{label}: written table does not read back identically")


def encode_table(table: pa.Table, schema: pa.Schema, label: str) -> bytes:
    """One artifact's bytes, within the consumer's bound."""
    _check_contents(table, schema, label)
    data, size = _encode(table, schema)
    if size > MAX_ARTIFACT_BYTES:
        raise ValueError(f"{label}: exceeds the consumer's {MAX_ARTIFACT_BYTES}-byte bound")
    _check_round_trip(data, table, label)
    return data


def encode_shards(table: pa.Table, schema: pa.Schema, label: str) -> list[tuple[int, bytes]]:
    """``table`` cut into contiguous, near-equal slices, each within the
    consumer's bound; returns each slice's row count and bytes, in order."""
    _check_contents(table, schema, label)
    rows, parts = table.num_rows, 1
    if not rows:
        raise ValueError(f"{label}: no rows to shard")
    while True:
        step = -(-rows // parts)
        slices = [table.slice(start, step) for start in range(0, rows, step)]
        encoded = [_encode(piece, schema) for piece in slices]
        worst = max(size for _, size in encoded)
        if worst <= MAX_ARTIFACT_BYTES:
            break
        if step == 1:
            raise ValueError(f"{label}: one row exceeds the consumer's {MAX_ARTIFACT_BYTES}-byte bound")
        parts = max(parts + 1, -(-parts * worst // MAX_ARTIFACT_BYTES))
    if len(slices) > MAX_SHARDS:
        raise ValueError(f"{label}: needs more than {MAX_SHARDS} shards")
    for piece, (data, _) in zip(slices, encoded, strict=True):
        _check_round_trip(data, piece, label)
    return [(piece.num_rows, data) for piece, (data, _) in zip(slices, encoded, strict=True)]


def publish_artifact(directory: Path, file_name: str, data: bytes, rows: int) -> dict[str, object]:
    """Publish artifact bytes create-only; return the manifest's record of them."""
    publish_create_only(directory / file_name, data)
    return {"path": file_name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), "rows": rows}


def write_table(directory: Path, name: str, table: pa.Table) -> dict[str, object]:
    """Publish one contract table create-only; return its artifact record."""
    return publish_artifact(directory, FILE_NAMES[name], encode_table(table, TABLE_SCHEMAS[name], name),
                            table.num_rows)


def write_feature_shards(directory: Path, arm: str, table: pa.Table) -> list[dict[str, object]]:
    """Publish one arm's features as shards ``<arm>-000.parquet`` upward."""
    shards = encode_shards(table, feature_schema(WIDTHS[arm]), arm)
    return [publish_artifact(directory, shard_name(arm, number), data, rows)
            for number, (rows, data) in enumerate(shards)]


def json_bytes(value: object) -> bytes:
    """A JSON document as published; NaN and infinity are refused."""
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False, ensure_ascii=False)
            + "\n").encode("utf-8")


def write_json(path: Path, value: object) -> None:
    """Publish a JSON document create-only."""
    publish_create_only(path, json_bytes(value))


def write_manifest(directory: Path, manifest: Mapping[str, object]) -> None:
    """Publish a release's manifest.json create-only, within the consumer's bound."""
    data = json_bytes(manifest)
    if len(data) > MAX_MANIFEST_BYTES:
        raise ValueError(f"manifest exceeds the consumer's {MAX_MANIFEST_BYTES}-byte bound")
    publish_create_only(directory / MANIFEST_FILE, data)
