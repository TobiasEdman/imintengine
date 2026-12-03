#!/usr/bin/env python3
"""Plan the QML development release on CPU: one tile per plot-year, before inference.

Task 0182, step 1 of 3. The population is every plot-year of the NFI plot
index v5 except the frozen holdout and every teacher-exposed plot-year of the
freeze's training table; neither is planned, so neither appears in any
ledger. Each planned plot-year gets one tile under
``imint.eval.qml_export.SELECTION_RULE``. It reuses the freeze's tile audits
(``prepare_nfi_holdout.tile_readiness`` and ``audit_auxiliary_inputs`` for
both arms), footprint reader (``training_footprints``) and tile order:
tiles of the ``campaign`` root first, then ``frame_2016_on_bar``, then tile
name. Truth is derived afterwards, and only for plot-years the choice kept.

The auxiliary audit needs what the freeze passed it: the JSON
``scripts/nfi_checkpoint_inputs.py`` prints for the two R2 cells, run under the
model interpreter on the freeze's checkpoints. Each cell must equal the
freeze's recorded input contract and take its names from the checkpoint.

The roots must be the ones the index was built over and must hold every
frozen-holdout tile, whose bytes must equal the freeze's records. Each tile's
audit is appended to a new JSONL file in ``--audit-cache`` as it completes; a
later run reuses a record whose tile stat and requirements digest are
unchanged.

The output directory is new. It receives tiles.parquet, observations.parquet,
exclusions.parquet and truth.parquet, then plan.json last; a directory without
plan.json is an incomplete plan. plan.json holds counts, digests and rules,
never a plot, tile name or coordinate.

    python scripts/prepare_qml_development.py \\
        --plot-index /data/nfi/nfi_index_v5_2026-10-24.parquet --plot-index-sha256 <hex> \\
        --root cohort:/data/unified_v2_512 \\
        --root campaign:/data/unified_v2_512_nfi2024_staging \\
        --root holdout_copy:/data/holdout_eval_512 \\
        --root topup2018:/data/unified_v2_512_nfi2018_staging \\
        ... one --root per further top-up root of the index ... \\
        --freeze-dir <freeze> --freeze-manifest-sha256 <hex> \\
        --checkpoint-inputs <r2_inputs.json> --checkpoint-inputs-sha256 <hex> \\
        --audit-cache /data/qml/tile_audit_cache --out-dir /data/qml/development_plan
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_nfi_index_v5 import parse_root, root_tiles
from prepare_nfi_holdout import (
    audit_auxiliary_inputs, frame_2016_on_bar, tile_readiness, training_footprints,
)
from validate_against_nfi import derive_nfi_forest_class

from imint.eval.fieldtruth import (
    NFI_KEY, load_frozen_holdout, observation_keys, read_verified_parquet, require_columns,
    sha256_file,
)
from imint.eval.qml_export import (
    ARMS, CONSUMER, COORDINATES, CROP_PLACEMENT, INVENTORY_PARTITION, PLAN_FILE, PLAN_SCHEMA,
    PRECEDENCE, PURPOSE, SELECTION_RULE, TABLE_SCHEMAS, VOLUME_COLUMNS, Candidate, Choice,
    PlotYear, TileIdentity, choose_tile, failed_checks, in_centre_crop, manifest_truth_rule,
    overlaps_any, plan_tables, plot_truth, write_json, write_table,
)

SHA256 = re.compile(r"[0-9a-f]{64}")
CHECKPOINT_INPUT_KEYS = frozenset({"cells", "computed_channels", "nan_nodata_channels"})
AUDIT_CACHE_SCHEMA = "imint.qml-tile-audit.v3"
#: Code that decides a tile audit; an edit to any of it invalidates the cache.
AUDIT_SOURCES = ("scripts/prepare_qml_development.py", "scripts/prepare_nfi_holdout.py",
                 "scripts/build_pinned_plot_set.py", "imint/training/tile_time.py",
                 "imint/training/s1_enrichment.py")
PROGRESS_EVERY = 100
REPO = Path(__file__).resolve().parents[1]


def sha256_arg(value: str) -> str:
    if SHA256.fullmatch(value) is None:
        raise argparse.ArgumentTypeError("expected a lowercase hex SHA-256")
    return value


def arm_requirements(path: Path, expected_sha256: str, manifest: dict) -> dict:
    """The auxiliary audit's requirements for the two arms, authenticated twice:
    by the report's digest and by equality with the freeze's input contracts."""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError("checkpoint input report differs from the approved SHA256")
    report = json.loads(data)
    if (not isinstance(report, dict) or set(report) != CHECKPOINT_INPUT_KEYS
            or not isinstance(report["cells"], dict) or set(report["cells"]) != set(ARMS)):
        raise ValueError(f"checkpoint input report must cover exactly {', '.join(ARMS)}")
    for name in ("computed_channels", "nan_nodata_channels"):
        if not isinstance(report[name], list) or not all(isinstance(c, str) for c in report[name]):
            raise ValueError(f"checkpoint input report: {name} must list channel names")
    for arm in ARMS:
        contract = report["cells"][arm]
        if contract != manifest["cells"][arm].get("input_contract"):
            raise ValueError(f"{arm}: input contract differs from the frozen cell's")
        if contract.get("names_source") != "checkpoint":
            raise ValueError(f"{arm}: auxiliary channels must come from the checkpoint configuration")
    return report


def arm_crops(manifest: dict) -> dict[str, int]:
    crops = {arm: manifest["cells"][arm]["img_size"] for arm in ARMS}
    if any(type(size) is not int or size < 1 for size in crops.values()):
        raise ValueError("every arm needs a positive integer crop size in the freeze")
    return crops


def declared_tiles(roots: list[tuple[str, Path]]) -> tuple[dict[str, Path], dict[str, str], list[dict]]:
    """Tile name -> path and -> root role, listed as the index and freeze list them."""
    paths: dict[str, Path] = {}
    roles: dict[str, str] = {}
    summary = []
    for role, directory in roots:
        tiles = root_tiles(directory)
        if set(tiles) & set(paths):
            raise ValueError(f"root {role} repeats a tile name of an earlier root")
        paths.update(tiles)
        roles.update(dict.fromkeys(tiles, role))
        summary.append({"role": role, "root": str(directory.resolve()), "tiles": len(tiles)})
    return paths, roles, summary


class InputGuard:
    """Refuse a tile that changes between its first read and the end of the plan."""

    def __init__(self) -> None:
        self._seen: dict[Path, tuple[int, int, int, int]] = {}

    def capture(self, path: Path) -> tuple[int, int, int, int]:
        """Record or recheck ``path``; return its (device, inode, size, mtime_ns)."""
        info = path.stat()
        current = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
        if self._seen.setdefault(path, current) != current:
            raise ValueError(f"tile changed during planning: {path}")
        return current

    def recheck(self) -> None:
        for path in list(self._seen):
            self.capture(path)


@dataclass(frozen=True, slots=True)
class AuditedTile:
    year: int
    height: int
    width: int
    has_frame_2016: bool
    tessera_year: int | None


def tessera_year_of(data: Mapping, source: Path) -> int | None:
    """The year the TESSERA enricher stamped on an open tile's embedding, or
    None when the tile carries no stamp; a malformed stamp is refused. The
    plan and the export both read the stamp here."""
    if "tessera_year" not in data:
        return None
    value = data["tessera_year"]
    if value.shape != () or value.dtype.kind not in "iu":
        raise ValueError(f"malformed tessera_year: {source}")
    return int(value)


def audit_tile(path: Path, requirements: dict) -> tuple[AuditedTile | None, str]:
    """The freeze's readiness and auxiliary audits; a readiness error stays fatal."""
    meta, reason = tile_readiness(path)
    if reason:
        return None, "readiness:" + reason
    _, failures = audit_auxiliary_inputs(path, meta, requirements)
    if failures:
        return None, "auxiliary:" + ",".join(failures)
    with np.load(path, allow_pickle=False) as data:
        tessera_year = tessera_year_of(data, path)
    return AuditedTile(meta["year"], meta["height"], meta["width"], frame_2016_on_bar(path),
                       tessera_year), "passed"


def tessera_at(path: Path, pixels: list[tuple[int, int]]) -> list[bool]:
    """Whether the TESSERA embedding at each pixel has a nonzero component.

    One more full read of the array tile_readiness already read: the cost of
    reusing the freeze's audit unchanged."""
    with np.load(path, allow_pickle=False) as data:
        tessera = data["tessera"]
    return [bool(np.any(tessera[:, row, col])) for row, col in pixels]


def holdout_boxes(holdout: pd.DataFrame, manifest: dict, paths: dict[str, Path],
                  guard: InputGuard) -> np.ndarray:
    """Footprints of every frozen-holdout tile, from the declared roots' files
    whose size and SHA-256 equal the freeze's tile records."""
    records = manifest["tiles"]
    names = set(holdout["tile_name"].astype(str))
    if names != set(records):
        raise ValueError("frozen holdout tiles differ from the freeze's tile records")
    if missing := names - set(paths):
        raise ValueError(f"{len(missing)} frozen-holdout tiles are absent from the declared roots")
    for name in sorted(names):
        _, _, size, _ = guard.capture(paths[name])
        if size != records[name]["bytes"] or sha256_file(paths[name]) != records[name]["sha256"]:
            raise ValueError(f"holdout tile differs from the frozen tile: {paths[name]}")
    footprints = training_footprints({name: paths[name] for name in names})
    return np.array([f["bbox"] for f in footprints], dtype=np.float64).reshape(-1, 4)


def audit_key(checkpoint_inputs_sha256: str) -> str:
    """Digest of everything a tile audit depends on besides the tile itself.
    Crops are not cached, so they are not part of it."""
    inputs = {"schema": AUDIT_CACHE_SCHEMA, "checkpoint_inputs_sha256": checkpoint_inputs_sha256,
              "code": {name: sha256_file(REPO / name) for name in AUDIT_SOURCES}}
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


class AuditCache:
    """Tile audits persisted as they complete: one new create-only JSONL file
    per run in a shared directory. A run reads every earlier file's complete
    lines; a crashed run's unterminated last line is ignored."""

    def __init__(self, directory: Path, key: str) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self._key = key
        self._records: dict[str, list[dict]] = {}
        for path in sorted(directory.glob("*.jsonl")):
            for line in path.read_text(encoding="utf-8").split("\n")[:-1]:
                record = json.loads(line)
                if record["schema"] == AUDIT_CACHE_SCHEMA and record["requirements_sha256"] == key:
                    self._records.setdefault(record["tile_name"], []).append(record)
        self._path = directory / f"audit-{time.time_ns()}-{os.getpid()}.jsonl"
        self._descriptor: int | None = None

    def lookup(self, name: str, stat: tuple[int, int, int, int],
               pixels: list[tuple[int, int]]) -> dict | None:
        """The newest record of this tile at this stat covering every pixel."""
        for record in reversed(self._records.get(name, [])):
            if (tuple(record["stat"]) == stat
                    and set(pixels) <= {(r, c) for r, c, _ in record["pixels"]}):
                return record
        return None

    def add(self, record: dict) -> None:
        if self._descriptor is None:
            self._descriptor = os.open(self._path, os.O_WRONLY | os.O_CREAT | os.O_EXCL
                                       | os.O_NOFOLLOW | os.O_APPEND, 0o644)
        os.write(self._descriptor, (json.dumps(record, sort_keys=True) + "\n").encode())
        os.fsync(self._descriptor)
        self._records.setdefault(record["tile_name"], []).append(record)

    def close(self) -> None:
        if self._descriptor is not None:
            os.close(self._descriptor)


def audit_record(name: str, path: Path, stat: tuple[int, int, int, int], key: str,
                 pixels: list[tuple[int, int]], requirements: dict) -> dict:
    """Audit one tile and read TESSERA at every plot pixel on it."""
    audit, outcome = audit_tile(path, requirements)
    flags: list[list] = []
    if audit is not None:
        if any(not (0 <= r < audit.height and 0 <= c < audit.width) for r, c in pixels):
            raise ValueError(f"an indexed plot pixel lies outside its tile: {path}")
        flags = [[r, c, gap_free] for (r, c), gap_free in zip(pixels, tessera_at(path, pixels), strict=True)]
    return {"schema": AUDIT_CACHE_SCHEMA, "requirements_sha256": key, "tile_name": name,
            "stat": list(stat), "outcome": outcome,
            "audit": None if audit is None else {"year": audit.year, "height": audit.height,
                                                 "width": audit.width,
                                                 "has_frame_2016": audit.has_frame_2016,
                                                 "tessera_year": audit.tessera_year},
            "pixels": flags}


def plot_years(first: pd.DataFrame) -> dict[tuple[int, int, int], PlotYear]:
    """One PlotYear per key of ``first``, a frame indexed by plot-year key."""
    return {key: PlotYear(str(key[0]), str(key[1]), int(key[2]), float(e), float(n))
            for key, e, n in zip(first.index, first["Easting"], first["Northing"], strict=True)}


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plot-index", type=Path, required=True, help="NFI plot index v5 parquet")
    ap.add_argument("--plot-index-sha256", type=sha256_arg, required=True)
    ap.add_argument("--root", type=parse_root, action="append", required=True,
                    help="repeat ROLE:PATH, the roots the index was built over")
    ap.add_argument("--freeze-dir", type=Path, required=True, help="directory of the frozen manifest.json")
    ap.add_argument("--freeze-manifest-sha256", type=sha256_arg, required=True)
    ap.add_argument("--checkpoint-inputs", type=Path, required=True,
                    help="nfi_checkpoint_inputs.py output for the freeze's two R2 cells")
    ap.add_argument("--checkpoint-inputs-sha256", type=sha256_arg, required=True)
    ap.add_argument("--audit-cache", type=Path, required=True,
                    help="directory of tile-audit records, shared across runs")
    ap.add_argument("--out-dir", type=Path, required=True, help="new directory; never overwritten")
    args = ap.parse_args(argv)
    if args.out_dir.exists():
        raise SystemExit(f"refusing to reuse {args.out_dir}")

    index = read_verified_parquet(args.plot_index, args.plot_index_sha256)
    holdout, manifest = load_frozen_holdout(args.freeze_dir / "manifest.json", args.freeze_manifest_sha256)
    training = read_verified_parquet(args.freeze_dir / manifest["training"]["file"],
                                     manifest["training"]["sha256"])
    requirements = arm_requirements(args.checkpoint_inputs, args.checkpoint_inputs_sha256, manifest)
    crops = arm_crops(manifest)
    paths, roles, roots = declared_tiles(args.root)

    require_columns(index, NFI_KEY + ["tile_name", "row", "col", "Easting", "Northing"])
    if missing := set(VOLUME_COLUMNS) - set(index.columns):
        raise ValueError(f"plot index lacks volume columns {sorted(missing)}")
    if index.duplicated(NFI_KEY + ["tile_name"]).any():
        raise ValueError("a plot-year occurs twice on one tile")
    index["tile_name"] = index["tile_name"].astype(str)
    if absent := set(index["tile_name"]) - set(paths):
        raise ValueError(f"{len(absent)} indexed tiles are absent from the declared roots")
    keys = observation_keys(index)
    holdout_keys = observation_keys(holdout).unique()
    training_keys = observation_keys(training).unique()
    in_holdout, in_training = keys.isin(holdout_keys), keys.isin(training_keys)
    planned = index.loc[~in_holdout & ~in_training].reset_index(drop=True)
    if planned.empty:
        raise ValueError("the index holds no plot-year outside the holdout and teacher exposure")
    if (planned.groupby(NFI_KEY)[["Easting", "Northing"]].nunique() > 1).any().any():
        raise ValueError("index rows of one plot-year disagree on its coordinates")
    first = planned.drop_duplicates(NFI_KEY)
    first.index = observation_keys(first)
    plots = plot_years(first)
    print(f"planning {len(plots)} plot-years on {planned['tile_name'].nunique()} tiles", flush=True)

    guard = InputGuard()
    boxes = holdout_boxes(holdout, manifest, paths, guard)
    key = audit_key(args.checkpoint_inputs_sha256)
    cache = AuditCache(args.audit_cache, key)
    audits: dict[str, AuditedTile | None] = {}
    outcomes: Counter[str] = Counter()
    in_crop = np.zeros(len(planned), dtype=bool)
    tessera = np.zeros(len(planned), dtype=bool)
    groups = planned.groupby("tile_name", sort=True)
    reused = 0
    try:
        for done, (name, rows) in enumerate(groups, start=1):
            pixels = [(int(r), int(c)) for r, c in zip(rows["row"], rows["col"], strict=True)]
            stat = guard.capture(paths[name])
            record = cache.lookup(name, stat, pixels)
            if record is None:
                record = audit_record(name, paths[name], stat, key, pixels, requirements)
                cache.add(record)
            else:
                reused += 1
            audit = audits[name] = None if record["audit"] is None else AuditedTile(**record["audit"])
            outcomes[record["outcome"]] += 1
            if audit is not None:
                gap_free = {(r, c): flag for r, c, flag in record["pixels"]}
                # The crop is evaluated now, never cached, so a crop change cannot go stale.
                in_crop[rows.index] = [
                    all(in_centre_crop(r, c, height=audit.height, width=audit.width, size=size)
                        for size in crops.values()) for r, c in pixels]
                tessera[rows.index] = [gap_free[pixel] for pixel in pixels]
            if done % PROGRESS_EVERY == 0 or done == groups.ngroups:
                print(f"audited {done}/{groups.ngroups} tiles, {reused} from the audit cache", flush=True)
    finally:
        cache.close()
    audited = {name: paths[name] for name, audit in audits.items() if audit is not None}
    overlaps = {f["name"]: overlaps_any(f["bbox"], boxes) for f in training_footprints(audited)}

    positions: dict[tuple[int, int, int], list[int]] = {}
    for position, key in enumerate(observation_keys(planned)):
        positions.setdefault(key, []).append(position)
    choices: dict[PlotYear, Choice] = {}
    for key in sorted(positions):
        candidates = []
        for position in positions[key]:
            name = planned["tile_name"].iat[position]
            audit = audits[name]
            candidates.append(Candidate(
                tile_name=name,
                role=roles[name],
                failed=failed_checks(plot_year=key[2], tile_year=None if audit is None else audit.year,
                                     tessera_year=None if audit is None else audit.tessera_year,
                                     in_crop=bool(in_crop[position]),
                                     tessera_at_plot=bool(tessera[position])),
                # An unaudited tile is never chosen; nothing else about it was read.
                has_frame_2016=audit is not None and audit.has_frame_2016,
                overlaps_holdout=audit is not None and overlaps[name]))
        choices[plots[key]] = choose_tile(candidates)

    # Truth only now, and only where the tile choice left the plot-year in.
    if (planned.groupby(NFI_KEY)[list(VOLUME_COLUMNS)].nunique(dropna=False) > 1).any().any():
        raise ValueError("index rows of one plot-year disagree on its volumes")
    truths = {plots[key]: plot_truth(first.loc[key, list(VOLUME_COLUMNS)], derive_nfi_forest_class)
              for key in sorted(positions) if choices[plots[key]].reason is None}

    chosen = sorted({c.tile_name for c in choices.values() if c.tile_name})
    tiles = {name: TileIdentity(name, audits[name].year, sha256_file(paths[name])) for name in chosen}
    guard.recheck()
    exposed = set(map(tuple, holdout_keys)) | set(map(tuple, training_keys))
    if {(int(p.tract), int(p.plot), p.year) for p in choices} & exposed:
        raise AssertionError("a holdout or teacher-exposed plot-year was planned")
    tables = plan_tables(choices, truths, tiles)

    args.out_dir.mkdir(parents=True, exist_ok=False)
    artifacts = {name: write_table(args.out_dir, name, tables[name]) for name in TABLE_SCHEMAS}
    reasons = Counter(tables["exclusions"]["reason"].to_pylist())
    plan = {
        "schema": PLAN_SCHEMA,
        "consumer": dict(CONSUMER),
        "purpose": PURPOSE,
        "inventory_partition": INVENTORY_PARTITION,
        "holdout": {"freeze_manifest_sha256": manifest["_manifest_sha256"], "approved_by": None},
        "selection": {"rule": SELECTION_RULE, "chosen_before_inference": True},
        "coordinates": dict(COORDINATES),
        "truth_source": {"name": args.plot_index.name, "sha256": args.plot_index_sha256},
        "truth_rule": manifest_truth_rule(),
        "artifacts": artifacts,
        "arms": {arm: {"crop": {"size_px": crops[arm], "placement": CROP_PLACEMENT},
                       "auxiliary_channels": requirements["cells"][arm]["enabled_aux_names"]}
                 for arm in ARMS},
        "checkpoint_inputs_sha256": args.checkpoint_inputs_sha256,
        "tile_roots": roots,
        "counts": {
            "index_plot_years": len(keys.unique()),
            "holdout_plot_years_not_planned": len(keys[in_holdout].unique()),
            "teacher_plot_years_not_planned": len(keys[in_training & ~in_holdout].unique()),
            "planned": len(choices),
            "included": tables["truth"].num_rows,
            "excluded_by_reason": {reason: reasons[reason] for reason in PRECEDENCE},
            "tiles_audited": dict(sorted(outcomes.items())),
            "tiles_chosen": len(tiles),
        },
    }
    write_json(args.out_dir / PLAN_FILE, plan)
    print(json.dumps(plan["counts"], indent=2), flush=True)
    return plan


if __name__ == "__main__":
    main()
