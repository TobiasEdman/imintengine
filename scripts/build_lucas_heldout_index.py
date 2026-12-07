#!/usr/bin/env python3
"""scripts/build_lucas_heldout_index.py — LUCAS points on tiles outside training.

The index of the pre-registered reading "LUCAS på tiles utanför träningen"
(docs/experiments/class-separability/retrain_five_forest.md, approved by
Tobias 2026-12-07). Same columns as ``lucas_tile_coverage.py``'s
``lucas_tile_index.parquet``, so ``validate_against_lucas.py`` scores it
unchanged, plus ``tile_path`` (absolute: the tiles live under several
roots), ``tile_year``, ``year_delta`` (tile year − survey year),
``has_frame_2016`` (the tile's flag as the dataset reads it: evaluation
tiles may lack the 2016 frame, and that must stay visible) and the
evaluation root and role. ``split`` is ``heldout`` for every point.

Rules (``RULES_VERSION``):

* Truth: the Swedish LUCAS set without class −1. A point is
  ``(point_id, Year)``: ``point_id`` repeats across the 2018 and 2022 surveys.
* Held-out tiles: the evaluation roots of the 2026-10-27 NFI freeze, from its
  manifest (``evaluation_roots``; each root's declared tile count and year
  are checked). Tile names must be unique across roots, and every tile's
  spectral cube must be 512 px wide (read from its .npy header alone).
* A point counts only outside every training-tile footprint of any year:
  ``TileConfig(512).bbox_from_center`` at each ``tile_bbox_manifest.parquet``
  centre.
* Crops (unified 11–21) only on a held-out tile whose year is the survey
  year. Every other class once, on the held-out tile whose year is nearest
  the survey year; a tie in |Δyear| goes to the earlier tile year. Among
  tiles left tied, the one whose centre is nearest the point, then the tile
  name.
* Point-in-tile and ``(row, col)``: ``nfi_colocate.colocate_plots``, the call
  ``lucas_tile_coverage.py`` uses (``resolve_tile_bbox`` + ``tile_transform``
  + floor ``rowcol``: west and north edges in, east and south edges out).

Stop rule: the per-class counts of the index (before the validator's 504 px
crop) and its year-matched total must equal the pre-registered count in
``--expected-counts``; otherwise nothing is written. ``--out`` and its
``.meta.json`` sidecar are created exclusively, never overwritten.

    python scripts/build_lucas_heldout_index.py \
        --truth /cephfs/lucas/lucas_truth_sweden.parquet --truth-sha256 eac52622... \
        --training-manifest /cephfs/lucas/tile_bbox_manifest.parquet \
        --training-manifest-sha256 d5b5031b... \
        --freeze-manifest /cephfs/nfi/nfi_holdout_freeze_2026-10-27/manifest.json \
        --freeze-manifest-sha256 daaa4287... \
        --expected-counts config/lucas_heldout_expected_counts.json \
        --out OUT/lucas_heldout_index.parquet
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from imint.eval.fieldtruth import LUCAS_KEY, sha256_file  # noqa: E402
from imint.schema.unified_schema import UNIFIED_CLASSES  # noqa: E402
from imint.training.nfi_colocate import colocate_plots, tile_year  # noqa: E402
from imint.training.tile_bbox import resolve_tile_bbox  # noqa: E402
from imint.training.tile_config import TileConfig  # noqa: E402
from imint.training.tile_fetch import list_tile_paths  # noqa: E402
from build_lucas_truth import EXCLUDE  # noqa: E402
from lucas_tile_coverage import load_truth  # noqa: E402
from validate_against_lucas import CROP_CLASSES  # noqa: E402

RULES_VERSION = "lucas-heldout-rules-v1"
#: The pre-registered footprint of training and held-out tiles alike.
TILE_SIZE_PX = 512
HELDOUT_SPLIT = "heldout"
EXPECTED_COUNTS_SCHEMA = "lucas-heldout-expected-counts-v1"
RULES = {
    "truth": "Swedish LUCAS without unified_class -1; a point is (point_id, Year)",
    "training_exclusion": "outside every training-tile footprint of any year, "
                          "TileConfig(512).bbox_from_center at each tile_bbox_manifest centre",
    "crops": "unified 11-21 only on a held-out tile whose year is the survey year",
    "other_classes": "once, on the held-out tile with the nearest year; tie in |dyear| -> earlier "
                     "tile year; then nearest tile centre; then tile name",
    "point_in_tile": "nfi_colocate.colocate_plots (floor rowcol; west/north edges in, "
                     "east/south edges out)",
    "year_delta": "tile_year - Year; 0 is the year-matched subset",
    "stop_rule": "per-class counts and year-matched total equal the pre-registered count",
}


@dataclass(frozen=True)
class EvaluationRoot:
    """One root of held-out tiles as the freeze declared it.

    ``year`` is the year every tile must carry (a top-up root), ``None`` for
    a mixed-year root; ``tiles`` is the declared tile count.
    """

    root: Path
    role: str
    year: int | None
    tiles: int


def file_identity(path: Path, expected_sha256: str) -> dict:
    """``{path, bytes, sha256}`` of a pinned input; a different digest raises."""
    digest = sha256_file(path)
    if digest != expected_sha256:
        raise ValueError(f"{path}: sha256 {digest}, pinned {expected_sha256}")
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest}


def roots_from_freeze(manifest: dict) -> list[EvaluationRoot]:
    """The freeze's ``evaluation_roots``. Its campaign entry carries no
    ``year`` key and its mixed-year copy ``"year": null``: both mean any year."""
    entries = manifest.get("evaluation_roots")
    if not entries:
        raise ValueError("freeze manifest declares no evaluation_roots")
    return [EvaluationRoot(Path(e["root"]), str(e["role"]), e.get("year"), int(e["tiles"]))
            for e in entries]


#: .npy header readers by format version (numpy's public API).
NPY_HEADER_READERS = {(1, 0): np.lib.format.read_array_header_1_0,
                      (2, 0): np.lib.format.read_array_header_2_0}


def spectral_shape(path: Path) -> tuple[int, ...]:
    """Shape of a tile's spectral cube (``spectral``, else ``image``, the key
    the validator reads) from its .npy header alone, without reading the array."""
    with zipfile.ZipFile(path) as archive:
        key = "spectral.npy" if "spectral.npy" in archive.namelist() else "image.npy"
        with archive.open(key) as stream:
            version = np.lib.format.read_magic(stream)
            if version not in NPY_HEADER_READERS:
                raise ValueError(f"{path}: {key} has .npy format {version}")
            shape, _, _ = NPY_HEADER_READERS[version](stream)
    return shape


def scorable_truth(truth: pd.DataFrame) -> pd.DataFrame:
    """Truth without class −1, one row per (point_id, Year), on a RangeIndex."""
    points = truth[truth["unified_class"] != EXCLUDE].reset_index(drop=True)
    unknown = sorted(set(points["unified_class"].astype(int)) - set(UNIFIED_CLASSES))
    if unknown:
        raise ValueError(f"truth carries classes outside the unified schema: {unknown}")
    duplicated = points.duplicated(LUCAS_KEY)
    if duplicated.any():
        raise ValueError(f"{int(duplicated.sum())} truth rows repeat a (point_id, Year) key")
    return points


def training_footprint_mask(points: pd.DataFrame, training: pd.DataFrame,
                            tile: TileConfig) -> np.ndarray:
    """True where a point lies on any training tile, whatever the tile's year."""
    inside = np.zeros(len(points), dtype=bool)
    for row in training.itertuples(index=False):
        hit = colocate_plots(points, name=str(row.tile_name), tile=tile, require_year_match=False,
                             npz_data={"easting": row.easting, "northing": row.northing})
        inside[hit.index.to_numpy()] = True
    return inside


def heldout_candidates(points: pd.DataFrame, roots: list[EvaluationRoot],
                       tile: TileConfig) -> tuple[pd.DataFrame, list[dict]]:
    """Every (point, held-out tile) pair with the point on the tile.

    Returns the pairs (``point`` is the row's label in ``points``, a
    position in the full truth) and one record per held-out tile. Raises on
    an unreadable tile, one without a resolvable bbox or year, a spectral
    cube that is not ``tile.size_px`` square, a top-up tile of another year,
    a root whose tile count differs from the freeze, or a tile name seen in
    two roots.
    """
    pairs: list[pd.DataFrame] = []
    tiles: list[dict] = []
    seen: dict[str, Path] = {}
    for root in roots:
        paths = [Path(p) for p in list_tile_paths(str(root.root))]
        if not paths:
            raise ValueError(f"evaluation root has no tiles: {root.root}")
        if len(paths) != root.tiles:
            raise ValueError(f"{root.root}: {len(paths)} tiles, the freeze declares {root.tiles}")
        for path in paths:
            name = path.stem
            if name in seen:
                raise ValueError(f"tile name {name} in two roots: {seen[name]} and {path}")
            seen[name] = path
            shape = spectral_shape(path)
            if shape[-2:] != (tile.size_px, tile.size_px):
                raise ValueError(f"{path}: spectral cube {shape}, not {tile.size_px} px square")
            with np.load(path, allow_pickle=False) as npz:
                bbox = resolve_tile_bbox(name=name, tile=tile, npz_data=npz)
                year = tile_year(npz)
                # As unified_dataset reads it: an absent flag is no 2016 frame.
                frame_2016 = int(npz.get("has_frame_2016", 0)) == 1
                hit = colocate_plots(points, name=name, npz_data=npz, tile=tile,
                                     require_year_match=False)
            if bbox is None or year is None:
                raise ValueError(f"{path}: unresolvable {'bbox' if bbox is None else 'year'}")
            if root.year is not None and year != root.year:
                raise ValueError(f"{path}: tile year {year} in the {root.year} root {root.root}")
            centre_e = (bbox["west"] + bbox["east"]) / 2
            centre_n = (bbox["south"] + bbox["north"]) / 2
            tiles.append({"tile_name": name, "root": str(root.root), "year": year,
                          "has_frame_2016": frame_2016})
            if hit.empty:
                continue
            pairs.append(pd.DataFrame({
                "point": hit.index.to_numpy(), "tile_name": name, "tile_path": str(path),
                "tile_year": year, "has_frame_2016": frame_2016,
                "evaluation_root": str(root.root), "root_role": root.role,
                "row": hit["row"].to_numpy(), "col": hit["col"].to_numpy(),
                "centre_e": centre_e, "centre_n": centre_n,
            }))
    columns = ["point", "tile_name", "tile_path", "tile_year", "has_frame_2016",
               "evaluation_root", "root_role", "row", "col", "centre_e", "centre_n"]
    frame = pd.concat(pairs, ignore_index=True) if pairs else pd.DataFrame(columns=columns)
    return frame, tiles


def select_tiles(points: pd.DataFrame, candidates: pd.DataFrame) -> pd.DataFrame:
    """One tile per point by the pre-registered order; crops year-exact only."""
    pairs = candidates.join(points[["Year", "unified_class", "Easting", "Northing"]], on="point")
    crop = pairs["unified_class"].isin(CROP_CLASSES)
    pairs = pairs[~crop | (pairs["tile_year"] == pairs["Year"])]
    pairs = pairs.assign(
        abs_year_delta=(pairs["tile_year"] - pairs["Year"]).abs(),
        centre_distance=np.hypot(pairs["Easting"] - pairs["centre_e"],
                                 pairs["Northing"] - pairs["centre_n"]))
    order = ["point", "abs_year_delta", "tile_year", "centre_distance", "tile_name"]
    return (pairs.sort_values(order, kind="mergesort")
            .drop_duplicates("point", keep="first").reset_index(drop=True))


def assemble_index(points: pd.DataFrame, chosen: pd.DataFrame) -> pd.DataFrame:
    """``lucas_tile_index`` columns (tile_name, truth, row, col, split) + provenance."""
    truth = points.iloc[chosen["point"].to_numpy()].reset_index(drop=True)
    index = pd.concat([chosen[["tile_name"]], truth], axis=1)
    index["row"] = chosen["row"].astype("int64").to_numpy()
    index["col"] = chosen["col"].astype("int64").to_numpy()
    index["split"] = HELDOUT_SPLIT
    index["tile_path"] = chosen["tile_path"].to_numpy()
    index["tile_year"] = chosen["tile_year"].astype("int64").to_numpy()
    index["year_delta"] = (index["tile_year"] - index["Year"].astype("int64")).astype("int64")
    index["has_frame_2016"] = chosen["has_frame_2016"].astype(bool).to_numpy()
    index["evaluation_root"] = chosen["evaluation_root"].to_numpy()
    index["root_role"] = chosen["root_role"].to_numpy()
    return index.sort_values(["tile_name", *LUCAS_KEY], kind="mergesort").reset_index(drop=True)


def load_expected_counts(payload: dict) -> dict:
    """Validate the committed pre-registered count; class names must match the schema."""
    if payload.get("schema") != EXPECTED_COUNTS_SCHEMA:
        raise ValueError(f"expected counts schema is not {EXPECTED_COUNTS_SCHEMA}")
    per_class = {}
    for entry in payload["per_class"]:
        cls = int(entry["class"])
        if UNIFIED_CLASSES.get(cls) != entry["name"] or cls in per_class:
            raise ValueError(f"expected count entry does not name a unique schema class: {entry}")
        per_class[cls] = int(entry["points"])
    if sum(per_class.values()) != payload["total"]:
        raise ValueError("expected per-class counts do not sum to the expected total")
    return {"per_class": per_class, "total": int(payload["total"]),
            "year_matched_total": int(payload["year_matched_total"])}


def class_counts(classes: pd.Series) -> list[dict]:
    counts = classes.astype(int).value_counts().sort_index()
    return [{"class": int(c), "name": UNIFIED_CLASSES[int(c)], "points": int(n)}
            for c, n in counts.items()]


def check_counts(index: pd.DataFrame, expected: dict) -> dict:
    """The stop rule: fail loud unless the index reproduces the pre-registered count."""
    actual = {e["class"]: e["points"] for e in class_counts(index["unified_class"])}
    year_matched = index[index["year_delta"] == 0]
    problems = [f"class {c} ({UNIFIED_CLASSES[c]}): index {actual.get(c, 0)}, "
                f"pre-registered {expected['per_class'].get(c, 0)}"
                for c in sorted(set(actual) | set(expected["per_class"]))
                if actual.get(c, 0) != expected["per_class"].get(c, 0)]
    if len(year_matched) != expected["year_matched_total"]:
        problems.append(f"year-matched: index {len(year_matched)}, "
                        f"pre-registered {expected['year_matched_total']}")
    if problems:
        raise ValueError("index differs from the pre-registered count; stopping:\n  "
                         + "\n  ".join(problems))
    return {"per_class": class_counts(index["unified_class"]), "total": len(index),
            "year_matched_total": len(year_matched),
            "year_matched_per_class": class_counts(year_matched["unified_class"]),
            "matches_preregistered": True}


def build_index(truth: pd.DataFrame, training: pd.DataFrame, roots: list[EvaluationRoot],
                tile: TileConfig) -> tuple[pd.DataFrame, dict]:
    """The held-out index and a summary of how each truth point was resolved."""
    points = scorable_truth(truth)
    on_training = training_footprint_mask(points, training, tile)
    candidates, tiles = heldout_candidates(points[~on_training], roots, tile)
    chosen = select_tiles(points, candidates)
    index = assemble_index(points, chosen)
    crops_other_year = set(candidates["point"]) - set(chosen["point"])
    summary = {
        "truth_rows": len(truth), "excluded_class_minus_1": len(truth) - len(points),
        "on_training_footprint": int(on_training.sum()),
        "on_heldout_tile": int(candidates["point"].nunique()),
        "crops_only_on_other_year_tiles": len(crops_other_year),
        "tiles_by_root": dict(Counter(t["root"] for t in tiles)),
        "tiles_by_year": {str(y): n for y, n in sorted(Counter(t["year"] for t in tiles).items())},
        "heldout_tiles": len(tiles),
        "heldout_tiles_with_points": int(index["tile_name"].nunique()),
        "has_frame_2016": {"tiles": sum(t["has_frame_2016"] for t in tiles),
                           "points": int(index["has_frame_2016"].sum())},
        "survey_years": {str(y): int(n)
                         for y, n in index["Year"].value_counts().sort_index().items()},
    }
    return index, summary


def write_exclusive(path: Path, data: bytes) -> None:
    with open(path, "xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--truth", type=Path, required=True)
    ap.add_argument("--truth-sha256", required=True)
    ap.add_argument("--training-manifest", type=Path, required=True,
                    help="tile_bbox_manifest.parquet: the training tiles' centres")
    ap.add_argument("--training-manifest-sha256", required=True)
    ap.add_argument("--freeze-manifest", type=Path, required=True,
                    help="NFI freeze manifest whose evaluation_roots are the held-out tiles")
    ap.add_argument("--freeze-manifest-sha256", required=True)
    ap.add_argument("--expected-counts", type=Path, required=True,
                    help="the committed pre-registered count (stop rule)")
    ap.add_argument("--out", type=Path, required=True,
                    help="index parquet; the sidecar is <out>.meta.json")
    args = ap.parse_args()
    meta_path = args.out.with_name(args.out.name + ".meta.json")
    for path in (args.out, meta_path):
        if path.exists():
            raise SystemExit(f"{path} exists; refusing to overwrite")

    inputs = {"truth": file_identity(args.truth, args.truth_sha256),
              "training_manifest": file_identity(args.training_manifest,
                                                 args.training_manifest_sha256),
              "freeze_manifest": file_identity(args.freeze_manifest, args.freeze_manifest_sha256),
              "expected_counts": {"path": str(args.expected_counts),
                                  "bytes": args.expected_counts.stat().st_size,
                                  "sha256": sha256_file(args.expected_counts)}}
    evaluation_roots = roots_from_freeze(json.loads(args.freeze_manifest.read_text()))
    expected = load_expected_counts(json.loads(args.expected_counts.read_text()))

    tile = TileConfig(size_px=TILE_SIZE_PX)
    training = pd.read_parquet(args.training_manifest)
    print(f"training tiles: {len(training):,}; evaluation roots: "
          + ", ".join(f"{r.root} ({r.role})" for r in evaluation_roots), flush=True)
    index, summary = build_index(load_truth(args.truth), training, evaluation_roots, tile)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    counts = check_counts(index, expected)

    buffer = io.BytesIO()
    index.to_parquet(buffer, index=False)
    data = buffer.getvalue()
    meta = {
        "schema": "lucas-heldout-index-meta-v1", "rules_version": RULES_VERSION, "rules": RULES,
        "tile_size_px": TILE_SIZE_PX, "inputs": inputs,
        "evaluation_roots": [{"root": str(r.root), "role": r.role, "year": r.year,
                              "tiles_declared": r.tiles} for r in evaluation_roots],
        **summary, "counts": counts,
        "index": {"file": args.out.name, "rows": len(index), "bytes": len(data),
                  "sha256": hashlib.sha256(data).hexdigest()},
    }
    write_exclusive(args.out, data)
    write_exclusive(meta_path, (json.dumps(meta, indent=1, ensure_ascii=False) + "\n").encode())
    print(f"wrote {args.out} ({len(index):,} points, sha256 {meta['index']['sha256']}) "
          f"and {meta_path}")


if __name__ == "__main__":
    main()
