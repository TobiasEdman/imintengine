#!/usr/bin/env python3
"""scripts/score_lucas_heldout.py — paired comparisons of the six cells on held-out LUCAS.

The scoring of the pre-registered reading "LUCAS på tiles utanför träningen"
(docs/experiments/class-separability/retrain_five_forest.md, approved by
Tobias 2026-12-07). Reads the held-out index (build_lucas_heldout_index.py)
and each cell's per-point parquet from validate_against_lucas.py
(``--fraction --fold-28``); never constructs a model.

Per cell, as amendment 2's moment 4 and with the validator's own functions:
the hard head with 28 folded by the fraction head (overall accuracy, κ, F1
per class with at least 20 points, the 28 column unscored) and the fraction
head (argmax of tall/gran/löv against LUCAS's dominant species, mixedness
AUC).

Comparisons X − Y (``COMPARISONS``) on overall accuracy, F1 of the four
forest classes and the fraction argmax agreement: a paired block bootstrap
with 50 km EPSG:3006 squares at each point's own coordinate, resampled with
replacement, one draw per population shared by every cell, metric and
comparison; the two-sided 95 % interval is the 2.5 and 97.5 % quantiles,
without Holm. A difference is shown when the interval lies wholly on one
side of 0. Any undefined draw (an F1 whose class has neither truth points
nor predictions in the draw, amendment 1's ``f1_from_counts``; an agreement
without dominated points) leaves the interval missing and draws no
conclusion. An F1 whose class has fewer than 20 truth points in the
population is not scored at all, as the validator's per-class F1. The
year-matched subset (``year_delta == 0``) is the sensitivity population.
Per cell, how many scored points sit on a tile with the 2016 frame is
reported (descriptive).

Fails loud unless the six per-point files cover the identical point set,
every point is in the index with the index's truth, tile, coordinates, year
offset and 2016 flag, the unscored index points are exactly those outside
the validator's 504 px centre crop, and the index matches its sidecar.
``--out`` is created exclusively.

    python scripts/score_lucas_heldout.py --index I --index-meta I.meta.json \
        --cell im023_f5=lucas-per-point-im023_f5.parquet ... --out scores.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from imint.eval.fieldtruth import LUCAS_KEY, sha256_file  # noqa: E402
from imint.schema.unified_schema import UNIFIED_CLASSES  # noqa: E402
from build_lucas_heldout_index import TILE_SIZE_PX  # noqa: E402
from race_rigor_stats import block_ids  # noqa: E402
from score_nfi_amendment import f1_from_counts  # noqa: E402
from validate_against_nfi import crop_offset  # noqa: E402
from validate_against_lucas import (  # noqa: E402
    DOMINANT_TO_CLASS, FOREST_CLASSES, class_28_column, score_l2a_fraction, score_l2b,
)

CELLS = ("im023_f5", "im023_main", "im023_control", "r4",
         "im023_prithvi_f5", "im023_prithvi_control")
#: (X, Y): TESSERA f5 − main, TESSERA f5 − R4 (the served model),
#: Prithvi f5 − Prithvi control, Prithvi f5 − TESSERA f5.
COMPARISONS = (("im023_f5", "im023_main"), ("im023_f5", "r4"),
               ("im023_prithvi_f5", "im023_prithvi_control"), ("im023_prithvi_f5", "im023_f5"))
#: Compared F1 metric -> its class: tallskog, granskog, lövskog, blandskog.
F1_METRICS = {f"f1_{UNIFIED_CLASSES[c]}": c for c in (1, 2, 3, 4)}
METRICS = ("overall_accuracy", *F1_METRICS, "fraction_argmax_agreement")
PROTOCOL = {
    "block_km": 50,
    "block": "(floor(Easting / 50000), floor(Northing / 50000)), EPSG:3006, the point's own "
             "coordinate (race_rigor_stats.block_ids)",
    "bootstrap_samples": 10000,
    "bootstrap_seed": 20260818,
    "resampling": "blocks with replacement; one draw per population, the same for every cell, "
                  "metric and comparison (paired)",
    "interval_quantiles": [0.025, 0.975],
    "multiplicity": "none",
    "shown": "interval wholly above or wholly below 0",
    "undefined": "any undefined draw: no interval and no conclusion",
    "f1": "2TP / (2TP + FP + FN), undefined only when 2TP + FP + FN == 0 (amendment 1's "
          "score_nfi_amendment.f1_from_counts); truth present and no prediction gives 0",
    "fraction_argmax_agreement": "argmax(tall, gran, trivial + adel) equals LUCAS forest_dominant, "
                                 "over class 1-4 points with a dominant species; undefined "
                                 "without such points",
    "f1_min_support": "an F1 whose class has fewer than min_support truth points in the "
                      "population is not scored (no value, no interval), as the validator",
    "num_classes": 28,
    "min_support": 20,
    "tile_size_px": TILE_SIZE_PX,
    "img_size": 504,
    "unscored": "exactly the index points outside the validator's centre crop",
    "populations": {"primary": "every scored point", "year_matched": "year_delta == 0"},
}
#: Per-point values the index is the authority for.
INDEX_CHECKED = ("unified_class", "tile_name", "Easting", "Northing", "tile_year", "year_delta",
                 "has_frame_2016")
PER_POINT_COLUMNS = (*LUCAS_KEY, *INDEX_CHECKED, "pred_class", "pred_class_raw", "split",
                     "frac_tall", "frac_gran", "frac_trivial", "frac_adel", "frac_argmax",
                     "forest_dominant", "is_mixed")


def keyed(frame: pd.DataFrame, what: str) -> pd.DataFrame:
    """``frame`` with a canonical (str point_id, int Year) key, sorted, keys unique."""
    out = frame.assign(point_id=frame["point_id"].astype(str),
                       Year=frame["Year"].astype("int64"))
    repeated = out.duplicated(LUCAS_KEY)
    if repeated.any():
        raise ValueError(f"{what}: {int(repeated.sum())} repeated (point_id, Year) keys")
    return out.sort_values(LUCAS_KEY, kind="mergesort").reset_index(drop=True)


def _key_set(frame: pd.DataFrame) -> set[tuple[str, int]]:
    return set(frame[LUCAS_KEY].itertuples(index=False, name=None))


def align_cells(index: pd.DataFrame, cells: dict[str, pd.DataFrame]
                ) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """The index rows of the scored points and each cell's rows, in one order.

    Raises unless every cell scored the identical point set, each of those
    points is in the index, and each cell carries the index's ``INDEX_CHECKED``
    values.
    """
    if set(cells) != set(CELLS):
        raise ValueError(f"cells {sorted(cells)} are not the pre-registered {sorted(CELLS)}")
    frames = {}
    for name, frame in cells.items():
        missing = set(PER_POINT_COLUMNS) - set(frame.columns)
        if missing:
            raise ValueError(f"{name}: per-point file lacks {sorted(missing)}")
        frames[name] = keyed(frame, name)
    reference = frames[CELLS[0]][LUCAS_KEY]
    for name, frame in frames.items():
        if not frame[LUCAS_KEY].equals(reference):
            differing = _key_set(frame) ^ _key_set(reference)
            raise ValueError(f"cells do not cover the identical point set: {name} and "
                             f"{CELLS[0]} differ in {len(differing)} point(s)")
    points = pd.merge(reference, keyed(index, "index"), on=LUCAS_KEY, how="left",
                      validate="one_to_one", indicator=True)
    absent = points["_merge"] != "both"
    if absent.any():
        raise ValueError(f"{int(absent.sum())} scored point(s) are not in the index")
    points = points.drop(columns="_merge")
    for name, frame in frames.items():
        for column in INDEX_CHECKED:
            if not np.array_equal(frame[column].to_numpy(), points[column].to_numpy()):
                raise ValueError(f"{name}: {column} differs from the index")
    return points, frames


def crop_window() -> tuple[int, int]:
    """``[start, stop)`` of the validator's centre crop in index ``(row, col)``."""
    start = crop_offset(PROTOCOL["tile_size_px"], PROTOCOL["img_size"])
    return start, start + min(PROTOCOL["img_size"], PROTOCOL["tile_size_px"])


def assert_only_crop_drops(index: pd.DataFrame, points: pd.DataFrame) -> None:
    """The scored points must be exactly the index points inside the crop
    window, so a point lost for any other reason cannot pass as a border drop."""
    start, stop = crop_window()
    inside = index["row"].between(start, stop - 1) & index["col"].between(start, stop - 1)
    expected, scored = _key_set(keyed(index[inside], "index")), _key_set(points)
    if expected != scored:
        raise ValueError(f"scored points are not the index points inside the [{start}, {stop}) "
                         f"crop: {len(expected - scored)} inside it unscored, "
                         f"{len(scored - expected)} outside it scored")


def resampling(points: pd.DataFrame, *, seed: int, draws: int) -> tuple[np.ndarray, np.ndarray]:
    """Block code per point and the block rows to sum: row 0 every block once
    (the population itself), then ``draws`` resamples with replacement."""
    if points.empty:
        raise ValueError("an empty population cannot be resampled")
    _, codes = np.unique(block_ids(points, PROTOCOL["block_km"]), return_inverse=True)
    n_blocks = int(codes.max()) + 1
    sample = np.random.default_rng(seed).integers(0, n_blocks, size=(draws, n_blocks))
    return codes, np.vstack([np.arange(n_blocks), sample])


def _sums(values: np.ndarray, codes: np.ndarray, rows: np.ndarray) -> np.ndarray:
    per_block = np.bincount(codes, weights=values.astype(np.float64), minlength=rows.shape[1])
    return per_block[rows].sum(axis=1)


def _ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(denominator > 0, numerator / denominator, np.nan)


def dominant_species(points: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Forest points (1-4) with a LUCAS dominant species, and that species' class."""
    dominant = points["forest_dominant"].map(DOMINANT_TO_CLASS)
    unknown = points["forest_dominant"].notna() & dominant.isna()
    if unknown.any():
        raise ValueError(f"forest_dominant values outside {sorted(DOMINANT_TO_CLASS)}: "
                         f"{sorted(points.loc[unknown, 'forest_dominant'].unique())}")
    dominated = (points["unified_class"].isin(FOREST_CLASSES) & dominant.notna()).to_numpy()
    return dominated, dominant.fillna(0).to_numpy()


def metric_support(points: pd.DataFrame) -> dict[str, int]:
    """Each metric's denominator in the population: points, class points, dominated points."""
    truth = points["unified_class"]
    return {"overall_accuracy": len(points),
            **{metric: int((truth == cls).sum()) for metric, cls in F1_METRICS.items()},
            "fraction_argmax_agreement": int(dominant_species(points)[0].sum())}


def is_scored(metric: str, support: int) -> bool:
    """An F1 needs the validator's min_support truth points; the rest always score."""
    return metric not in F1_METRICS or support >= PROTOCOL["min_support"]


def metric_values(points: pd.DataFrame, frame: pd.DataFrame, codes: np.ndarray,
                  rows: np.ndarray) -> dict[str, np.ndarray]:
    """Each compared metric of one cell: index 0 the population, then one per draw."""
    truth = points["unified_class"].to_numpy(dtype=np.int64)
    pred = frame["pred_class"].to_numpy(dtype=np.int64)
    values = {"overall_accuracy": _ratio(_sums(truth == pred, codes, rows),
                                         _sums(np.ones(len(truth)), codes, rows))}
    for metric, cls in F1_METRICS.items():
        values[metric] = f1_from_counts(
            _sums((truth == cls) & (pred == cls), codes, rows),
            _sums((truth != cls) & (pred == cls), codes, rows),
            _sums((truth == cls) & (pred != cls), codes, rows))
    dominated, dominant = dominant_species(points)
    agree = dominated & (frame["frac_argmax"].to_numpy() == dominant)
    values["fraction_argmax_agreement"] = _ratio(_sums(agree, codes, rows),
                                                 _sums(dominated, codes, rows))
    return values


def _value(x: float) -> float | None:
    return None if np.isnan(x) else float(x)


def compare(x: np.ndarray, y: np.ndarray, quantiles: list[float]) -> dict:
    """X − Y: the population difference and the paired bootstrap interval."""
    difference = x - y
    draws = difference[1:]
    undefined = int(np.isnan(draws).sum())
    if undefined:
        lower = upper = None
        shown, conclusion = None, "no conclusion: undefined draws"
    else:
        lower, upper = (float(v) for v in np.quantile(draws, quantiles))
        shown = bool(lower > 0 or upper < 0)
        conclusion = ("X above Y" if lower > 0 else "X below Y" if upper < 0
                      else "no difference shown")
    return {"x": _value(x[0]), "y": _value(y[0]), "difference": _value(difference[0]),
            "interval": [lower, upper], "undefined_draws": undefined, "shown": shown,
            "conclusion": conclusion}


def not_scored(support: int) -> dict:
    """A comparison of an F1 below min_support: no value, no interval, the reason."""
    return {"x": None, "y": None, "difference": None, "interval": [None, None],
            "undefined_draws": None, "shown": None,
            "conclusion": f"not scored: support {support} < min_support {PROTOCOL['min_support']}"}


def cell_report(frame: pd.DataFrame) -> dict:
    """Amendment 2's moment-4 metrics of one cell, by the validator's functions,
    and how many of its points sit on a tile with the 2016 frame."""
    l2b = score_l2b(frame, num_classes=PROTOCOL["num_classes"],
                    min_support=PROTOCOL["min_support"])
    frame_2016 = frame["has_frame_2016"].astype(bool)
    return {"hard_28_folded": l2b["all"], "class_28_column": class_28_column(frame)["all"],
            "fraction": score_l2a_fraction(frame),
            "has_frame_2016": {"present": int(frame_2016.sum()),
                               "absent": int((~frame_2016).sum())}}


def evaluate(points: pd.DataFrame, frames: dict[str, pd.DataFrame], mask: np.ndarray, *,
             seed: int, draws: int, quantiles: list[float]) -> dict:
    """Per-cell metrics and the paired comparisons on one population."""
    sub = points[mask].reset_index(drop=True)
    cells = {name: frame[mask].reset_index(drop=True) for name, frame in frames.items()}
    codes, rows = resampling(sub, seed=seed, draws=draws)
    values = {name: metric_values(sub, frame, codes, rows) for name, frame in cells.items()}
    support = metric_support(sub)
    scored = {metric: is_scored(metric, support[metric]) for metric in METRICS}

    def comparison(x: str, y: str, metric: str) -> dict:
        result = (compare(values[x][metric], values[y][metric], quantiles) if scored[metric]
                  else not_scored(support[metric]))
        return dict(result, support=support[metric])
    return {
        "points": len(sub), "blocks": rows.shape[1], "support": support,
        "cells": {name: dict(cell_report(frame), compared_metrics={
            metric: _value(values[name][metric][0]) if scored[metric] else None
            for metric in METRICS}) for name, frame in cells.items()},
        "comparisons": [{"x": x, "y": y, "metrics": {metric: comparison(x, y, metric)
                                                     for metric in METRICS}}
                        for x, y in COMPARISONS],
    }


def score(index: pd.DataFrame, cells: dict[str, pd.DataFrame], *, seed: int, draws: int,
          quantiles: list[float]) -> dict:
    points, frames = align_cells(index, cells)
    assert_only_crop_drops(index, points)
    year_matched = (points["year_delta"] == 0).to_numpy()
    start, stop = crop_window()
    return {
        "index_points": len(index), "scored_points": len(points),
        "unscored_index_points": len(index) - len(points),
        "crop_window": {"start": start, "stop": stop},
        "populations": {
            "primary": evaluate(points, frames, np.ones(len(points), dtype=bool),
                                seed=seed, draws=draws, quantiles=quantiles),
            "year_matched": evaluate(points, frames, year_matched,
                                     seed=seed, draws=draws, quantiles=quantiles),
        },
    }


def verified_index(path: Path, meta_path: Path) -> tuple[pd.DataFrame, dict]:
    """The index whose digest its sidecar records, built under the stop rule."""
    meta = json.loads(meta_path.read_text())
    digest = sha256_file(path)
    if digest != meta["index"]["sha256"] or not meta["counts"]["matches_preregistered"]:
        raise ValueError(f"{path} is not the index its sidecar {meta_path} certifies")
    identity = {"index": {"path": str(path), "bytes": path.stat().st_size, "sha256": digest},
                "index_meta": {"path": str(meta_path), "sha256": sha256_file(meta_path)}}
    return pd.read_parquet(path), identity


def parse_cell(value: str) -> tuple[str, Path]:
    name, sep, path = value.partition("=")
    if not sep or name not in CELLS or not path:
        raise argparse.ArgumentTypeError(f"--cell takes NAME=PATH with NAME in {CELLS}")
    return name, Path(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", type=Path, required=True)
    ap.add_argument("--index-meta", type=Path, required=True)
    ap.add_argument("--cell", type=parse_cell, action="append", required=True,
                    help="NAME=per-point parquet, once for each of the six cells")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    paths = dict(args.cell)
    if len(paths) != len(args.cell) or set(paths) != set(CELLS):
        ap.error(f"give each of {CELLS} exactly once")
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; refusing to overwrite")

    index, inputs = verified_index(args.index, args.index_meta)
    inputs["per_point"] = {name: {"path": str(p), "bytes": p.stat().st_size,
                                  "sha256": sha256_file(p)} for name, p in sorted(paths.items())}
    cells = {name: pd.read_parquet(p) for name, p in paths.items()}
    result = score(index, cells, seed=PROTOCOL["bootstrap_seed"],
                   draws=PROTOCOL["bootstrap_samples"], quantiles=PROTOCOL["interval_quantiles"])
    report = {"schema": "lucas-heldout-scores-v1",
              "preregistration": "docs/experiments/class-separability/retrain_five_forest.md, "
                                 "LUCAS på tiles utanför träningen, förregistrerat",
              "protocol": PROTOCOL, "cells": list(CELLS),
              "comparisons": [f"{x} - {y}" for x, y in COMPARISONS], "metrics": list(METRICS),
              "inputs": inputs, **result}
    with open(args.out, "x") as stream:
        stream.write(json.dumps(report, indent=1, ensure_ascii=False, allow_nan=False) + "\n")
    print(f"wrote {args.out}: {result['scored_points']} of {result['index_points']} index points "
          f"scored, {result['populations']['year_matched']['points']} year-matched")


if __name__ == "__main__":
    main()
