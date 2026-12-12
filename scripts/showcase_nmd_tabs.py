#!/usr/bin/env python3
"""NMD 2023 on the Betesmark, Marin (fritid), Sjöfart and Vegetationskant tabs.

Each tab of config/showcase/nmd_tabs.json gets ``nmd_2023.png`` in its
docs/showcase/ folder: NMD 2023 basskikt v2.1 read from the national raster
on the tab's grid, the 10 m EPSG:3006 grid of the tab's other images (its
rgb.png must have the grid's shape), never resampled. The layer is drawn by
``plan_nmd`` of scripts/showcase_fire_years.py, as the fire tab's NMD 2023
panel is: Naturvårdsverket's own classes and colours, grey outside NMD
2023's coverage. A code outside the product's classes is refused.

The Betesmark tab also gets the NMD 2023 classes inside its LPIS pasture
blocks, for its chart (``grazing.nmd_within_lpis`` in
docs/data/chart-data.json) and its card. The blocks are Jordbruksverket's,
fetched with ``imint.fetch.fetch_lpis_polygons`` (or read from ``--lpis``)
and clipped to the tab's area as scripts/generate_grazing_showcase.py did.
The run is refused unless every block, put on the tab's pixel grid the way
``save_lpis_geojson`` does it, is the block the tab draws
(docs/data/lpis.geojson). The chart shows each class with at least 1 % of
the block area; the others share one bar.

Each folder's MANIFEST.json binds nmd_2023.png by sha256 to the raster (file
name, size, sha256) and the window read from it, and lists the classes
present (the legend), the code counts and klassgrupp shares the tab quotes.
chart-data.json keeps its other keys and names this run under ``_meta``.
No input path is recorded. Everything is validated before the first file is
written.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from imint.analyzers.nmd import NMD2023_LEGEND  # noqa: E402
from imint.fetch import LPIS_LAYER, fetch_lpis_polygons, read_nmd2023_window  # noqa: E402
from imint.schema.nmd2023 import (  # noqa: E402
    NMD2023_CLASSES, NMD2023_OUTSIDE, NMD2023_OUTSIDE_NAME)
from scripts.showcase_fire_years import (  # noqa: E402
    aoi_bbox, git_state, identity, plan_nmd, write_outputs)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config/showcase/nmd_tabs.json"
DOCS = ROOT / "docs"
CHART_DATA = Path("data/chart-data.json")
CHART_KEY = ("grazing", "nmd_within_lpis")
RES = 10
#: A class with less of the block area than this shares the chart's last bar.
MIN_CHART_SHARE = 0.01
#: That bar's colour: no NMD 2023 class has it, nor does outside coverage.
OTHER_COLOUR = "#6b7280"
OUTSIDE_COLOUR = "#808080"


def load_tabs(path: Path) -> dict[str, dict]:
    """The tabs of ``path``, each with ``aoi`` in the form plan_nmd reads."""
    tabs = json.loads(path.read_text())["tabs"]
    for tab in tabs.values():
        west, _south, _east, north = tab["bounds_3006"]
        tab["aoi"] = {"crs": tab["crs"], "bounds_3006": tab["bounds_3006"], "shape": tab["shape"],
                      "transform": [float(RES), 0.0, float(west), 0.0, -float(RES), float(north)]}
        aoi_bbox(tab["aoi"])  # on the 10 m lattice, shape matching the bounds
    return tabs


def check_image_grid(docs: Path, name: str, tab: dict) -> None:
    """The tab's RGB image must have the grid's shape: the layer is drawn over it."""
    height, width = tab["shape"]
    with Image.open(docs / "showcase" / tab["folder"] / "rgb.png") as image:
        if image.size != (width, height):
            raise ValueError(f"{name}: rgb.png is {image.size[0]}x{image.size[1]}, "
                             f"the grid is {width}x{height}")


def check_legend(name: str, legend: list[dict]) -> None:
    colours = [entry["color"] for entry in legend]
    if len(set(colours)) != len(colours):
        raise ValueError(f"{name}: two legend entries share a colour: {colours}")


def _rgba(colour: str, alpha: float = 0.85) -> str:
    red, green, blue = bytes.fromhex(colour[1:])
    return f"rgba({red},{green},{blue},{alpha})"


# ── LPIS pasture blocks (Betesmark) ──────────────────────────────────────────

def lpis_blocks(tab: dict, lpis_file: Path | None):
    """The tab's pasture blocks in EPSG:3006, clipped as the tab's generator clipped them."""
    import geopandas as gpd
    from shapely.geometry import box

    agoslag = tab["lpis"]["agoslag"]
    coords = tab["coords_wgs84"]
    if lpis_file is None:
        gdf = fetch_lpis_polygons(bbox=coords, agoslag=agoslag)
        source = {"service": "Jordbruksverket WFS", "layer": LPIS_LAYER}
    else:
        gdf = gpd.read_file(lpis_file)
        gdf = gdf[gdf["agoslag"] == agoslag]
        source = {"file": lpis_file.name, **identity(lpis_file)}
    if gdf.crs is None or gdf.crs.to_epsg() != 3006:
        raise ValueError(f"LPIS blocks must be in EPSG:3006, got {gdf.crs}")
    clip = gpd.GeoDataFrame(
        geometry=[box(coords["west"], coords["south"], coords["east"], coords["north"])],
        crs="EPSG:4326").to_crs(gdf.crs)
    return gpd.clip(gdf, clip), source


def check_drawn_blocks(blocks, tab: dict, drawn_path: Path) -> None:
    """Each block on the tab's pixel grid must be the block the tab draws.

    ``save_lpis_geojson`` puts a vertex on the pixel that holds it
    (``AffineTransformer.rowcol``); the tab's file keeps ``[col, row]``.
    Both are compared exactly after ``shapely.normalize``, which only fixes
    where each ring starts and which way it runs.
    """
    import shapely
    from rasterio.transform import Affine, AffineTransformer
    from shapely.geometry import shape

    transformer = AffineTransformer(Affine(*tab["aoi"]["transform"]))

    def to_pixels(xy: np.ndarray) -> np.ndarray:
        rows, cols = transformer.rowcol(xy[:, 0], xy[:, 1])
        return np.column_stack([cols, rows]).astype(float)

    drawn = {feature["properties"]["blockid"]: feature["geometry"]
             for feature in json.loads(drawn_path.read_text())["features"]}
    ids = [str(block_id) for block_id in blocks["blockid"]]
    if sorted(ids) != sorted(drawn):
        raise ValueError(f"LPIS blocks {sorted(set(ids) ^ set(drawn))} differ from "
                         f"{drawn_path.name}; the tab's blocks have changed")
    for block_id, geometry in zip(ids, blocks.geometry):
        pixel = shapely.normalize(shapely.transform(geometry, to_pixels))
        if not shapely.equals_exact(pixel, shapely.normalize(shape(drawn[block_id])), tolerance=0):
            raise ValueError(f"LPIS block {block_id} differs from the block {drawn_path.name} draws")


def chart(codes: dict[int, int]) -> dict:
    """The tab's bar chart: classes with at least MIN_CHART_SHARE of the blocks, largest first."""
    total = sum(codes.values())
    order = {code: i for i, code in enumerate([NMD2023_OUTSIDE, *NMD2023_CLASSES])}
    names = {NMD2023_OUTSIDE: (NMD2023_OUTSIDE_NAME, OUTSIDE_COLOUR), **NMD2023_CLASSES}
    ranked = sorted(codes.items(), key=lambda item: (-item[1], order[item[0]]))
    shown = [(code, n) for code, n in ranked if n / total >= MIN_CHART_SHARE]
    rest = [n for code, n in ranked if n / total < MIN_CHART_SHARE]
    rows = [(names[code][0], n, names[code][1]) for code, n in shown]
    if rest:
        rows.append((f"Övriga {len(rest)} klasser (under {MIN_CHART_SHARE:.0%} var)",
                     sum(rest), OTHER_COLOUR))
    return {
        "labels": [label for label, _n, _colour in rows],
        "fractions": [round(100 * n / total, 1) for _label, n, _colour in rows],
        "colors": [_rgba(colour) for _label, _n, colour in rows],
        "borders": [colour for _label, _n, colour in rows],
    }


def plan_lpis(tab: dict, raw: np.ndarray, docs: Path, lpis_file: Path | None) -> dict:
    """NMD 2023 codes inside the tab's pasture blocks, and the chart built from them."""
    from rasterio.features import rasterize
    from rasterio.transform import Affine
    from shapely import to_wkb

    blocks, source = lpis_blocks(tab, lpis_file)
    drawn_path = docs / tab["lpis"]["drawn_blocks"]
    check_drawn_blocks(blocks, tab, drawn_path)
    geometries = [g for g in blocks.geometry if g is not None and not g.is_empty]
    mask = rasterize([(g, 1) for g in geometries], out_shape=raw.shape,
                     transform=Affine(*tab["aoi"]["transform"]), fill=0, dtype=np.uint8)
    inside = raw[mask == 1]
    if not inside.size:
        raise ValueError("no pixel lies inside the LPIS blocks")
    codes_present, counts = np.unique(inside, return_counts=True)
    codes = dict(zip(codes_present.tolist(), counts.tolist()))
    keys = list(NMD2023_LEGEND.level1)
    l1_counts = np.bincount(NMD2023_LEGEND.l1_raster(inside), minlength=len(keys) + 1)
    level1 = {key: {"pixels": int(n), "fraction": round(int(n) / inside.size, 4)}
              for key, n in zip([NMD2023_LEGEND.unmapped_key, *keys], l1_counts.tolist()) if n}
    geometry = hashlib.sha256()
    for block_id, g in sorted(zip(blocks["blockid"].astype(str), blocks.geometry)):
        geometry.update(block_id.encode() + to_wkb(g, hex=False))
    return {
        "source": source,
        "agoslag": tab["lpis"]["agoslag"],
        "arslager": sorted({int(y) for y in blocks["arslager"]}) if "arslager" in blocks else [],
        "blocks": len(blocks),
        "area_ha": round(float(blocks.geometry.area.sum()) / 10_000, 1),
        "geometry_sha256": geometry.hexdigest(),
        "drawn_blocks": {"file": tab["lpis"]["drawn_blocks"], **identity(drawn_path)},
        "pixels": int(inside.size),
        "codes": {str(code): int(n) for code, n in codes.items()},
        "level1": level1,
        "chart": chart(codes),
    }


# ── Output ───────────────────────────────────────────────────────────────────

def updated_chart_data(path: Path, value: dict, meta: dict) -> dict:
    """chart-data.json with the grazing NMD chart replaced and this run named under ``_meta``."""
    data = json.loads(path.read_text())
    parent = data
    for key in CHART_KEY[:-1]:
        parent = parent[key]
    if CHART_KEY[-1] not in parent:
        raise ValueError(f"{path.name} has no {'.'.join(CHART_KEY)} to replace")
    parent[CHART_KEY[-1]] = value
    data.setdefault("_meta", {})["grazing_nmd_2023"] = meta
    return data


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nmd2023-raster", type=Path, required=True, help="NMD2023bas_v2_1.tif")
    ap.add_argument("--lpis", type=Path, default=None,
                    help="GeoJSON of LPIS blocks in EPSG:3006 (fetch_lpis_polygons' columns); "
                         "default: fetch them from Jordbruksverket's WFS")
    ap.add_argument("--config", type=Path, default=CONFIG)
    ap.add_argument("--docs", type=Path, default=DOCS, help="the showcase root (docs/)")
    args = ap.parse_args()

    sha, dirty = git_state(ROOT)  # before any output exists in the tree
    produced_at = datetime.now(timezone.utc).isoformat()
    tabs = load_tabs(args.config)
    plans = {}
    for name, tab in tabs.items():
        check_image_grid(args.docs, name, tab)
        layer = plan_nmd("nmd_2023", args.nmd2023_raster, tab["aoi"])
        check_legend(name, layer["record"]["legend"])
        plans[name] = {"layer": layer}
        if "lpis" in tab:
            raw, _transform, _crs = read_nmd2023_window(aoi_bbox(tab["aoi"]), str(args.nmd2023_raster))
            if hashlib.sha256(np.ascontiguousarray(raw).tobytes()).hexdigest() != \
                    layer["record"]["window"]["sha256"]:
                raise RuntimeError(f"{name}: the NMD 2023 window changed between two reads")
            plans[name]["lpis"] = plan_lpis(tab, raw, args.docs, args.lpis)
    chart_path = args.docs / CHART_DATA
    lpis_tabs = [name for name in plans if "lpis" in plans[name]]
    if len(lpis_tabs) != 1:
        raise ValueError(f"exactly one tab must have LPIS blocks for the chart, got {lpis_tabs}")
    chart_data = updated_chart_data(chart_path, plans[lpis_tabs[0]]["lpis"]["chart"], {
        "keys": [".".join(CHART_KEY)],
        "produced_by": "scripts/showcase_nmd_tabs.py",
        "produced_at": produced_at,
        "git_sha": sha, "git_dirty": dirty,
        "source": f"showcase/{tabs[lpis_tabs[0]]['folder']}/MANIFEST.json (lpis_blocks.chart)",
    })

    summary = {}
    for name, plan in plans.items():
        tab = tabs[name]
        out_dir = args.docs / "showcase" / tab["folder"]
        # plan_nmd's layers are written by the fire script's writer; there is no TESSERA copy here.
        written = write_outputs(out_dir, {"copies": []}, {"nmd_2023": plan["layer"]})
        record = plan["layer"]["record"]
        manifest = {
            "description": (f"NMD 2023 layer of the {name} tab on the tab's grid, drawn from the "
                            "national raster. Written by scripts/showcase_nmd_tabs.py; the tab's "
                            "other files predate it."),
            "produced_at": produced_at,
            "produced_by": "scripts/showcase_nmd_tabs.py",
            "git_sha": sha, "git_dirty": dirty,
            "tab": name,
            "grid": {key: tab["aoi"][key] for key in ("crs", "bounds_3006", "shape", "transform")},
            "nmd_2023": {**record, **written[record["file"]]},
            **({"lpis_blocks": plan["lpis"]} if "lpis" in plan else {}),
        }
        (out_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
        summary[name] = {"level1": record["level1"], "classes": len(record["legend"]),
                         **({"lpis_level1": plan["lpis"]["level1"]} if "lpis" in plan else {})}
    chart_path.write_text(json.dumps(chart_data, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
