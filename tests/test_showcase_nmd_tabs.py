"""NMD 2023 on the Betesmark, Marin, Sjöfart and Vegetationskant tabs (scripts/showcase_nmd_tabs.py)."""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
pytest.importorskip("geopandas")
from PIL import Image  # noqa: E402
from rasterio.transform import Affine  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts/showcase_nmd_tabs.py"

# Two small tabs side by side on the 10 m lattice, in the middle of the real grazing tab's
# area: its WGS84 box is the clip the blocks go through, and its edges are slanted in SWEREF 99 TM.
WEST, NORTH = 403190, 6201620
GRAZING = {"bounds": [WEST, NORTH - 200, WEST + 300, NORTH], "shape": [20, 30]}
MARINE = {"bounds": [WEST + 300, NORTH - 150, WEST + 550, NORTH], "shape": [15, 25]}
COORDS = {"west": 13.42, "south": 55.935, "east": 13.48, "north": 55.965}
GRASS, SHRUB = "#ffd27e", "#ccd69e"  # 4232 and 4211 in Naturvårdsverket's style
# A pasture block over the grazing tab's pixel columns 2-11, rows 3-8; one field block outside the filter.
BLOCK_CELLS = (2, 12, 3, 9)  # col0, col1 (exclusive), row0, row1 (exclusive)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _config(tmp_path: Path) -> Path:
    tabs = {
        "grazing": {"folder": "grazing", "coords_wgs84": COORDS, "crs": "EPSG:3006",
                    "bounds_3006": GRAZING["bounds"], "shape": GRAZING["shape"],
                    "lpis": {"agoslag": "Bete", "drawn_blocks": "data/lpis.geojson"}},
        "marine_leisure": {"folder": "marine", "coords_wgs84": COORDS, "crs": "EPSG:3006",
                           "bounds_3006": MARINE["bounds"], "shape": MARINE["shape"]},
    }
    path = tmp_path / "nmd_tabs.json"
    path.write_text(json.dumps({"version": 1, "tabs": tabs}))
    return path


def _block_ring(col0: int, col1: int, row0: int, row1: int) -> list[list[float]]:
    """A block inside the cells, 0.5 m in from their edges: it covers exactly those pixel centres."""
    west, east = WEST + 10 * col0 + 0.5, WEST + 10 * col1 - 0.5
    north, south = NORTH - 10 * row0 - 0.5, NORTH - 10 * row1 + 0.5
    return [[west, north], [east, north], [east, south], [west, south], [west, north]]


def _drawn(ring: list[list[float]]) -> list[list[int]]:
    """Each vertex on the pixel that holds it, as [col, row]: what the tab's lpis.geojson keeps."""
    return [[math.floor((x - WEST) / 10), math.floor((NORTH - y) / 10)] for x, y in ring]


def _inputs(tmp_path: Path, *, code: int = 4211, tamper: bool = False, rgb_width: int | None = None) -> list[str]:
    docs = tmp_path / "docs"
    for folder, spec in (("grazing", GRAZING), ("marine", MARINE)):
        (docs / "showcase" / folder).mkdir(parents=True)
        height, width = spec["shape"]
        Image.new("RGB", (rgb_width if folder == "grazing" and rgb_width else width, height)).save(
            docs / "showcase" / folder / "rgb.png")
    (docs / "data").mkdir()
    chart_data = {"change": {"labels": ["kept"]},
                  "grazing": {"classification": {"labels": ["kept"]},
                              "nmd_within_lpis": {"labels": ["Våtmark"], "fractions": [6.6]}}}
    (docs / "data/chart-data.json").write_text(json.dumps(chart_data))
    ring = _block_ring(*BLOCK_CELLS)
    drawn = _drawn(ring)
    if tamper:
        drawn[1][0] += 1
    (docs / "data/lpis.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [drawn]},
         "properties": {"blockid": "100"}}]}))
    lpis = {"type": "FeatureCollection",
            "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::3006"}},
            "features": [
                {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
                 "properties": {"blockid": "100", "agoslag": "Bete", "arslager": 2025, "areal": 0.5}},
                {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [_block_ring(14, 20, 3, 9)]},
                 "properties": {"blockid": "200", "agoslag": "Åker", "arslager": 2025, "areal": 0.3}}]}
    (tmp_path / "lpis.geojson").write_text(json.dumps(lpis))

    # NMD 2023: frisk gräsdominerad mark everywhere with a 10 px margin; one code at the
    # grazing tab's north-west pixel; the marine tab's last column outside coverage (0).
    codes = np.full((40, 75), 4232, np.uint16)
    codes[10, 10] = code
    codes[:, 10 + 30 + 24] = 0
    with rasterio.open(tmp_path / "nmd2023.tif", "w", driver="GTiff", width=75, height=40, count=1,
                       dtype="uint16", crs="EPSG:3006",
                       transform=Affine(10, 0, WEST - 100, 0, -10, NORTH + 100)) as dst:
        dst.write(codes, 1)
    return ["--nmd2023-raster", str(tmp_path / "nmd2023.tif"), "--lpis", str(tmp_path / "lpis.geojson"),
            "--config", str(_config(tmp_path)), "--docs", str(docs)]


def _run(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, cwd=REPO)


def test_each_tab_gets_its_nmd_2023_layer_bound_to_the_raster(tmp_path: Path) -> None:
    result = _run(_inputs(tmp_path))
    assert result.returncode == 0, result.stderr
    docs = tmp_path / "docs"
    grazing = json.loads((docs / "showcase/grazing/MANIFEST.json").read_text())
    marine = json.loads((docs / "showcase/marine/MANIFEST.json").read_text())
    raster = tmp_path / "nmd2023.tif"
    for folder, manifest in (("grazing", grazing), ("marine", marine)):
        assert str(tmp_path) not in json.dumps(manifest)
        layer = manifest["nmd_2023"]
        assert layer["raster"] == {"file": raster.name, "sha256": _sha(raster), "size": raster.stat().st_size}
        assert _sha(docs / "showcase" / folder / layer["file"]) == layer["sha256"]
    # Own classes: the north-west pixel is 4211, drawn in its own colour.
    layer = grazing["nmd_2023"]
    assert layer["codes"] == {"4211": 1, "4232": 599}
    assert [(e["key"], e["name"], e["color"]) for e in layer["legend"]] == [
        ("4211", "Torr buskdominerad mark", SHRUB), ("4232", "Frisk gräsdominerad mark", GRASS)]
    nw = Image.open(docs / "showcase/grazing/nmd_2023.png").convert("RGB").getpixel((0, 0))
    assert "#%02x%02x%02x" % nw == SHRUB
    # Outside coverage is grey and named first.
    assert marine["nmd_2023"]["legend"][0] == {"key": "outside", "color": "#808080",
                                              "name": "Utanför NMD 2023", "pixels": 15}
    assert marine["grid"]["transform"] == [10.0, 0.0, WEST + 300.0, 0.0, -10.0, float(NORTH)]


def test_the_grazing_chart_counts_the_pasture_blocks_only(tmp_path: Path) -> None:
    result = _run(_inputs(tmp_path))
    assert result.returncode == 0, result.stderr
    docs = tmp_path / "docs"
    blocks = json.loads((docs / "showcase/grazing/MANIFEST.json").read_text())["lpis_blocks"]
    col0, col1, row0, row1 = BLOCK_CELLS
    assert blocks["blocks"] == 1 and blocks["agoslag"] == "Bete" and blocks["arslager"] == [2025]
    assert blocks["pixels"] == (col1 - col0) * (row1 - row0) == 60
    assert blocks["codes"] == {"4232": 60}  # the 4211 pixel and the field block lie outside
    assert blocks["level1"] == {"open_land": {"pixels": 60, "fraction": 1.0}}
    assert blocks["source"]["file"] == "lpis.geojson"
    chart_data = json.loads((docs / "data/chart-data.json").read_text())
    assert chart_data["grazing"]["nmd_within_lpis"] == blocks["chart"] == {
        "labels": ["Frisk gräsdominerad mark"], "fractions": [100.0],
        "colors": ["rgba(255,210,126,0.85)"], "borders": [GRASS]}
    # The other charts are kept; this run is named.
    assert chart_data["change"] == {"labels": ["kept"]}
    assert chart_data["grazing"]["classification"] == {"labels": ["kept"]}
    assert chart_data["_meta"]["grazing_nmd_2023"]["keys"] == ["grazing.nmd_within_lpis"]


def test_classes_under_one_percent_share_one_bar() -> None:
    sys.path.insert(0, str(REPO))
    from scripts.showcase_nmd_tabs import OTHER_COLOUR, chart

    built = chart({4232: 900, 115: 95, 200: 3, 51: 2})
    assert built["labels"] == ["Frisk gräsdominerad mark", "Triviallövskog på fastmark",
                               "Övriga 2 klasser (under 1% var)"]
    assert built["fractions"] == [90.0, 9.5, 0.5]
    assert built["borders"][-1] == OTHER_COLOUR


def test_a_block_that_differs_from_the_tab_is_refused_before_writing(tmp_path: Path) -> None:
    result = _run(_inputs(tmp_path, tamper=True))
    assert result.returncode != 0 and "LPIS block 100 differs from the block lpis.geojson draws" in result.stderr
    assert not list((tmp_path / "docs/showcase").glob("*/nmd_2023.png"))
    assert "_meta" not in json.loads((tmp_path / "docs/data/chart-data.json").read_text())


def test_a_code_outside_nmd_2023_is_refused_before_writing(tmp_path: Path) -> None:
    result = _run(_inputs(tmp_path, code=999))
    assert result.returncode != 0 and "codes outside its legend: [999]" in result.stderr
    assert not list((tmp_path / "docs/showcase").glob("*/nmd_2023.png"))


def test_a_tab_image_off_the_grid_is_refused(tmp_path: Path) -> None:
    result = _run(_inputs(tmp_path, rgb_width=31))
    assert result.returncode != 0 and "grazing: rgb.png is 31x20, the grid is 30x20" in result.stderr
    assert not list((tmp_path / "docs/showcase").glob("*/nmd_2023.png"))
