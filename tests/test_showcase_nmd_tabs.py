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


# ── The published layers (docs/showcase/<tab>/, docs/data/chart-data.json) ────

import re  # noqa: E402
import shutil  # noqa: E402
import xml.etree.ElementTree as ET  # noqa: E402

CONFIG = json.loads((REPO / "config/showcase/nmd_tabs.json").read_text())["tabs"]
SHOWCASE = REPO / "docs/showcase"
QML = REPO / "docs/verification/lclu-service/NMD2023bas_v2_1.qml"
QML_SHA256 = "0154ee34d2ccc150246ea4901adaac3765b9cf02b1ea5c2d35ff07fc800a4322"
OUTSIDE = ("Utanför NMD 2023", "#808080")


def _manifest(tab: str) -> dict:
    return json.loads((SHOWCASE / CONFIG[tab]["folder"] / "MANIFEST.json").read_text())


def _official() -> dict[str, tuple[str, str]]:
    """Code → (name, colour) of Naturvårdsverket's pinned NMD 2023 style, in its order."""
    assert _sha(QML) == QML_SHA256
    classes = {}
    for entry in ET.parse(QML).iter("paletteEntry"):
        code, *name = entry.attrib["label"].split()  # one label has a double space
        assert code == entry.attrib["value"]
        classes[code] = (" ".join(name), entry.attrib["color"].lower())
    return classes


def _shown_colours(path: Path) -> set[str]:
    rgba = np.asarray(Image.open(path).convert("RGBA")).reshape(-1, 4)
    return {"#%02x%02x%02x" % tuple(c[:3]) for c in np.unique(rgba[rgba[:, 3] > 0], axis=0)}


@pytest.mark.parametrize("tab", sorted(CONFIG))
def test_published_layer_matches_its_manifest_and_names_every_colour(tab: str) -> None:
    layer = _manifest(tab)["nmd_2023"]
    path = SHOWCASE / CONFIG[tab]["folder"] / layer["file"]
    assert {"sha256": _sha(path), "size": path.stat().st_size} == {k: layer[k] for k in ("sha256", "size")}
    assert _shown_colours(path) == {entry["color"] for entry in layer["legend"]}
    assert not (SHOWCASE / CONFIG[tab]["folder"] / "nmd_overlay.png").exists()  # the NMD 2018 overlay is retired


@pytest.mark.parametrize("tab", sorted(CONFIG))
def test_the_legend_is_the_pinned_official_style(tab: str) -> None:
    official = _official()
    assert len(official) == 55
    layer = _manifest(tab)["nmd_2023"]
    assert layer["qml_sha256"] == QML_SHA256 and layer["product"] == "NMD 2023 basskikt v2.1"
    names = {**official, "outside": OUTSIDE}
    assert all(names[e["key"]] == (e["name"], e["color"]) for e in layer["legend"])
    # Only the classes present, outside coverage first, then the style's order, each with its pixels.
    present = {("outside" if code == "0" else code): n for code, n in layer["codes"].items()}
    assert [e["key"] for e in layer["legend"]] == [k for k in ("outside", *official) if k in present]
    assert {e["key"]: e["pixels"] for e in layer["legend"]} == present
    assert sum(present.values()) == layer["pixels"]


@pytest.mark.parametrize("tab", sorted(CONFIG))
def test_the_layer_sits_on_the_tab_grid(tab: str) -> None:
    from imint.fetch import _to_nmd_grid

    spec, manifest = CONFIG[tab], _manifest(tab)
    west, south, east, north = spec["bounds_3006"]
    assert manifest["grid"] == {"crs": "EPSG:3006", "bounds_3006": spec["bounds_3006"], "shape": spec["shape"],
                                "transform": [10.0, 0.0, west, 0.0, -10.0, north]}
    # The grid is the generator's: _to_nmd_grid of its WGS84 coordinates.
    grid = _to_nmd_grid(spec["coords_wgs84"])
    assert [grid[k] for k in ("west", "south", "east", "north")] == spec["bounds_3006"]
    height, width = spec["shape"]
    for name in ("rgb.png", "nmd_2023.png"):
        assert Image.open(SHOWCASE / spec["folder"] / name).size == (width, height), name


def test_the_manifests_name_no_nfi_plot_no_input_path_and_no_other_position() -> None:
    def numbers(value):
        """Every number but pixel counts and file sizes, which are no positions."""
        if isinstance(value, dict):
            for key, item in value.items():
                if key not in ("pixels", "size", "codes"):
                    yield from numbers(item)
        elif isinstance(value, list):
            for item in value:
                yield from numbers(item)
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            yield value

    for tab in CONFIG:
        text = (SHOWCASE / CONFIG[tab]["folder"] / "MANIFEST.json").read_text()
        assert not re.search(r"holdoutval_|nfi20\d\d_|nfi_validation|\bplot", text, re.I), tab
        assert "/Users/" not in text and str(Path.home()) not in text, tab
        manifest = json.loads(text)
        grid = {*manifest["grid"]["bounds_3006"], *manifest["grid"]["transform"]}
        positions = {n for n in numbers(manifest) if 200_000 <= n <= 1_000_000 or 6_100_000 <= n <= 7_700_000}
        assert positions <= grid, (tab, sorted(positions - grid))


def _pct(fraction: float) -> str:
    return f"{100 * fraction:.1f}"


def test_the_grazing_chart_is_the_manifest_chart() -> None:
    sys.path.insert(0, str(REPO))
    from scripts.showcase_nmd_tabs import chart

    blocks = _manifest("grazing")["lpis_blocks"]
    data = json.loads((REPO / "docs/data/chart-data.json").read_text())
    assert data["grazing"]["nmd_within_lpis"] == blocks["chart"] == chart(
        {int(code): n for code, n in blocks["codes"].items()})
    assert blocks["blocks"] == 80 and blocks["area_ha"] == 123.7 and blocks["agoslag"] == "Bete"
    assert sum(blocks["codes"].values()) == blocks["pixels"]
    assert data["_meta"]["grazing_nmd_2023"]["source"] == "showcase/grazing/MANIFEST.json (lpis_blocks.chart)"
    official = _official()
    named = [label for label in blocks["chart"]["labels"] if not label.startswith("Övriga ")]
    assert all(any(label == name for name, _ in official.values()) for label in named)


# ── The tabs (docs/js/tab-data.js, docs/index.html) ─────────────────────────

NODE = shutil.which("node")
EVAL_TAB_DATA = ("const c = {}; require('vm').runInNewContext(require('fs').readFileSync("
                 "process.argv[1], 'utf8'), c); process.stdout.write(JSON.stringify("
                 "{tabs: c.TAB_CONFIG, legends: c.LEGENDS}));")
PANELS = {"grazing": "g-nmd", "marine_leisure": "m-nmd", "marine_commercial": "mc-nmd", "vegetationskant": "ve-nmd"}


@pytest.fixture(scope="module")
def page() -> dict:
    """TAB_CONFIG and LEGENDS as the browser builds them."""
    if NODE is None:
        pytest.skip("Node.js evaluates docs/js/tab-data.js")
    done = subprocess.run([NODE, "-e", EVAL_TAB_DATA, str(REPO / "docs/js/tab-data.js")],
                          capture_output=True, text=True, timeout=60, check=True)
    return json.loads(done.stdout)


@pytest.mark.parametrize("tab", sorted(CONFIG))
def test_the_tab_shows_the_layer_with_its_manifest_legend(page: dict, tab: str) -> None:
    config, manifest = page["tabs"][tab], _manifest(tab)
    panel = next(p for p in config["panels"] if p["id"] == PANELS[tab])
    assert "NMD 2023" in panel["title"]
    assert config["images"][PANELS[tab]] == f"showcase/{CONFIG[tab]['folder']}/nmd_2023.png"
    assert page["legends"][panel["legend"]] == [{"color": e["color"], "label": e["name"]}
                                                for e in manifest["nmd_2023"]["legend"]]
    assert [config["imgH"], config["imgW"]] == CONFIG[tab]["shape"]


def test_no_tab_uses_a_retired_nmd_2018_legend_or_overlay(page: dict) -> None:
    assert "nmd" not in page["legends"] and "nmd_grazing" not in page["legends"]
    text = (REPO / "docs/js/tab-data.js").read_text()
    assert "nmd_overlay.png" not in text


def test_the_class_table_is_the_official_style(page: dict) -> None:
    """Every NMD 2023 legend on these tabs is drawn from one table: the pinned style plus grey outside."""
    done = subprocess.run([NODE, "-e", "const c = {}; require('vm').runInNewContext(require('fs').readFileSync("
                           "process.argv[1], 'utf8'), c); process.stdout.write(JSON.stringify(c.NMD_2023_CLASSES));",
                           str(REPO / "docs/js/tab-data.js")], capture_output=True, text=True, check=True)
    table = json.loads(done.stdout)
    assert {code: (e["label"], e["color"]) for code, e in table.items()} == {"0": OUTSIDE, **_official()}


def _cards(page: dict, tab: str) -> dict:
    return {card["title"]: card for card in page["tabs"][tab]["summary"]}


def _section(tab: str) -> str:
    index = (REPO / "docs/index.html").read_text()
    return re.search(rf'<div class="sub-tab-content[^"]*" id="tab-{tab}">(.*?)'
                     r'(?:<div class="sub-tab-content|<div class="footer">)', index, re.S).group(1)


def _quoted(text: str) -> set[str]:
    return set(re.findall(r"(\d+,\d)%", text))


def test_the_marine_tabs_quote_their_manifests(page: dict) -> None:
    leisure = _manifest("marine_leisure")["nmd_2023"]
    water = _pct(leisure["level1"]["water"]["fraction"])
    groups = len([k for k in leisure["level1"] if k != "outside"])
    assert _cards(page, "marine_leisure")["NMD 2023 Marktäcke"] == {
        "title": "NMD 2023 Marktäcke", "value": f"{water}% Vatten",
        "detail": f"{groups} klassgrupper · {len(leisure['legend'])} klasser"}
    commercial = _manifest("marine_commercial")["nmd_2023"]
    sea = _pct(commercial["codes"]["62"] / commercial["pixels"])
    outside = _pct(commercial["level1"]["outside"]["fraction"])
    assert _cards(page, "marine_commercial")["NMD 2023 Marktäcke"] == {
        "title": "NMD 2023 Marktäcke", "value": f"{sea}% Hav", "detail": f"{outside}% utanför NMD 2023 (dansk sida)"}
    methods = " ".join(m["body"] for m in page["tabs"]["marine_leisure"]["copy"]["methods"])
    for text, values in ((_section("marine_leisure") + methods, {water}),
                         (_section("marine_commercial"), {sea, outside})):
        expected = {v.replace(".", ",") for v in values}
        assert _quoted(text) == expected, _quoted(text)
        # The detectors keep a box whose centre is SCL water; NMD is no land mask.
        assert "SCL-klass 6" in text
        assert not re.search(r"NMD-baserad landmask|NMD-landmask|som landmask för", text)


def test_the_grazing_tab_quotes_its_manifest(page: dict) -> None:
    from imint.schema.nmd2023 import NMD2023_LEVEL1

    blocks = _manifest("grazing")["lpis_blocks"]
    ranked = sorted(((v["fraction"], k) for k, v in blocks["level1"].items()), reverse=True)
    (top, top_key), *rest = ranked
    assert _cards(page, "grazing")["NMD 2023 inom betesblock"] == {
        "title": "NMD 2023 inom betesblock", "value": f"{_pct(top)}% {NMD2023_LEVEL1[top_key][0]}",
        "detail": " · ".join(f"{NMD2023_LEVEL1[k][0]} {_pct(f)}%" for f, k in rest[:2])}
    text = _section("grazing")
    assert _quoted(text) == {_pct(f).replace(".", ",") for f, _ in ranked[:3]}
    share = _pct(top).replace(".", ",")
    assert f"Inom de 80 betesblocken är {share}% öppen fastmark, mest gräsdominerad mark" in text
    grass = sum(blocks["codes"].get(code, 0) for code in ("4231", "4232", "4233"))
    assert top_key == "open_land" and grass > blocks["level1"]["open_land"]["pixels"] / 2


def test_every_nmd_class_chart_names_every_bar() -> None:
    """The class bar charts skip no tick label (checked in a browser; this pins the wiring)."""
    app = (REPO / "docs/js/app.js").read_text()
    assert "autoSkip: false" in app
    for canvas in ("chart-change", "chart-dnbr", "chart-l2", "chart-grazing-nmd"):
        assert re.search(rf"classBarOptions\([^;]*'{canvas}'", app, re.S), canvas


def test_chart_data_holds_only_the_charts_the_page_draws() -> None:
    data = json.loads((REPO / "docs/data/chart-data.json").read_text())
    app = (REPO / "docs/js/app.js").read_text()
    assert {key for key in data if key != "_meta"} == set(re.findall(r"CHART_DATA\.(\w+)", app))
    assert "prithvi" not in data and "chart-prithvi" not in app


def test_the_grazing_meta_holds_no_stale_nmd_numbers_and_the_page_does_not_read_it() -> None:
    meta = json.loads((SHOWCASE / "grazing/grazing_meta.json").read_text())
    assert "nmd_within_lpis" not in meta  # NMD inside the blocks is the MANIFEST's lpis_blocks
    for path in [*(REPO / "docs/js").glob("*.js"), *(REPO / "docs").glob("*.html")]:
        assert "grazing_meta" not in path.read_text(), path.name
