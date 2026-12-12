"""The fire tab's year-by-year land cover and NMD layers (scripts/showcase_fire_years.py)."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
from PIL import Image  # noqa: E402
from rasterio.transform import Affine  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts/showcase_fire_years.py"
AOI = json.loads((REPO / "config/lclu/fire_karbole.json").read_text())["aoi"]
HEIGHT, WIDTH = AOI["shape"]
PINE, BURNT = "#6d8b05", "#cdcd66"  # two colours of the service legend
NMD2018_QML = REPO / "docs/verification/nmd2018/nmd2018bas_ogeneraliserad_v1_1.qml"
NMD2018_QML_SHA256 = "8faa67351c71a641a7ee2f4e4d868c076e44e1810b9dfeec99241e3769752dfd"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _identity(path: Path) -> dict:
    return {"sha256": _sha(path), "size": path.stat().st_size}


def _raster(path: Path, codes: np.ndarray) -> Path:
    """A GeoTIFF on the AOI's 10 m lattice with a 10 px margin around the AOI."""
    west, _, _, north = AOI["bounds_3006"]
    with rasterio.open(path, "w", driver="GTiff", width=codes.shape[1], height=codes.shape[0],
                       count=1, dtype=codes.dtype.name, crs="EPSG:3006",
                       transform=Affine(10, 0, west - 100, 0, -10, north + 100)) as dst:
        dst.write(codes, 1)
    return path


def _inputs(tmp_path: Path, *, nmd2018_code: int = 113, nmd2023_code: int = 118,
            tamper: bool = False) -> list[str]:
    run = tmp_path / "run"
    legend = [{"id": 1, "name": "Tallskog på fastmark", "color": PINE},
              {"id": 6, "name": "Temporärt ej skog på fastmark", "color": BURNT},
              {"id": 255, "name": "Data saknas", "color": None}]
    run.mkdir()
    (run / "legend.json").write_text(json.dumps(legend))
    years = {}
    for year in (2024, 2025):
        rgba = np.zeros((HEIGHT, WIDTH, 4), np.uint8)
        rgba[..., 3] = 255
        rgba[: HEIGHT // 2, :, :3] = list(bytes.fromhex(PINE[1:]))
        rgba[HEIGHT // 2:, :, :3] = list(bytes.fromhex(BURNT[1:]))
        (run / str(year)).mkdir()
        png = run / str(year) / "classification.png"
        Image.fromarray(rgba).save(png)
        years[str(year)] = {
            "tessera_year": year, "vpp_year": 2024, "vpp_year_substituted": year == 2025,
            "outputs": {"classification.png": _identity(png)},
            "class_counts": {"1": 1, "6": 1},
            **({"note": "TESSERA 2025 with HR-VPP 2024"} if year == 2025 else {}),
        }
    if tamper:
        Image.new("RGBA", (WIDTH, HEIGHT), (*bytes.fromhex(PINE[1:]), 255)).save(
            run / "2024" / "classification.png")
    manifest = {
        "aoi": AOI, "legend": _identity(run / "legend.json"),
        "run_args": {"run_id": "RUN", "output_location": "pvc:/fire"},
        "produced_at": "2026-11-07T00:00:00+00:00", "git_sha": "a" * 40,
        "image": "python@sha256:" + "b" * 64, "image_digest": "sha256:" + "b" * 64,
        "model": {"name": "TESSERA R4", "checkpoint": {"sha256": "c" * 64, "size": 1}},
        "historical_note": "Fasta stödlager.",
        "vpp_year_substitutions": [{"year": 2025, "vpp_year": 2024, "label": "växtfenologi från 2024",
                                    "note": "not copied"}],
        "years": years,
    }
    (run / "MANIFEST.json").write_text(json.dumps(manifest))
    shape = (HEIGHT + 20, WIDTH + 20)
    codes_2018 = np.full(shape, 111, np.uint8)
    codes_2018[10, 10] = nmd2018_code  # the AOI's north-west pixel
    nmd2018 = _raster(tmp_path / "nmd2018.tif", codes_2018)
    codes_2023 = np.full(shape, 118, np.uint16)
    codes_2023[10, 10] = nmd2023_code
    nmd2023 = _raster(tmp_path / "nmd2023.tif", codes_2023)
    return ["--tessera-run", str(run), "--nmd2018-raster", str(nmd2018),
            "--nmd2023-raster", str(nmd2023), "--out-dir", str(tmp_path / "out")]


def _run(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, cwd=REPO)


def test_layers_are_bound_to_their_sources_and_name_no_input_path(tmp_path: Path) -> None:
    result = _run(_inputs(tmp_path, nmd2023_code=4211))
    assert result.returncode == 0, result.stderr
    out = tmp_path / "out"
    text = (out / "MANIFEST.json").read_text()
    assert str(tmp_path) not in text
    manifest = json.loads(text)
    years = manifest["tessera_r4"]["years"]
    assert {y: v["label"] for y, v in years.items()} == {"2024": "2024", "2025": "2025 · växtfenologi från 2024"}
    run = tmp_path / "run"
    for year, record in years.items():
        assert _sha(out / record["file"]) == record["sha256"] == _sha(run / year / "classification.png")
        assert [e["color"] for e in record["legend"]] == [PINE, BURNT]
    assert manifest["tessera_r4"]["source"]["manifest"] == _identity(run / "MANIFEST.json")
    nmd18, nmd23 = manifest["nmd_2018"], manifest["nmd_2023"]
    assert nmd18["level1"] == {"forest": {"pixels": HEIGHT * WIDTH, "fraction": 1.0}}
    assert nmd18["raster"] == {"file": "nmd2018.tif", **_identity(tmp_path / "nmd2018.tif")}
    # NMD 2018 keeps its own classes too: 113 is barrblandskog, not the level-2 table's lövskog.
    assert [(e["key"], e["name"], e["color"]) for e in nmd18["legend"]] == [
        ("111", "Tallskog utanför våtmark", "#6e8c05"), ("113", "Barrblandskog utanför våtmark", "#4e7000")]
    nw = Image.open(out / nmd18["file"]).convert("RGB").getpixel((0, 0))
    assert "#%02x%02x%02x" % nw == "#4e7000"
    assert nmd23["codes"] == {"118": HEIGHT * WIDTH - 1, "4211": 1}
    assert [(e["name"], e["color"]) for e in nmd23["legend"]] == [
        ("Temporärt ej skog på fastmark", "#cdcd66"), ("Torr buskdominerad mark", "#ccd69e")]
    # The NMD 2023 PNG keeps its own classes: the north-west pixel is 4211, not a 2018 fold.
    nw = Image.open(out / nmd23["file"]).convert("RGB").getpixel((0, 0))
    assert "#%02x%02x%02x" % nw == "#ccd69e"
    for layer in (nmd18, nmd23):
        assert _sha(out / layer["file"]) == layer["sha256"]


def test_a_rerun_keeps_the_change_images_record(tmp_path: Path) -> None:
    """change_detection is scripts/showcase_fire_change.py's; this script must not drop it."""
    args = _inputs(tmp_path)
    (tmp_path / "out").mkdir()
    kept = {"produced_by": "scripts/showcase_fire_change.py",
            "files": {"dnbr_clean.png": {"sha256": "a" * 64}}}
    (tmp_path / "out/MANIFEST.json").write_text(json.dumps({"change_detection": kept, "nmd_2018": "stale"}))
    result = _run(args)
    assert result.returncode == 0, result.stderr
    manifest = json.loads((tmp_path / "out/MANIFEST.json").read_text())
    assert manifest["change_detection"] == kept and manifest["nmd_2018"] != "stale"


def test_a_year_that_differs_from_its_run_manifest_is_refused_before_writing(tmp_path: Path) -> None:
    result = _run(_inputs(tmp_path, tamper=True))
    assert result.returncode != 0 and "2024: classification.png differs from the run MANIFEST" in result.stderr
    assert not (tmp_path / "out").exists()


def test_an_nmd_2018_code_without_an_official_class_is_refused_before_writing(tmp_path: Path) -> None:
    result = _run(_inputs(tmp_path, nmd2018_code=7))  # listed in the style, but unnamed
    assert result.returncode != 0 and "codes without a class in nmd2018bas_ogeneraliserad_v1_1.qml: [7]" in result.stderr
    assert not (tmp_path / "out").exists()


def test_an_nmd_2023_code_outside_its_table_is_refused_before_writing(tmp_path: Path) -> None:
    result = _run(_inputs(tmp_path, nmd2023_code=999))
    assert result.returncode != 0 and "codes outside its legend: [999]" in result.stderr
    assert not (tmp_path / "out").exists()


# ── The published layers (docs/showcase/fire/) ──────────────────────────────

SHOWCASE = REPO / "docs/showcase/fire"
MANIFEST = SHOWCASE / "MANIFEST.json"


def _published() -> dict:
    return json.loads(MANIFEST.read_text())


def _layers(manifest: dict) -> list[dict]:
    """Every file the manifest publishes, each with its legend."""
    return [*manifest["tessera_r4"]["years"].values(), manifest["nmd_2018"], manifest["nmd_2023"]]


def test_published_files_match_their_manifest() -> None:
    for layer in _layers(_published()):
        assert _identity(SHOWCASE / layer["file"]) == {"sha256": layer["sha256"], "size": layer["size"]}, layer["file"]


def test_every_opaque_colour_in_a_published_layer_is_named_in_its_legend() -> None:
    for layer in _layers(_published()):
        rgba = np.asarray(Image.open(SHOWCASE / layer["file"]).convert("RGBA")).reshape(-1, 4)
        shown = {"#%02x%02x%02x" % tuple(c[:3]) for c in np.unique(rgba[rgba[:, 3] > 0], axis=0)}
        named = {entry["color"] for entry in layer["legend"]}
        assert shown == named, (layer["file"], sorted(shown ^ named))
        assert all(entry["name"] for entry in layer["legend"]), layer["file"]


def _official_nmd2018() -> dict[str, tuple[str, str]]:
    """Code → (name, colour) of the named entries of Naturvårdsverket's pinned NMD 2018 style."""
    import xml.etree.ElementTree as ET

    classes = {}
    for entry in ET.parse(NMD2018_QML).iter("paletteEntry"):
        code, _, name = entry.attrib["label"].partition(" ")
        if name.strip():
            classes[code] = (name.strip(), entry.attrib["color"].lower())
    return classes


def test_the_nmd_2018_legend_is_the_pinned_official_style() -> None:
    assert _sha(NMD2018_QML) == NMD2018_QML_SHA256
    official = _official_nmd2018()
    assert len(official) == 25  # the basskikt classes; the other 231 entries carry no name
    layer = _published()["nmd_2018"]
    assert layer["qml_sha256"] == NMD2018_QML_SHA256
    assert all(official[e["key"]] == (e["name"], e["color"]) for e in layer["legend"])
    # Only the classes present, in the style's order, each with its pixel count.
    assert [e["key"] for e in layer["legend"]] == [k for k in official if k in layer["codes"]]
    assert {e["key"]: e["pixels"] for e in layer["legend"]} == layer["codes"]


def test_nmd_2018_draws_barrblandskog_as_its_own_class() -> None:
    layer = _published()["nmd_2018"]
    entry = next(e for e in layer["legend"] if e["key"] == "113")
    assert (entry["name"], entry["color"]) == ("Barrblandskog utanför våtmark", "#4e7000")
    rgb = np.asarray(Image.open(SHOWCASE / layer["file"]).convert("RGB")).reshape(-1, 3)
    drawn = int((rgb == list(bytes.fromhex("4e7000"))).all(axis=1).sum())
    assert drawn == entry["pixels"] == layer["codes"]["113"] > 0


#: Counts and file sizes, which are no positions.
NOT_POSITIONS = {"size", "pixels", "valid_pixels", "changed_pixels", "high_severity_pixels"}


def _numbers(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if key not in NOT_POSITIONS:
                yield from _numbers(item)
    elif isinstance(value, list):
        for item in value:
            yield from _numbers(item)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        yield value


def test_the_manifest_names_no_nfi_plot_no_input_path_and_no_other_position() -> None:
    text = MANIFEST.read_text()
    assert not re.search(r"holdoutval_|nfi20\d\d_|nfi_validation|\bplot", text, re.I)
    assert "/Users/" not in text and str(Path.home()) not in text
    manifest = json.loads(text)
    # The only SWEREF 99 TM positions are the AOI's own bounds and transform.
    aoi = {*manifest["aoi"]["bounds_3006"], *manifest["aoi"]["transform"]}
    positions = {n for n in _numbers(manifest) if 200_000 <= n <= 1_000_000 or 6_100_000 <= n <= 7_700_000}
    assert positions <= aoi, sorted(positions - aoi)


# ── The fire tab (docs/js/tab-data.js, docs/index.html) ──────────────────────

NODE = shutil.which("node")
EVAL_TAB_DATA = ("const c = {}; require('vm').runInNewContext(require('fs').readFileSync("
                 "process.argv[1], 'utf8'), c); process.stdout.write(JSON.stringify("
                 "{fire: c.TAB_CONFIG.fire, legends: c.LEGENDS}));")


@pytest.fixture(scope="module")
def tab() -> dict:
    """TAB_CONFIG.fire and LEGENDS as the browser builds them."""
    if NODE is None:
        pytest.skip("Node.js evaluates docs/js/tab-data.js")
    done = subprocess.run([NODE, "-e", EVAL_TAB_DATA, str(REPO / "docs/js/tab-data.js")],
                          capture_output=True, text=True, timeout=60, check=True)
    return json.loads(done.stdout)


def _panel(tab: dict, panel_id: str) -> dict:
    return next(p for p in tab["fire"]["panels"] if p["id"] == panel_id)


def _legend(manifest_legend: list[dict]) -> list[dict]:
    return [{"color": entry["color"], "label": entry["name"]} for entry in manifest_legend]


def _shown_colours(path: Path) -> set[str]:
    rgba = np.asarray(Image.open(path).convert("RGBA")).reshape(-1, 4)
    return {"#%02x%02x%02x" % tuple(c[:3]) for c in np.unique(rgba[rgba[:, 3] > 0], axis=0)}


def test_the_year_selector_covers_2017_to_2025_with_manifest_files(tab: dict) -> None:
    years = _panel(tab, "f-lulc")["years"]
    published = _published()["tessera_r4"]["years"]
    assert sorted(years) == [str(y) for y in range(2017, 2026)] == sorted(published)
    for year, entry in years.items():
        record = published[year]
        assert entry["image"] == f"showcase/fire/{record['file']}"
        assert _sha(SHOWCASE / record["file"]) == record["sha256"], year
        assert entry.get("label", year) == record["label"], year
    assert years["2025"]["label"] == "2025 · växtfenologi från 2024"


def test_the_default_year_is_the_latest_with_its_own_phenology(tab: dict) -> None:
    published = _published()["tessera_r4"]["years"]
    own = [int(y) for y, record in published.items() if not record["vpp_year_substituted"]]
    assert _panel(tab, "f-lulc")["defaultYear"] == max(own) == 2024


def test_every_legend_on_the_tab_names_exactly_the_colours_of_its_image(tab: dict) -> None:
    manifest, legends, images = _published(), tab["legends"], tab["fire"]["images"]
    shown = [(entry["image"], legends[entry["legend"]], manifest["tessera_r4"]["years"][year]["legend"])
             for year, entry in _panel(tab, "f-lulc")["years"].items()]
    for panel_id, key in (("f-nmd", "nmd_2018"), ("f-nmd-2023", "nmd_2023")):
        shown.append((images[panel_id], legends[_panel(tab, panel_id)["legend"]], manifest[key]["legend"]))
        assert images[panel_id] == f"showcase/fire/{manifest[key]['file']}"
    for image, legend, recorded in shown:
        assert legend == _legend(recorded), image
        assert _shown_colours(REPO / "docs" / image) == {item["color"] for item in legend}, image


def _pct(fraction: float) -> str:
    return f"{100 * fraction:.1f}"


def test_the_tab_quotes_the_nmd_shares_of_the_manifest(tab: dict) -> None:
    manifest = _published()
    forest = {key: _pct(manifest[key]["level1"]["forest"]["fraction"]) for key in ("nmd_2018", "nmd_2023")}
    # "Temporärt ej skog" is 118 (fastmark) + 128 (våtmark) in both editions; a share of the area.
    temporary = {key: _pct((manifest[key]["codes"]["118"] + manifest[key]["codes"]["128"]) / manifest[key]["pixels"])
                 for key in ("nmd_2018", "nmd_2023")}
    cards = {card["title"]: card for card in tab["fire"]["summary"]}
    assert cards["NMD 2018 Marktäcke"]["value"] == f"{forest['nmd_2018']}% Skog"
    assert cards["NMD 2018 Marktäcke"]["detail"] == f"Före branden · {len(manifest['nmd_2018']['level1'])} klassgrupper"
    assert cards["NMD 2023 Marktäcke"]["value"] == f"{forest['nmd_2023']}% Skog"
    assert cards["NMD 2023 Marktäcke"]["detail"] == (
        f"Temporärt ej skog {temporary['nmd_2023']}% av ytan (2018: {temporary['nmd_2018']}%)")
    index = (REPO / "docs/index.html").read_text()
    description = re.search(r'id="tab-fire">(.*?)<div class="sub-tab-content" id="tab-grazing">', index, re.S).group(1)
    method = next(m["body"] for m in tab["fire"]["copy"]["methods"] if m["heading"] == "NDVI / NDWI / EVI / NMD")
    for text in (description, method):
        for value in (*forest.values(), *temporary.values()):
            assert value.replace(".", ",") + "%" in text, value
        # Every share quoted for NMD is one of the manifest's.
        quoted = set(re.findall(r"(\d+,\d)%", text))
        assert quoted <= {v.replace(".", ",") for v in (*forest.values(), *temporary.values())}, quoted


def test_the_fire_tab_names_no_nfi_plot_and_no_position(tab: dict) -> None:
    index = (REPO / "docs/index.html").read_text()
    description = re.search(r'id="tab-fire">(.*?)<div class="sub-tab-content" id="tab-grazing">', index, re.S).group(1)
    config = json.dumps(tab["fire"], ensure_ascii=False)
    for text in (config, description):
        assert not re.search(r"holdoutval_|nfi20\d\d_|\bnfi\b|provyt", text, re.I)
        assert not re.search(r"°|\b\d{2}\.\d{3,}\b|(?<!#)\b\d{6,7}\b", text)
