"""The fire tab's change and dNBR images, cards and NMD 2018 charts (scripts/showcase_fire_change.py)."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
pytest.importorskip("yaml")
from rasterio.transform import Affine  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts/showcase_fire_change.py"
NMD2018_QML_SHA256 = "8faa67351c71a641a7ee2f4e4d868c076e44e1810b9dfeec99241e3769752dfd"

WEST, NORTH, HEIGHT, WIDTH = 521870, 6871140, 24, 30
AOI = {"crs": "EPSG:3006", "bounds_3006": [WEST, NORTH - 10 * HEIGHT, WEST + 10 * WIDTH, NORTH],
       "shape": [HEIGHT, WIDTH], "transform": [10.0, 0.0, float(WEST), 0.0, -10.0, float(NORTH)]}
DATE = "2018-07-24"
BANDS = ["B02", "B03", "B04", "B08", "B11", "B12"]
AREA = "15.4_61.9_15.5_62.0"  # the baseline's file stem spells out coordinates
# NMD 2018: tallskog on the west half, temporärt ej skog on the east half, a lake row at the bottom.
BURNT = (slice(4, 12), slice(18, 28))  # a changed block inside the temporärt ej skog half
B08, B12 = BANDS.index("B08"), BANDS.index("B12")
UNBURNED, HIGH = "#d9ef8b", "#d73027"  # dNBR classes of save_dnbr_clean_png


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _codes() -> np.ndarray:
    codes = np.full((HEIGHT, WIDTH), 111, np.uint8)
    codes[:, WIDTH // 2:] = 118
    codes[-2:, :] = 61
    return codes


def _inputs(tmp_path: Path, *, window_sha256: str | None = None, extra_code: int | None = None) -> list[str]:
    rng = np.random.default_rng(0)
    current = rng.uniform(0.02, 0.3, (HEIGHT, WIDTH, len(BANDS))).astype(np.float32)
    baseline = current.copy()
    # Burnt: NIR falls and SWIR2 rises, so dNBR = 0.8 - (-0.56) is high severity. B04, the band
    # the coregistration matches on, is untouched, so the baseline is not shifted.
    baseline[(*BURNT, B08)], baseline[(*BURNT, B12)] = 0.45, 0.05
    current[(*BURNT, B08)], current[(*BURNT, B12)] = 0.1, 0.35
    run = tmp_path / "run"
    (run / "bands").mkdir(parents=True)
    for i, band in enumerate(BANDS):
        np.save(run / "bands" / f"{DATE}_{band}.npy", current[..., i])
    (run / "bands" / f"{DATE}_bands_meta.json").write_text(json.dumps({
        "date": DATE, "coords": {"west": 15.4, "south": 61.9, "east": 15.5, "north": 62.0},
        "band_names": BANDS, "shape": [HEIGHT, WIDTH],
        "geo": {"crs": "EPSG:3006", "shape": [HEIGHT, WIDTH], "transform": AOI["transform"]}}))
    (run / "analyzers_full.yaml").write_text(
        "change_detection:\n  enabled: true\n  min_region_pixels: 5\n  threshold: 0.15\n")
    base = tmp_path / "baselines"
    base.mkdir()
    np.save(base / f"{AREA}_bands.npy", baseline)
    np.save(base / f"{AREA}_scl.npy", np.full((HEIGHT, WIDTH), 4, np.uint8))
    (base / f"{AREA}_geo.json").write_text(json.dumps({"transform": AOI["transform"], "crs": "EPSG:3006",
                                                       "shape": [HEIGHT, WIDTH]}))
    # The national raster: the AOI with a 5 px margin of open wetland.
    codes = _codes()
    if extra_code is not None:
        codes[0, 0] = extra_code
    full = np.full((HEIGHT + 10, WIDTH + 10), 2, np.uint8)
    full[5:-5, 5:-5] = codes
    raster = tmp_path / "nmd2018.tif"
    with rasterio.open(raster, "w", driver="GTiff", width=WIDTH + 10, height=HEIGHT + 10, count=1,
                       dtype="uint8", crs="EPSG:3006",
                       transform=Affine(10, 0, WEST - 50, 0, -10, NORTH + 50)) as dst:
        dst.write(full, 1)
    docs = tmp_path / "docs"
    (docs / "showcase/fire").mkdir(parents=True)
    (docs / "data").mkdir()
    (docs / "showcase/fire/MANIFEST.json").write_text(json.dumps({"nmd_2018": {
        "product": "NMD 2018 basskikt, ogeneraliserad, v1.1",
        "raster": {"file": raster.name, "sha256": _sha(raster), "size": raster.stat().st_size},
        "window": {"dtype": "uint8",
                   "sha256": window_sha256 or hashlib.sha256(np.ascontiguousarray(codes).tobytes()).hexdigest()},
        "qml_sha256": NMD2018_QML_SHA256}}))
    (docs / "data/chart-data.json").write_text(json.dumps({
        "change": {"labels": ["Tallskog"]}, "other": {"labels": ["kept"]},
        "grazing": {"nmd_within_lpis": {"labels": ["kept"]}}, "l2": {"labels": ["Tallskog"]}}))
    aoi = tmp_path / "aoi.json"
    aoi.write_text(json.dumps({"aoi": AOI}))
    return ["--fire-run", str(run), "--baseline", str(base / f"{AREA}_bands.npy"),
            "--nmd2018-raster", str(raster), "--aoi", str(aoi), "--docs", str(docs)]


def _run(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, cwd=REPO)


def test_the_charts_cross_reference_change_with_the_own_nmd_2018_classes(tmp_path: Path) -> None:
    args = _inputs(tmp_path)
    baseline_before = {p.name: _sha(p) for p in sorted((tmp_path / "baselines").iterdir())}
    result = _run(args)
    assert result.returncode == 0, result.stderr
    # The analyzer never wrote next to the baseline.
    assert {p.name: _sha(p) for p in sorted((tmp_path / "baselines").iterdir())} == baseline_before
    text = (tmp_path / "docs/data/chart-data.json").read_text()
    assert str(tmp_path) not in text and AREA not in text
    data = json.loads(text)
    # In the style's order (61 before 111 before 118), with the style's names and colours.
    assert data["change"]["labels"] == ["Sjö och vattendrag", "Tallskog utanför våtmark",
                                        "Temporärt ej skog utanför våtmark"]
    assert data["change"]["borders"] == ["#6699cd", "#6e8c05", "#cdcd66"]
    # The analyzer's morphological opening (a cross) takes the changed block's four corners.
    changed = (BURNT[0].stop - BURNT[0].start) * (BURNT[1].stop - BURNT[1].start) - 4
    temporary = (HEIGHT - 2) * (WIDTH - WIDTH // 2)
    assert data["change"]["fractions"] == [0.0, 0.0, round(100 * changed / temporary, 1)]
    # The share chart is the largest class first.
    assert data["l2"]["labels"] == ["Tallskog utanför våtmark", "Temporärt ej skog utanför våtmark",
                                    "Sjö och vattendrag"]
    assert data["l2"]["fractions"] == [round(100 * (HEIGHT - 2) * 15 / (HEIGHT * WIDTH), 2)] * 2 + [
        round(100 * 2 * WIDTH / (HEIGHT * WIDTH), 2)]
    # The other charts are kept; the run records the counts the charts come from.
    assert data["other"] == {"labels": ["kept"]} and data["grazing"] == {"nmd_within_lpis": {"labels": ["kept"]}}
    meta = data["_meta"]["fire_nmd_2018"]
    assert meta["keys"] == ["change", "l2"]
    assert [(c["code"], c["pixels"], c["changed_pixels"]) for c in meta["classes"]] == [
        (61, 2 * WIDTH, 0), (111, (HEIGHT - 2) * 15, 0), (118, temporary, changed)]
    assert meta["change_detection"]["settings"] == {"min_region_pixels": 5, "threshold": 0.15}
    assert set(meta["change_detection"]["baseline"]) == {"_bands.npy", "_scl.npy", "_geo.json"}


def test_one_run_draws_the_images_and_gives_the_cards_and_charts(tmp_path: Path) -> None:
    from PIL import Image

    result = _run(_inputs(tmp_path))
    assert result.returncode == 0, result.stderr
    fire = tmp_path / "docs/showcase/fire"
    manifest = json.loads((fire / "MANIFEST.json").read_text())
    assert "nmd_2018" in manifest  # showcase_fire_years.py's records are kept
    record = manifest["change_detection"]
    assert str(tmp_path) not in json.dumps(record) and AREA not in json.dumps(record)
    meta = json.loads((tmp_path / "docs/data/chart-data.json").read_text())["_meta"]["fire_nmd_2018"]
    assert record["run"] == meta["change_detection"]
    assert {k: record[k] for k in ("produced_by", "produced_at", "git_sha")} == {
        k: meta[k] for k in ("produced_by", "produced_at", "git_sha")}
    burnt = (BURNT[0].stop - BURNT[0].start) * (BURNT[1].stop - BURNT[1].start)
    assert record["cards"] == {
        "valid_pixels": HEIGHT * WIDTH, "changed_pixels": burnt - 4, "change_fraction": round((burnt - 4) / 720, 4),
        "n_regions": 1, "high_severity_min_dnbr": 0.66, "high_severity_pixels": burnt,
        "high_severity_fraction": round(burnt / 720, 4), "pixel_area_m2": 100.0,
        "high_severity_km2": round(burnt * 100 / 1e6, 2)}
    for name, entry in record["files"].items():
        path = fire / name
        assert {"sha256": _sha(path), "size": path.stat().st_size} == {k: entry[k] for k in ("sha256", "size")}
        assert Image.open(path).size == (WIDTH, HEIGHT)
    dnbr = np.asarray(Image.open(fire / "dnbr_clean.png").convert("RGB"))
    assert record["files"]["dnbr_clean.png"]["colours"] == [HIGH, UNBURNED]
    assert "#%02x%02x%02x" % tuple(dnbr[BURNT[0].start, BURNT[1].start]) == HIGH
    assert "#%02x%02x%02x" % tuple(dnbr[0, 0]) == UNBURNED


def test_a_window_other_than_the_fire_panels_is_refused_before_writing(tmp_path: Path) -> None:
    args = _inputs(tmp_path, window_sha256="0" * 64)
    before = (tmp_path / "docs/data/chart-data.json").read_text()
    result = _run(args)
    assert result.returncode != 0 and "is not the one the fire tab's NMD 2018 panel shows" in result.stderr
    assert (tmp_path / "docs/data/chart-data.json").read_text() == before


def test_a_code_without_an_official_class_is_refused_before_writing(tmp_path: Path) -> None:
    args = _inputs(tmp_path, extra_code=7)  # listed in the style, but unnamed
    before = (tmp_path / "docs/data/chart-data.json").read_text()
    result = _run(args)
    assert result.returncode != 0 and "codes without a class in the pinned style: [7]" in result.stderr
    assert (tmp_path / "docs/data/chart-data.json").read_text() == before


# ── The published charts (docs/data/chart-data.json) ────────────────────────

import re  # noqa: E402

CHART_DATA = REPO / "docs/data/chart-data.json"
FIRE_MANIFEST = REPO / "docs/showcase/fire/MANIFEST.json"


def _published() -> tuple[dict, dict]:
    data = json.loads(CHART_DATA.read_text())
    return data, data["_meta"]["fire_nmd_2018"]


def test_the_charts_are_built_from_the_recorded_counts() -> None:
    sys.path.insert(0, str(REPO))
    from scripts.showcase_fire_change import charts

    data, meta = _published()
    assert meta["keys"] == ["change", "l2"]
    built = charts(meta["classes"], meta["nmd_2018"]["pixels"])
    assert {key: data[key] for key in meta["keys"]} == built
    assert sum(c["pixels"] for c in meta["classes"]) == meta["nmd_2018"]["pixels"] == 559 * 267
    # Every pixel is in a class, so the changed pixels add up to the analyzer's change fraction.
    changed = sum(c["changed_pixels"] for c in meta["classes"])
    assert round(changed / meta["nmd_2018"]["pixels"], 4) == meta["change_detection"]["change_fraction"]


def test_the_classes_are_the_fire_tabs_nmd_2018_panel() -> None:
    """Same window, raster and style as the panel; the classes, names, colours and counts of its legend."""
    _, meta = _published()
    panel = json.loads(FIRE_MANIFEST.read_text())["nmd_2018"]
    assert meta["nmd_2018"]["window"] == panel["window"]
    assert meta["nmd_2018"]["raster"] == panel["raster"]
    assert meta["nmd_2018"]["qml_sha256"] == panel["qml_sha256"] == NMD2018_QML_SHA256
    assert [(str(c["code"]), c["name"], c["color"], c["pixels"]) for c in meta["classes"]] == [
        (e["key"], e["name"], e["color"], e["pixels"]) for e in panel["legend"]]


def test_the_run_names_no_input_path_and_no_other_position() -> None:
    _, meta = _published()
    text = json.dumps({k: v for k, v in meta.items() if k != "produced_at"}, ensure_ascii=False)
    assert "/Users/" not in text and str(Path.home()) not in text and "/tmp" not in text
    assert not re.search(r"°|\b\d{2}\.\d{3,}\b|holdoutval_|nfi20\d\d_|\bplot", text, re.I)

    def numbers(value):
        """Every number but pixel counts and file sizes, which are no positions."""
        if isinstance(value, dict):
            for key, item in value.items():
                if key not in ("pixels", "size", "changed_pixels", "valid_pixels"):
                    yield from numbers(item)
        elif isinstance(value, list):
            for item in value:
                yield from numbers(item)
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            yield value

    aoi = {*meta["aoi"]["bounds_3006"], *meta["aoi"]["transform"]}
    positions = {n for n in numbers(meta) if 200_000 <= n <= 1_000_000 or 6_100_000 <= n <= 7_700_000}
    assert positions <= aoi, sorted(positions - aoi)


def test_the_fire_tab_titles_its_charts_as_nmd_2018() -> None:
    index = (REPO / "docs/index.html").read_text()
    section = re.search(r'id="tab-fire">(.*?)<div class="tab-description">', index, re.S).group(1)
    titles = re.findall(r"<h[23]>([^<]+)</h[23]>", section)
    assert titles[0] == "Korsreferens mot NMD 2018 — marktäcket före branden"
    assert all("NMD 2018" in title for title in titles), titles
    assert "chartSectionTitle: 'Korsreferens mot NMD 2018 — marktäcket före branden'" in (
        REPO / "docs/js/tab-data.js").read_text()


# ── The published change images and cards (docs/showcase/fire/, docs/js/tab-data.js) ──

SHOWCASE = REPO / "docs/showcase/fire"


def _change_record() -> dict:
    return json.loads(FIRE_MANIFEST.read_text())["change_detection"]


def test_the_images_cards_and_charts_come_from_one_run() -> None:
    record, (_, meta) = _change_record(), _published()
    assert record["produced_by"] == meta["produced_by"] == "scripts/showcase_fire_change.py"
    assert {k: record[k] for k in ("produced_at", "git_sha", "git_dirty")} == {
        k: meta[k] for k in ("produced_at", "git_sha", "git_dirty")}
    assert record["run"] == meta["change_detection"]
    run, cards = record["run"], record["cards"]
    assert (cards["change_fraction"], cards["n_regions"]) == (run["change_fraction"], run["n_regions"])
    assert cards["high_severity_fraction"] == run["dnbr_severity"]["high_severity"]
    assert cards["changed_pixels"] == sum(c["changed_pixels"] for c in meta["classes"])
    assert cards["valid_pixels"] == run["valid_pixels"] == meta["nmd_2018"]["pixels"]
    assert run["cloud_masked_pixels"] == 0


def test_the_images_match_the_manifest_and_sit_on_the_aoi_grid() -> None:
    from PIL import Image

    record = _change_record()
    height, width = json.loads(FIRE_MANIFEST.read_text())["aoi"]["shape"]
    assert sorted(record["files"]) == ["change_gradient.png", "dnbr_clean.png"]
    for name, entry in record["files"].items():
        path = SHOWCASE / name
        assert {"sha256": _sha(path), "size": path.stat().st_size} == {k: entry[k] for k in ("sha256", "size")}
        assert Image.open(path).size == (width, height) and Image.open(path).mode == "RGB", name


def _colours(path: Path) -> set[str]:
    from PIL import Image

    rgb = np.asarray(Image.open(path).convert("RGB")).reshape(-1, 3)
    return {"#%02x%02x%02x" % tuple(c) for c in np.unique(rgb, axis=0)}


def test_the_images_keep_the_engines_palettes() -> None:
    """dnbr_clean.png in the USGS classes the tab's legend names; change_gradient.png in hot_r."""
    import matplotlib

    record = _change_record()
    tab_data = (REPO / "docs/js/tab-data.js").read_text()
    legend = re.search(r"    dnbr: \[(.*?)\]", tab_data, re.S).group(1)
    usgs = {c.lower() for c in re.findall(r"color:'(#[0-9A-Fa-f]{6})'", legend)}
    assert len(usgs) == 7
    shown = _colours(SHOWCASE / "dnbr_clean.png")
    assert shown <= usgs and sorted(shown) == record["files"]["dnbr_clean.png"]["colours"]
    from PIL import Image

    rgb = np.asarray(Image.open(SHOWCASE / "dnbr_clean.png").convert("RGB"))
    high = int((rgb == [0xD7, 0x30, 0x27]).all(axis=-1).sum())
    assert high == record["cards"]["high_severity_pixels"]
    hot_r = (matplotlib.colormaps["hot_r"](np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)
    assert _colours(SHOWCASE / "change_gradient.png") <= {"#%02x%02x%02x" % tuple(c) for c in hot_r}


def test_the_record_names_no_input_path_and_no_coordinate() -> None:
    record = {k: v for k, v in _change_record().items() if k != "produced_at"}
    text = json.dumps(record, ensure_ascii=False)
    assert "/Users/" not in text and str(Path.home()) not in text and "/tmp" not in text
    assert not re.search(r"°|\b\d{2}\.\d{3,}\b|holdoutval_|nfi20\d\d_|\bplot", text, re.I)


def test_the_fire_cards_quote_the_run() -> None:
    import shutil

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js evaluates docs/js/tab-data.js")
    script = ("const c = {}; require('vm').runInNewContext(require('fs').readFileSync(process.argv[1], "
              "'utf8'), c); process.stdout.write(JSON.stringify(c.TAB_CONFIG.fire.summary));")
    done = subprocess.run([node, "-e", script, str(REPO / "docs/js/tab-data.js")],
                          capture_output=True, text=True, check=True)
    cards = {card["title"]: card for card in json.loads(done.stdout)}
    numbers = _change_record()["cards"]
    assert cards["Förändringsdetektering"] == {"title": "Förändringsdetektering",
                                               "value": f"{100 * numbers['change_fraction']:.1f}%",
                                               "detail": f"{numbers['n_regions']} regioner"}
    assert cards["dNBR Hög svårighetsgrad"] == {"title": "dNBR Hög svårighetsgrad",
                                                "value": f"{numbers['high_severity_km2']:.1f} km²",
                                                "detail": f"{100 * numbers['high_severity_fraction']:.1f}% av området"}
    assert numbers["high_severity_km2"] == round(
        numbers["high_severity_pixels"] * numbers["pixel_area_m2"] / 1e6, 2)
