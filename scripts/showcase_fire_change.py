#!/usr/bin/env python3
"""The fire tab's change detection: its images, cards and NMD 2018 charts, from one run.

Change detection is the engine's ``ChangeDetectionAnalyzer``, re-run on the
fire run's cached Sentinel-2 bands (2018-07-24) against its cached baseline
with the run's own settings (``change_detection`` in its
analyzers_full.yaml). The baseline is copied to a temporary directory first,
so the analyzer never writes next to it. One run gives everything below, so
the tab's images, cards and charts agree:

- docs/showcase/fire/change_gradient.png and dnbr_clean.png, drawn with the
  engine's own exporters (``save_change_gradient_png``, ``save_dnbr_clean_png``)
  on the fire AOI's grid, as the engine draws them;
- the numbers the tab's cards quote: the changed share of the area, the
  number of change regions, and the area with high burn severity (dNBR at
  least 0.66, the analyzer's and the image's limit);
- the NMD charts, ``change`` and ``l2`` in docs/data/chart-data.json: the
  run cross-referenced with the land cover before the fire, NMD 2018
  basskikt in Naturvårdsverket's own classes and colours, the classes of the
  tab's NMD 2018 panel. The window is read from the national raster on the
  fire AOI (config/lclu/fire_karbole.json) and must be the window
  docs/showcase/fire/MANIFEST.json records for that panel; a code without a
  class in the pinned style is refused. The per-class numbers are
  ``imint.analyzers.nmd._change_cross_ref`` with each code as its own class:
  ``change`` is each class's changed share (%) and mean dNBR in the style's
  order, ``l2`` each class's share of the area (%), largest first.

docs/showcase/fire/MANIFEST.json gets ``change_detection`` (its other keys
are scripts/showcase_fire_years.py's and are kept): the two images by
sha256, the run and the card numbers. chart-data.json keeps its other keys
and gets ``_meta.fire_nmd_2018`` with the same run record and the per-class
counts. The run record names the inputs by size and sha256 (with file
names, except the baseline's, which spell out the area's coordinates) and
the sha256 of the arrays the images, cards and charts come from. No input
path is recorded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from imint.analyzers.change_detection import CHANGE_BANDS, ChangeDetectionAnalyzer  # noqa: E402
from imint.analyzers.nmd import NMD2018_LEGEND, NMDLegend, _change_cross_ref  # noqa: E402
from imint.exporters.export import save_change_gradient_png, save_dnbr_clean_png  # noqa: E402
from scripts.showcase_fire_years import (  # noqa: E402
    NMD2018_QML_SHA256, aoi_bbox, git_state, identity, nmd2018_classes, opaque_colours,
    read_nmd2018_window)

ROOT = Path(__file__).resolve().parents[1]
AOI = ROOT / "config/lclu/fire_karbole.json"
DOCS = ROOT / "docs"
CHART_DATA = Path("data/chart-data.json")
FIRE_DIR = Path("showcase/fire")
FIRE_MANIFEST = FIRE_DIR / "MANIFEST.json"
#: High burn severity: dNBR at least this (ChangeDetectionAnalyzer's dnbr_severity,
#: and the last class of save_dnbr_clean_png, drawn in HIGH_SEVERITY_COLOUR).
HIGH_SEVERITY = 0.66
HIGH_SEVERITY_COLOUR = "#d73027"
#: The images, the analyzer output each draws, and how.
IMAGES = {
    "change_gradient.png": ("change_diff", save_change_gradient_png,
                            "imint.exporters.export.save_change_gradient_png: the L2 change norm, "
                            "hot_r, scaled to its 98th percentile"),
    "dnbr_clean.png": ("dnbr", save_dnbr_clean_png,
                       "imint.exporters.export.save_dnbr_clean_png: dNBR in the seven USGS classes"),
}
#: The baseline's companions, named as ChangeDetectionAnalyzer derives them from it.
BASELINE_SUFFIXES = ("_bands.npy", "_scl.npy", "_geo.json")


def _rgba(colour: str, alpha: float = 0.85) -> str:
    red, green, blue = bytes.fromhex(colour[1:])
    return f"rgba({red},{green},{blue},{alpha})"


def load_run(run: Path, aoi: dict) -> dict:
    """The fire run's bands, date, coords, transform and change-detection settings."""
    (meta_path,) = sorted((run / "bands").glob("*_bands_meta.json"))
    meta = json.loads(meta_path.read_text())
    geo = meta["geo"]
    if geo["crs"] != aoi["crs"] or geo["shape"] != aoi["shape"] or geo["transform"] != aoi["transform"]:
        raise ValueError(f"fire run grid {geo['crs']} {geo['shape']} {geo['transform']} "
                         f"is not the fire AOI {aoi}")
    files = {band: run / "bands" / f"{meta['date']}_{band}.npy" for band in CHANGE_BANDS}
    bands = {band: np.load(path) for band, path in files.items()}
    for band, array in bands.items():
        if array.shape != tuple(aoi["shape"]):
            raise ValueError(f"{band}: shape {array.shape} is not the AOI's {aoi['shape']}")
    settings_path = run / "analyzers_full.yaml"
    settings = {k: v for k, v in yaml.safe_load(settings_path.read_text())["change_detection"].items()
                if k != "enabled"}
    return {
        "date": meta["date"], "coords": meta["coords"], "transform": geo["transform"],
        "bands": bands, "settings": settings,
        "inputs": {"bands_meta": {"file": meta_path.name, **identity(meta_path)},
                   "settings": {"file": settings_path.name, **identity(settings_path)},
                   "bands": {band: {"file": path.name, **identity(path)} for band, path in files.items()}},
    }


def detect_change(run: dict, baseline: Path):
    """Run ChangeDetectionAnalyzer on a temporary copy of the baseline.

    Returns:
        ``(result, record)``: the analyzer's AnalysisResult (change_mask,
        dnbr), and the baseline's identity, the settings and the result's
        summary.
    """
    if not baseline.name.endswith(BASELINE_SUFFIXES[0]):
        raise ValueError(f"baseline must be the *{BASELINE_SUFFIXES[0]} file, got {baseline.name}")
    stem = baseline.name[: -len(BASELINE_SUFFIXES[0])]
    sources = {suffix: baseline.with_name(stem + suffix) for suffix in BASELINE_SUFFIXES}
    # By role only: the baseline's file names spell out the area's coordinates.
    baseline_ids = {suffix: identity(path) for suffix, path in sources.items()}
    bands = run["bands"]
    rgb = np.stack([bands["B04"], bands["B03"], bands["B02"]], axis=-1)  # only its shape is used
    with tempfile.TemporaryDirectory() as tmp:
        copies = Path(tmp) / "baselines"
        copies.mkdir()
        for suffix, path in sources.items():
            shutil.copyfile(path, copies / path.name)
            if identity(copies / path.name) != baseline_ids[suffix]:
                raise RuntimeError(f"{path.name}: copy differs from its source")
        analyzer = ChangeDetectionAnalyzer(config={
            **run["settings"], "baseline_path": str(copies / sources[BASELINE_SUFFIXES[0]].name)})
        result = analyzer.run(rgb, bands=bands, date=run["date"], coords=run["coords"],
                              output_dir=str(Path(tmp) / "run"),
                              geo=SimpleNamespace(transform=run["transform"]))
    if not result.success:
        raise RuntimeError(f"change detection failed: {result.error}")
    if not result.metadata.get("multispectral") or "dnbr" not in result.outputs:
        raise RuntimeError("change detection did not compare the multispectral baseline")
    meta = result.metadata
    return result, {
        "analyzer": "imint.analyzers.change_detection.ChangeDetectionAnalyzer",
        "settings": run["settings"],
        "date": run["date"],
        "baseline": baseline_ids,
        "inputs": run["inputs"],
        "change_fraction": round(result.outputs["change_fraction"], 4),
        "n_regions": result.outputs["n_regions"],
        **{key: meta[key] for key in ("bands_used", "valid_pixels", "cloud_masked_pixels",
                                      "dnbr_mean", "dnbr_severity") if key in meta},
        **({"grid_alignment": meta["grid_alignment"]} if "grid_alignment" in meta else {}),
        "outputs": {key: {"dtype": str(result.outputs[key].dtype),
                          "sha256": hashlib.sha256(np.ascontiguousarray(result.outputs[key]).tobytes()).hexdigest()}
                    for key in ("change_mask", "change_diff", "dnbr")},
    }


def card_numbers(result, record: dict, aoi: dict) -> dict:
    """What the tab's change and dNBR cards quote, counted on the run's own arrays.

    The analyzer counts both against the pixels its cloud mask leaves, and
    it does not return that mask; with no cloud the counts are exact over
    the whole AOI, so a cloudy run is refused.
    """
    if record["cloud_masked_pixels"]:
        raise ValueError(f"{record['cloud_masked_pixels']} pixels are cloud-masked; the cards need the mask")
    mask, dnbr = result.outputs["change_mask"], result.outputs["dnbr"]
    if mask.shape != tuple(aoi["shape"]) or dnbr.shape != tuple(aoi["shape"]):
        raise ValueError(f"change outputs {mask.shape} {dnbr.shape} are not on the AOI grid {aoi['shape']}")
    valid = record["valid_pixels"]
    changed, high = int(mask.sum()), int((dnbr >= HIGH_SEVERITY).sum())
    if round(changed / valid, 4) != record["change_fraction"]:
        raise RuntimeError("the change mask disagrees with the analyzer's change fraction")
    pixel_area = abs(aoi["transform"][0] * aoi["transform"][4])
    return {"valid_pixels": valid, "changed_pixels": changed,
            "change_fraction": record["change_fraction"], "n_regions": record["n_regions"],
            "high_severity_min_dnbr": HIGH_SEVERITY, "high_severity_pixels": high,
            "high_severity_fraction": round(high / valid, 4), "pixel_area_m2": pixel_area,
            "high_severity_km2": round(high * pixel_area / 1e6, 2)}


def draw_images(result, tmp: Path, aoi: dict, cards: dict) -> dict:
    """Draw both images into ``tmp`` with the engine's exporters; check grid and high-severity count.

    Returns:
        file name → its record (sha256, size, the output it draws, how).
    """
    height, width = aoi["shape"]
    drawn = {}
    for name, (key, save, drawing) in IMAGES.items():
        path = tmp / name
        save(result.outputs[key], str(path))
        with Image.open(path) as image:
            if image.size != (width, height) or image.mode != "RGB":
                raise RuntimeError(f"{name}: {image.size} {image.mode} is not an RGB image "
                                   f"on the AOI grid {width}x{height}")
            rgb = np.asarray(image)
        record = {"file": name, **identity(path), "source": key, "drawing": drawing}
        if name == "dnbr_clean.png":
            high = int((rgb == list(bytes.fromhex(HIGH_SEVERITY_COLOUR[1:]))).all(axis=-1).sum())
            if high != cards["high_severity_pixels"]:
                raise RuntimeError(f"{name}: {high} high-severity pixels, the cards say "
                                   f"{cards['high_severity_pixels']}")
            record["colours"] = sorted(opaque_colours(rgb))
        drawn[name] = record
    return drawn


def publish_images(tmp: Path, out_dir: Path, drawn: dict) -> None:
    """Copy the checked images into the tab's folder, byte for byte."""
    for name, record in drawn.items():
        shutil.copyfile(tmp / name, out_dir / name)
        if identity(out_dir / name) != {k: record[k] for k in ("sha256", "size")}:
            raise RuntimeError(f"{name}: copy differs from the drawn image")


def plan_nmd2018(raster: Path, aoi: dict, fire_manifest: dict) -> tuple[np.ndarray, dict]:
    """The NMD 2018 window of the fire tab's NMD 2018 panel, and its record."""
    raw, _transform = read_nmd2018_window(raster, aoi_bbox(aoi))
    window_sha256 = hashlib.sha256(np.ascontiguousarray(raw).tobytes()).hexdigest()
    panel = fire_manifest["nmd_2018"]
    if window_sha256 != panel["window"]["sha256"]:
        raise ValueError("the NMD 2018 window is not the one the fire tab's NMD 2018 panel shows "
                         f"({FIRE_MANIFEST})")
    if panel["qml_sha256"] != NMD2018_QML_SHA256:
        raise ValueError(f"the fire tab's NMD 2018 panel uses another style ({panel['qml_sha256']})")
    raster_id = {"file": raster.name, **identity(raster)}
    if raster_id != panel["raster"]:
        raise ValueError(f"{raster.name} is not the raster of the fire tab's NMD 2018 panel")
    return raw, {"product": panel["product"], "raster": raster_id,
                 "window": {"dtype": str(raw.dtype), "sha256": window_sha256},
                 "qml_sha256": NMD2018_QML_SHA256, "pixels": int(raw.size)}


def cross_reference(raw: np.ndarray, change) -> list[dict]:
    """Per NMD 2018 class present, in the style's order: pixels, changed pixels, mean dNBR."""
    classes = nmd2018_classes()
    unknown = sorted(set(np.unique(raw).tolist()) - set(classes))
    if unknown:
        raise ValueError(f"NMD 2018 window holds codes without a class in the pinned style: {unknown}")
    own_classes = NMDLegend(product=2018, level1=NMD2018_LEGEND.level1,
                            level2={str(code): frozenset({code}) for code in classes},
                            unmapped_key=NMD2018_LEGEND.unmapped_key)
    per_class = _change_cross_ref(raw, change, own_classes)
    if not per_class:
        raise RuntimeError("the change mask does not lie on the NMD 2018 window")
    return [{"code": code, "name": name, "color": colour,
             "pixels": per_class[str(code)]["total_pixels"],
             "changed_pixels": per_class[str(code)]["changed_pixels"],
             "mean_dnbr": per_class[str(code)]["mean_dnbr"]}
            for code, (name, colour) in classes.items() if str(code) in per_class]


def charts(rows: list[dict], total: int) -> dict:
    by_share = sorted(rows, key=lambda row: -row["pixels"])  # stable: ties keep the style's order
    return {
        "change": {
            "labels": [row["name"] for row in rows],
            "fractions": [round(100 * row["changed_pixels"] / row["pixels"], 1) for row in rows],
            "dnbr": [row["mean_dnbr"] for row in rows],
            "colors": [_rgba(row["color"]) for row in rows],
            "borders": [row["color"] for row in rows],
        },
        "l2": {
            "labels": [row["name"] for row in by_share],
            "fractions": [round(100 * row["pixels"] / total, 2) for row in by_share],
            "colors": [_rgba(row["color"]) for row in by_share],
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fire-run", type=Path, required=True,
                    help="the fire analysis run (bands/<date>_<band>.npy, bands/<date>_bands_meta.json, "
                         "analyzers_full.yaml)")
    ap.add_argument("--baseline", type=Path, required=True,
                    help="the run's baseline <area>_bands.npy, with <area>_scl.npy and <area>_geo.json beside it")
    ap.add_argument("--nmd2018-raster", type=Path, required=True,
                    help="nmd2018bas_ogeneraliserad_v1_1.tif")
    ap.add_argument("--aoi", type=Path, default=AOI, help="the fire AOI (config/lclu/fire_karbole.json)")
    ap.add_argument("--docs", type=Path, default=DOCS, help="the showcase root (docs/)")
    args = ap.parse_args()

    sha, dirty = git_state(ROOT)  # before any output exists in the tree
    produced = {"produced_by": "scripts/showcase_fire_change.py",
                "produced_at": datetime.now(timezone.utc).isoformat(), "git_sha": sha, "git_dirty": dirty}
    aoi = json.loads(args.aoi.read_text())["aoi"]
    manifest_path = args.docs / FIRE_MANIFEST
    fire_manifest = json.loads(manifest_path.read_text())
    raw, nmd_record = plan_nmd2018(args.nmd2018_raster, aoi, fire_manifest)
    run = load_run(args.fire_run, aoi)
    change, change_record = detect_change(run, args.baseline)
    cards = card_numbers(change, change_record, aoi)
    rows = cross_reference(raw, change)
    built = charts(rows, raw.size)

    chart_path = args.docs / CHART_DATA
    data = json.loads(chart_path.read_text())
    missing = sorted(set(built) - set(data))
    if missing:
        raise ValueError(f"{chart_path.name} has no {missing} to replace")
    data.update(built)
    data.setdefault("_meta", {})["fire_nmd_2018"] = {
        "keys": sorted(built), **produced,
        "aoi": {key: aoi[key] for key in ("crs", "bounds_3006", "shape", "transform")},
        "nmd_2018": nmd_record,
        "change_detection": change_record,
        "classes": rows,
    }

    with tempfile.TemporaryDirectory() as tmp:
        written = draw_images(change, Path(tmp), aoi, cards)
        publish_images(Path(tmp), args.docs / FIRE_DIR, written)
    fire_manifest["change_detection"] = {
        "description": ("Change detection and dNBR of the fire run, re-run on its cached bands and "
                        "baseline. The same run gives the tab's change and dNBR cards (cards) and "
                        "its NMD 2018 charts (data/chart-data.json, _meta.fire_nmd_2018)."),
        **produced,
        "run": change_record,
        "cards": cards,
        "files": written,
    }
    manifest_path.write_text(json.dumps(fire_manifest, indent=2, ensure_ascii=False) + "\n")
    chart_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"cards": cards, "files": {name: f["sha256"] for name, f in written.items()},
                      "classes": [[row["code"], row["pixels"], row["changed_pixels"], row["mean_dnbr"]]
                                  for row in rows]}))


if __name__ == "__main__":
    main()
