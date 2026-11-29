"""NMD label callers build real labels, or fail loudly.

``nmd_raster_to_lulc`` lost its ``num_classes`` argument when the 10- and
12-class schemas were retired (1aa8b04). Callers that still passed it raised
``TypeError``; the S2 executor and ``submit_s2_jobs --local`` swallowed it and
saved tiles with all-zero labels. These tests drive the real label paths with
a synthetic NMD raster.
"""
from __future__ import annotations

import ast
import inspect
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from imint.fetch import FetchError, NMDFetchResult
from imint.schema.class_schema import nmd_raster_to_lulc

REPO = Path(__file__).resolve().parents[1]

# Raw NMD 2018 codes and their 19-class sequential indices (LULC_CLASS_NAMES_19).
RAW_NMD = np.array([[111, 112, 113, 114],
                    [61, 62, 3, 0]], dtype=np.uint8)
EXPECTED_LABELS = np.array([[1, 2, 3, 4],
                            [18, 19, 12, 0]], dtype=np.uint8)
SHAPE = RAW_NMD.shape

TILE_ENV = {
    "EASTING": "500000", "NORTHING": "6500000",
    "WEST_WGS84": "16.0", "SOUTH_WGS84": "58.4",
    "EAST_WGS84": "16.05", "NORTH_WGS84": "58.45",
}
TILE_NAME = "tile_500000_6500000.npz"


def _nmd_returning(raster, calls):
    def fake(coords, **kwargs):
        calls.append(kwargs)
        return NMDFetchResult(nmd_raster=raster.copy())
    return fake


def _nmd_raising(calls):
    def fake(coords, **kwargs):
        calls.append(kwargs)
        raise FetchError("NMD service unavailable")
    return fake


def _s2_tile(**_kwargs):
    return {
        "spectral": np.full((24,) + SHAPE, 0.03, dtype=np.float32),
        "temporal_mask": np.array([1, 1, 1, 1], dtype=np.int32),
    }


# ── executors/s2_seasonal_fetch.py ──────────────────────────────────────

@pytest.fixture
def s2_executor(monkeypatch, tmp_path):
    import executors.s2_seasonal_fetch as mod

    for key, value in TILE_ENV.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("TILES_DIR", str(tmp_path))
    monkeypatch.setattr(mod, "fetch_s2_seasonal_tile", _s2_tile)
    return mod


def test_s2_executor_saves_real_nmd_labels(s2_executor, monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(s2_executor, "fetch_nmd_data", _nmd_returning(RAW_NMD, calls))

    s2_executor.S2SeasonalFetchExecutor().execute()

    with np.load(tmp_path / TILE_NAME) as tile:
        np.testing.assert_array_equal(tile["label"], EXPECTED_LABELS)
    assert calls == [{"target_shape": SHAPE, "product": 2018}]


def test_s2_executor_nmd_failure_saves_no_tile(s2_executor, monkeypatch, tmp_path):
    monkeypatch.setattr(s2_executor, "fetch_nmd_data", _nmd_raising([]))

    with pytest.raises(FetchError, match="NMD service unavailable"):
        s2_executor.S2SeasonalFetchExecutor().execute()

    assert list(tmp_path.iterdir()) == []


# ── executors/seasonal_fetch.py ─────────────────────────────────────────

def test_seasonal_executor_saves_real_nmd_labels(monkeypatch, tmp_path):
    import executors.seasonal_fetch as mod

    for key, value in TILE_ENV.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("TILES_DIR", str(tmp_path))
    monkeypatch.setenv("FETCH_SOURCE", "copernicus")
    monkeypatch.setenv("VPP_GUIDED", "false")
    monkeypatch.setenv("YEARS", "2019")
    monkeypatch.setenv("SEASONAL_WINDOWS", "6-6")

    monkeypatch.setattr(mod, "_connect", lambda: object())
    monkeypatch.setattr(mod, "_connect_cdse", lambda: object())
    monkeypatch.setattr(mod, "_to_nmd_grid", lambda coords: coords)
    monkeypatch.setattr(mod, "fetch_seasonal_dates",
                        lambda coords, windows, years, **kw: [[("2019-06-15", 1.0)]])
    monkeypatch.setattr(mod, "_fetch_scl",
                        lambda *args, **kwargs: (None, 0.0, None, None))
    monkeypatch.setattr(
        mod, "fetch_seasonal_image",
        lambda date, coords, bands, **kw: (
            np.full((len(bands),) + SHAPE, 0.03, dtype=np.float32), date),
    )
    calls = []
    monkeypatch.setattr(mod, "fetch_nmd_data", _nmd_returning(RAW_NMD, calls))

    mod.SeasonalFetchExecutor().execute()

    with np.load(tmp_path / TILE_NAME) as tile:
        np.testing.assert_array_equal(tile["label"], EXPECTED_LABELS)
        assert str(tile["source"]) == "copernicus"
    assert calls == [{"target_shape": SHAPE, "product": 2018}]


# ── scripts/submit_s2_jobs.py --local ──────────────────────────────────

def _run_submit_local(monkeypatch, tmp_path, nmd_fake):
    import imint.data.cdse_s2 as cdse_s2
    import imint.fetch as fetch_module
    from scripts import submit_s2_jobs

    monkeypatch.setattr(cdse_s2, "fetch_s2_seasonal_tile", _s2_tile)
    monkeypatch.setattr(fetch_module, "fetch_nmd_data", nmd_fake)
    cell = SimpleNamespace(
        easting=500000, northing=6500000,
        west_wgs84=16.0, south_wgs84=58.4, east_wgs84=16.05, north_wgs84=58.45,
    )
    submit_s2_jobs._run_local(
        cells=[cell], tiles_dir=tmp_path, years=["2019"],
        windows=[(4, 5), (6, 7), (8, 9), (1, 2)],
        cloud_threshold=0.1, haze_threshold=0.06,
        tile_size_px=SHAPE[0], workers=1,
    )


def test_submit_local_saves_real_nmd_labels(monkeypatch, tmp_path):
    calls = []
    _run_submit_local(monkeypatch, tmp_path, _nmd_returning(RAW_NMD, calls))

    with np.load(tmp_path / TILE_NAME) as tile:
        np.testing.assert_array_equal(tile["label"], EXPECTED_LABELS)
    assert calls == [{"target_shape": SHAPE, "product": 2018}]


def test_submit_local_nmd_failure_saves_no_tile(monkeypatch, tmp_path, capsys):
    _run_submit_local(monkeypatch, tmp_path, _nmd_raising([]))

    assert list(tmp_path.iterdir()) == []
    out = capsys.readouterr().out
    assert "NMD service unavailable" in out
    assert "Failed:  1" in out


# ── Guards over every tracked caller ────────────────────────────────────

def _tracked_python() -> list[str]:
    result = subprocess.run(
        ["git", "-C", str(REPO), "ls-files", "*.py"],
        capture_output=True, text=True, check=True, timeout=10,
    )
    return result.stdout.split()


def _call_name(node: ast.Call) -> str | None:
    return getattr(node.func, "id", getattr(node.func, "attr", None))


def test_every_nmd_raster_to_lulc_call_binds_to_its_signature():
    """A stale keyword at any call site is a TypeError only at run time."""
    signature = inspect.signature(nmd_raster_to_lulc)
    callers, broken = set(), []
    for rel in _tracked_python():
        for node in ast.walk(ast.parse((REPO / rel).read_text())):
            if not (isinstance(node, ast.Call) and _call_name(node) == "nmd_raster_to_lulc"):
                continue
            callers.add(rel)
            where = f"{rel}:{node.lineno}: {ast.unparse(node)}"
            if any(isinstance(a, ast.Starred) for a in node.args) or any(
                    k.arg is None for k in node.keywords):
                broken.append(f"{where} (unpacked arguments cannot be checked)")
                continue
            try:
                signature.bind(*node.args, **{k.arg: k.value for k in node.keywords})
            except TypeError as exc:
                broken.append(f"{where} ({exc})")
    assert {
        "executors/seasonal_fetch.py",
        "executors/s2_seasonal_fetch.py",
        "imint/training/prepare_data.py",
        "scripts/submit_s2_jobs.py",
    } <= callers, sorted(callers)
    assert not broken, "\n".join(broken)


def test_no_except_handler_fills_labels():
    """A failed label build must surface, never become an all-background tile."""
    fills = {"zeros", "zeros_like", "full", "full_like", "empty", "empty_like"}
    found = []
    for rel in _tracked_python():
        if rel.startswith("tests/"):
            continue
        for handler in ast.walk(ast.parse((REPO / rel).read_text())):
            if not isinstance(handler, ast.ExceptHandler):
                continue
            for node in ast.walk(handler):
                if not (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
                        and _call_name(node.value) in fills):
                    continue
                names = [n.id for t in node.targets for n in ast.walk(t)
                         if isinstance(n, ast.Name)]
                if any("label" in name.lower() for name in names):
                    found.append(f"{rel}:{node.lineno}: {ast.unparse(node)}")
    assert not found, "\n".join(found)
