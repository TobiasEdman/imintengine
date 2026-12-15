import json
from pathlib import Path

import numpy as np
import pytest

from scripts import render_area_layers as layers
from scripts import render_fire_tessera_years as fire

ROOT = Path(__file__).resolve().parents[2]


def test_stems_and_spacing_follow_basal_area_and_diameter(monkeypatch, tmp_path):
    """N = 40000*G/(pi*d^2); spacing 100/sqrt(N); zero or missing inputs stay nodata."""
    # read_layers sets the mirror variable; monkeypatch restores it after the test.
    monkeypatch.setenv(layers.skg_open.ENV_MIRROR_DIR, 'restored-after-test')
    bounds = (0, 0, 30, 20)   # 2x3 px
    g = np.array([[20.0, 0.0, 10.0], [30.0, 15.0, 0.0]], np.float32)
    d = np.array([[20.0, 25.0, 0.0], [30.0, 15.0, 10.0]], np.float32)
    constant = lambda value: (lambda *a, **k: np.full((2, 3), value, np.float32))
    monkeypatch.setattr(layers.skg_grunddata, 'fetch_volume_tile', constant(100.0))
    monkeypatch.setattr(layers.skg_grunddata, 'fetch_basal_area_tile', lambda *a, **k: g)
    monkeypatch.setattr(layers.skg_grunddata, 'fetch_diameter_tile', lambda *a, **k: d)
    monkeypatch.setattr(layers.skg_grunddata, 'fetch_tree_height_tile', constant(np.nan))
    monkeypatch.setattr(layers.slu_markfukt, 'fetch_markfukt_tile',
                        lambda *a, **k: np.array([[0, 50, 101], [1, 100, 7]], np.uint8))
    monkeypatch.setattr(layers.copernicus_dem, 'fetch_dem_tile', constant(0.0))
    result = layers.read_layers(bounds, tmp_path)
    expected = 40000 * 20.0 / (np.pi * 20.0 ** 2)
    assert result['stems_per_ha'][0, 0] == pytest.approx(expected, rel=1e-6)
    assert result['stem_spacing'][0, 0] == pytest.approx(100 / np.sqrt(expected), rel=1e-6)
    assert np.isnan(result['stems_per_ha'][[0, 0, 1], [1, 2, 2]]).all()   # G or d missing
    assert np.isnan(result['dem']).all() and np.isnan(result['basal_area'][0, 1])
    assert Path(layers.os.environ[layers.skg_open.ENV_MIRROR_DIR]) == tmp_path / 'skg_open'


def test_layers_round_trip_on_the_aoi_grid_with_transparent_nodata(tmp_path):
    import rasterio
    from PIL import Image
    bounds = (517650, 6492940, 517680, 6492960)   # 2x3 px on the Kvarn lattice
    height = np.array([[np.nan, 5.0, 10.0], [15.0, 20.0, 25.0]], np.float32)
    wet = np.array([[0, 1, 50], [100, 101, 30]], np.uint8)
    record = layers.write_layer(tmp_path, 'tree_height', height, bounds)
    record_wet = layers.write_layer(tmp_path, 'markfukt', wet, bounds)
    with rasterio.open(tmp_path / 'tree_height.tif') as src:
        assert src.crs.to_epsg() == 3006 and src.transform == fire.aoi_transform(bounds)
        assert np.array_equal(src.read(1), height, equal_nan=True)
    with Image.open(tmp_path / 'tree_height.png') as image:
        rgba = np.asarray(image)
    assert rgba[0, 0, 3] == 0 and (rgba[0, 1:, 3] == 255).all()
    with Image.open(tmp_path / 'markfukt.png') as image:
        rgba = np.asarray(image)
    assert rgba[0, 0, 3] == 0 and tuple(rgba[1, 1, :3]) == layers.WATER
    assert record['valid_fraction'] == pytest.approx(5 / 6, abs=1e-4)
    assert record_wet['display_range'] == [1, 100] and record_wet['valid_fraction'] == pytest.approx(5 / 6, abs=1e-4)


def test_layers_cover_the_kvarn_scope():
    scope = json.loads((ROOT / 'config/lclu/kvarn.json').read_text())
    bounds, _, _ = fire.check_scope(scope)
    assert fire.aoi_shape(bounds) == (1350, 920)
    assert set(layers.LAYERS) == {'volume', 'basal_area', 'diameter', 'tree_height', 'stems_per_ha',
                                  'stem_spacing', 'markfukt', 'dem'}
