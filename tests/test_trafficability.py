"""Rule-based trafficability (task 0201) on synthetic rasters, DTM tiles and an SGU map."""
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from scripts import build_trafficability as tr

CONFIG_PATH = Path(tr.__file__).resolve().parents[1] / 'config/trafficability/foi_r5717.json'
CONFIG = tr.load_config(CONFIG_PATH)
HMMWV, MARDER = CONFIG['vehicles']['hmmwv'], CONFIG['vehicles']['marder']
FOREST = CONFIG['land_cover']['forest']
W, N = 500000.0, 6500000.0   # north-west corner of the synthetic area, EPSG:3006


def test_the_config_holds_foi_tables_9_and_10():
    assert HMMWV['slopes_deg'] == [0, 5, 10, 15, 20, 25, 29, 33]
    assert HMMWV['speed_kmh']['firm'] == [60, 56, 53, 49, 45, 39, 29, None]
    assert MARDER['speed_kmh']['dry_fine'] == [38, 34, 29, 24, 19, 16, 12, 10]
    # Running-gear widths, both from FOI: track (centre to centre) plus one tyre or track width.
    assert HMMWV['width_m'] == pytest.approx(1.72 + 0.3175, abs=0.005)
    assert MARDER['width_m'] == pytest.approx(2.72 + 0.44)
    assert CONFIG['sgu_soil']['firm'][28] == 'Postglacial finsand'   # codes become ints, names kept


@pytest.mark.parametrize('change, message', [
    (lambda c: c['vehicles']['hmmwv']['speed_kmh']['firm'].__setitem__(3, None), 'only at the end'),
    (lambda c: c['vehicles']['hmmwv']['speed_kmh'].__setitem__('firm', [60] + [None] * 7), 'only at the end'),
    (lambda c: c['vehicles']['marder']['slopes_deg'].reverse(), 'rise strictly'),
    (lambda c: c['vehicles']['marder']['slopes_deg'].__setitem__(0, 1), 'from 0°'),
    (lambda c: c['vehicles']['marder']['speed_kmh'].pop('wet_fine'), 'cover exactly'),
    (lambda c: c['sgu_soil']['fine'].__setitem__('890', 'Urberg'), 'two soil kinds'),
    (lambda c: c.__setitem__('slope_resolution_m', 3), 'divide the 10 m cell'),
    (lambda c: c['forest_rule'].__setitem__('slow_go_speed_loss', 1.0), 'slow_go_speed_loss in'),
    (lambda c: c['forest_rule'].__setitem__('slow_go_speed_loss', -0.1), 'slow_go_speed_loss in'),
    (lambda c: c['forest_rule'].__setitem__('slow_go_margin_m', 0), 'slow_go_margin_m must be'),
])
def test_a_malformed_config_is_refused(tmp_path, change, message):
    config = json.loads(CONFIG_PATH.read_text())
    change(config)
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match=message):
        tr.load_config(path)


@pytest.mark.parametrize('dx, dy', [(np.tan(np.radians(12)), 0.0), (0.0, -0.3), (0.2, 0.1)])
def test_horn_slope_of_a_plane(dx, dy):
    rows, cols = np.mgrid[0:8, 0:9] * 2.5
    dem = (dx * cols - dy * rows).astype(np.float32)   # rows run south
    slope = tr.horn_slope(dem, 2.5)
    assert np.isnan(slope[0]).all() and np.isnan(slope[:, -1]).all()
    assert np.allclose(slope[1:-1, 1:-1], np.degrees(np.arctan(np.hypot(dx, dy))), atol=1e-4)


def test_horn_slope_is_nan_around_a_dtm_gap():
    dem = np.zeros((5, 5), np.float32)
    dem[2, 2] = np.nan
    ring = tr.horn_slope(dem, 2.5)[1:4, 1:4]
    assert np.isnan(np.delete(ring.ravel(), 4)).all() and ring[1, 1] == 0   # Horn skips the centre


def test_cell_slope_takes_the_percentile_of_each_block():
    fine = np.zeros((4, 8), np.float32)
    fine[:, :4] = np.arange(16).reshape(4, 4)
    fine[:, 4:] = np.nan
    fine[0, 4] = 7.0
    assert np.allclose(tr.cell_slope(fine, 4, 90)[0], [np.percentile(np.arange(16), 90), 7.0])
    assert np.isnan(tr.cell_slope(np.full((4, 4), np.nan, np.float32), 4, 90)).all()
    with pytest.raises(ValueError, match='whole number'):
        tr.cell_slope(np.zeros((5, 4), np.float32), 4, 90)


def write_raster(path, array, west, north, resolution, nodata=None):
    with rasterio.open(path, 'w', driver='GTiff', width=array.shape[1], height=array.shape[0], count=1,
                       dtype=array.dtype.name, crs='EPSG:3006', nodata=nodata,
                       transform=from_origin(west, north, resolution, resolution)) as dst:
        dst.write(array, 1)


def write_dtm(directory, west, north, size_m, tilt=0.1):
    """Two square 1 m tiles side by side, z = tilt * easting: a plane rising east."""
    directory.mkdir()
    for k in range(2):
        tile_west = west + k * size_m
        x = tile_west + 0.5 + np.arange(size_m)
        z = np.tile(tilt * (x - west), (size_m, 1)).astype(np.float32)
        write_raster(directory / f'tile_{k}.tif', z, tile_west, north, 1.0, nodata=-9999.0)


def test_the_dtm_mosaic_averages_onto_the_slope_grid_with_a_margin(tmp_path):
    write_dtm(tmp_path / 'dtm', W - 10, N + 10, 40)   # covers the 40 x 20 m box plus 10 m
    bounds = (W, N - 20, W + 40, N)
    dem = tr.dtm_mosaic(sorted((tmp_path / 'dtm').glob('*.tif')), bounds, 2.5)
    assert dem.shape == (20 / 2.5 + 2, 40 / 2.5 + 2)
    pixels = 0.1 * (np.arange(80) + 0.5)   # the 1 m values from W - 10, across both tiles
    halves = np.repeat(pixels, 2)[15:15 + 5 * dem.shape[1]]   # 0.5 m samples from W - 2.5
    assert np.allclose(dem, halves.reshape(-1, 5).mean(axis=1), atol=1e-4)   # area-weighted, no seam
    slope = tr.horn_slope(dem, 2.5)[1:-1, 1:-1]
    assert np.allclose(slope, np.degrees(np.arctan(0.1)), atol=1e-3)   # no NaN edge inside the box


def test_ground_type_combines_soil_moisture_and_land_cover():
    soil = np.array([[1, 2, 2, 2, 2, 2, 2, 3, 4, 1, 1, 1, 1, 1, 0, 5, 6, 6]], np.uint8)
    markfukt = np.array([[30, 30, 49, 50, 101, 0, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30]], np.uint8)
    land = np.array([[8, 8, 8, 8, 8, 8, 7, 8, 8, 10, 9, 23, 255, 0, 8, 8, 8, 10]], np.uint8)
    names = [tr.GROUND[g] for g in tr.ground_type(land, soil, markfukt, CONFIG)[0]]
    assert names == ['firm', 'dry_fine', 'dry_fine', 'wet_fine', 'wet_fine', 'wet_fine', 'wet_fine',
                     'organic',
                     'no_data',   # soil code 4 (SGU water) is gap-filled upstream; only land cover makes water
                     'water', 'developed', 'organic', 'no_data',
                     'firm',   # land-cover background (0) takes the soil map's ground
                     'no_data', 'thin_organic_on_firm', 'thin_organic_on_fine',
                     'water']   # land-cover water still wins over thin peat


def write_soil(path):
    """Clay-silt west, bedrock east; thin peat on the clay's north half, thin till on its south-west."""
    crs = 'EPSG:3006'
    gpd.GeoDataFrame({'jg2': [86, 890]}, geometry=[box(W, N - 20, W + 20, N), box(W + 20, N - 20, W + 40, N)],
                     crs=crs).to_file(path, layer='grundlager', driver='GPKG')
    gpd.GeoDataFrame({'jy1': [75, 100]}, geometry=[box(W, N - 10, W + 20, N), box(W, N - 20, W + 10, N - 10)],
                     crs=crs).to_file(path, layer='ytlager', driver='GPKG')


def test_soil_kind_separates_thin_peat_from_deep_peat(tmp_path):
    """Columns: peat over clay, till over clay, peat over bedrock, peat over peat, clay, SGU water."""
    path, crs = tmp_path / 'soil.gpkg', 'EPSG:3006'
    gpd.GeoDataFrame({'jg2': [86, 86, 890, 5, 40, 91]}, geometry=[box(W + 10 * k, N - 10, W + 10 * (k + 1), N)
                                                                    for k in range(6)],
                     crs=crs).to_file(path, layer='grundlager', driver='GPKG')
    gpd.GeoDataFrame({'jy1': [75, 100, 75, 75]}, geometry=[box(W + 10 * k, N - 10, W + 10 * (k + 1), N)
                                                           for k in range(4)],
                     crs=crs).to_file(path, layer='ytlager', driver='GPKG')
    kind = tr.soil_kind(path, from_origin(W, N, 10, 10), (1, 6), CONFIG['sgu_soil'])
    assert kind.tolist() == [[6, 2, 5, 3, 2, 2]]   # ..., deep peat, clay, SGU water filled from the clay beside it


def test_sgu_water_takes_the_nearest_land_soil():
    kind = np.array([[1, 4, 4, 2, 0],
                     [4, 4, 4, 4, 4]], np.uint8)
    filled = tr.fill_soil_water(kind)
    assert filled.tolist() == [[1, 1, 2, 2, 0],    # nearest land soil; no SGU polygon (0) stays 0
                               [1, 1, 2, 2, 2]]
    assert tr.fill_soil_water(np.full((2, 2), 4, np.uint8)).tolist() == [[4, 4], [4, 4]]   # no land to copy


def test_an_unmapped_sgu_code_stops_the_build(tmp_path):
    path = tmp_path / 'soil.gpkg'
    gpd.GeoDataFrame({'jg2': [86, 4242]}, geometry=[box(W, N - 10, W + 10, N), box(W + 10, N - 10, W + 20, N)],
                     crs='EPSG:3006').to_file(path, layer='grundlager', driver='GPKG')
    with pytest.raises(ValueError, match=r'codes \[4242\]'):
        tr.soil_kind(path, from_origin(W, N, 10, 10), (1, 2), CONFIG['sgu_soil'])


def run_assess(ground, slope, vehicle, spacing=np.nan, land=8, diameter_cm=0.0):
    shape = (1, len(ground))
    return tr.assess(np.array([ground], np.uint8), np.array([slope], np.float32),
                     np.full(shape, spacing, np.float32), np.full(shape, diameter_cm, np.float32),
                     np.full(shape, land, np.uint8), vehicle, FOREST, CONFIG['forest_rule'])


def test_speeds_follow_the_tables_and_name_the_larger_loss():
    F, D, Wt = tr.FIRM, tr.DRY, tr.WET
    speed, go, factor = run_assess([F, F, D, Wt, F], [0, 2.5, 10, 0, 31], HMMWV)
    assert speed[0, :4].tolist() == [60, 58, 45, 44] and np.isnan(speed[0, 4])
    assert go[0].tolist() == [tr.GO_OK] * 4 + [tr.NO_GO]
    assert factor[0].tolist() == [tr.F_SLOPE, tr.F_SLOPE, tr.F_SLOPE, tr.F_GROUND, tr.F_SLOPE_PAST]
    speed, go, _ = run_assess([F, D], [31, 33], MARDER)   # the Marder's tables reach 33°
    assert np.allclose(speed[0], [7 + (4 - 7) / 3, 10]) and (go == tr.GO_OK).all()
    _, go, _ = run_assess([D], [33.5], MARDER)
    assert go[0, 0] == tr.NO_GO
    _, _, factor = run_assess([D, F], [0, 10], MARDER)   # the Marder's best is its own firm 0° (40)
    assert factor[0].tolist() == [tr.F_GROUND, tr.F_SLOPE]
    speed, go, factor = run_assess([tr.THIN_ON_FIRM, tr.THIN_ON_FINE], [0, 10], HMMWV)   # wet fine-grained
    assert speed[0].tolist() == [44, 39] and (go == tr.GO_OK).all() and factor[0, 0] == tr.F_GROUND


def test_forest_denser_than_the_vehicle_is_no_go_only_in_forest():
    for spacing, land, expected in [(2.0, 1, (tr.NO_GO, tr.NO_GO)), (3.0, 1, (tr.GO_OK, tr.NO_GO)),
                                    (np.nan, 1, (tr.GO_OK, tr.GO_OK)), (1.0, 8, (tr.GO_OK, tr.GO_OK))]:
        got = tuple(int(run_assess([tr.FIRM], [3], v, spacing, land)[1][0, 0]) for v in (HMMWV, MARDER))
        assert got == expected, (spacing, land)
    for vehicle in (HMMWV, MARDER):   # a spacing equal to the width lets the vehicle through, slowly
        _, go, factor = run_assess([tr.FIRM], [3], vehicle, vehicle['width_m'], 1)
        assert (go[0, 0], factor[0, 0]) == (tr.GO_OK, tr.F_FOREST_SLOW)
    _, go, _ = run_assess([tr.FIRM], [3], HMMWV, 3.0, 1, diameter_cm=np.nan)   # no diameter: no forest rule
    assert go[0, 0] == tr.GO_OK
    speed, _, factor = run_assess([tr.FIRM], [3], MARDER, 2.0, 1)
    assert np.isnan(speed[0, 0]) and factor[0, 0] == tr.F_FOREST
    _, go, factor = run_assess([tr.FIRM], [31], HMMWV, 1.0, 1)   # dense forest and too steep: forest named
    assert (go[0, 0], factor[0, 0]) == (tr.NO_GO, tr.F_FOREST)


def test_water_organic_developed_and_missing_data():
    ground = [tr.WATER, tr.ORGANIC, tr.DEVELOPED, tr.NO_DATA, tr.FIRM]
    speed, go, factor = run_assess(ground, [0, 0, 0, 0, np.nan], HMMWV, spacing=1.0, land=1)
    assert go[0].tolist() == [tr.NO_GO, tr.NOT_ASSESSED, tr.NOT_ASSESSED, tr.NOT_ASSESSED, tr.NO_GO]
    assert factor[0].tolist() == [tr.F_WATER, tr.F_ORGANIC, tr.F_DEVELOPED, tr.F_NO_DATA, tr.F_FOREST]
    assert np.isnan(speed).all()
    _, go, factor = run_assess([tr.FIRM], [np.nan], HMMWV)   # no slope and no forest: not assessed
    assert (go[0, 0], factor[0, 0]) == (tr.NOT_ASSESSED, tr.F_NO_DATA)


def test_the_corridor_rule_subtracts_the_stem_and_slows_a_narrow_corridor():
    """T = spacing - diameter - width (Rada et al. 2020): No-Go below 0, SLOW GO up to the margin."""
    full = run_assess([tr.FIRM], [3], HMMWV, 9.0, 1)[0][0, 0]
    loss = CONFIG['forest_rule']['slow_go_speed_loss']
    for spacing, diameter, expected in [(4.0, 30, (tr.GO_OK, tr.F_SLOPE)),          # T = 1.66
                                        (3.0, 30, (tr.GO_OK, tr.F_FOREST_SLOW)),    # T = 0.66
                                        (2.2, 30, (tr.NO_GO, tr.F_FOREST))]:        # T = -0.14
        speed, go, factor = run_assess([tr.FIRM], [3], HMMWV, spacing, 1, diameter)
        assert (go[0, 0], factor[0, 0]) == expected, (spacing, diameter)
        if factor[0, 0] == tr.F_FOREST_SLOW:
            assert speed[0, 0] == pytest.approx(full * (1 - loss))
        elif go[0, 0] == tr.GO_OK:
            assert speed[0, 0] == pytest.approx(full)
    square = {**HMMWV, 'width_m': 2.0}   # exact floats for the edges of the band
    for spacing, expected in [(3.0, tr.F_FOREST_SLOW), (2.0, tr.F_FOREST_SLOW), (3.5, tr.F_SLOPE)]:
        assert run_assess([tr.FIRM], [3], square, spacing, 1)[2][0, 0] == expected, spacing
    assert run_assess([tr.FIRM], [3], HMMWV, 3.0, 8)[2][0, 0] == tr.F_SLOPE   # open land: no SLOW GO
    _, go, factor = run_assess([tr.FIRM], [31], HMMWV, 3.0, 1)   # too steep stays No-Go, not SLOW GO
    assert (go[0, 0], factor[0, 0]) == (tr.NO_GO, tr.F_SLOPE_PAST)


@pytest.fixture
def area(tmp_path):
    """Synthetic inputs on a 4 x 2 cell grid; the area polygon leaves the easternmost column out."""
    land = np.array([[8, 8, 1, 8], [8, 8, 9, 10]], np.uint8)   # forest on the bedrock at [0, 2]
    spacing = np.full((2, 4), np.nan, np.float32)
    spacing[0, 2] = 3.3   # with a 40 cm stem: SLOW GO for the HMMWV (T = 0.86), No-Go for the Marder (T = -0.26);
    diameter = np.where(np.isfinite(spacing), 40.0, np.nan).astype(np.float32)   # without it: GO and SLOW GO
    write_raster(tmp_path / 'land.tif', land, W, N, 10.0, nodata=255)
    write_raster(tmp_path / 'spacing.tif', spacing, W, N, 10.0, nodata=np.nan)
    write_raster(tmp_path / 'diameter.tif', diameter, W, N, 10.0, nodata=np.nan)
    write_raster(tmp_path / 'markfukt.tif', np.full((2, 4), 30, np.uint8), W, N, 10.0, nodata=0)
    write_soil(tmp_path / 'soil.gpkg')
    write_dtm(tmp_path / 'dtm', W - 10, N + 10, 40)
    gpd.GeoDataFrame(geometry=[box(W, N - 20, W + 30, N)], crs='EPSG:3006').to_file(tmp_path / 'area.gpkg')
    return {'--land-cover': tmp_path / 'land.tif', '--stem-spacing': tmp_path / 'spacing.tif',
            '--diameter': tmp_path / 'diameter.tif',
            '--markfukt': tmp_path / 'markfukt.tif', '--soil': tmp_path / 'soil.gpkg', '--dtm': tmp_path / 'dtm',
            '--area': tmp_path / 'area.gpkg', '--out': tmp_path / 'out'}


def argv(inputs):
    return [str(part) for pair in inputs.items() for part in pair]


def test_end_to_end_on_a_synthetic_area(area):
    out = area['--out']
    assert tr.main(argv(area)) == 0

    def read(name):
        with rasterio.open(out / name) as src:
            assert src.crs.to_epsg() == 3006 and src.transform == from_origin(W, N, 10, 10)
            return src.read(1)
    assert [[tr.GROUND.get(g, 'outside') for g in row] for row in read('ground.tif')] == [
        ['thin_organic_on_fine', 'thin_organic_on_fine', 'firm', 'outside'],
        ['dry_fine', 'dry_fine', 'developed', 'outside']]
    slope = read('slope_deg.tif')
    assert np.allclose(slope[:, :3], np.degrees(np.arctan(0.1)), atol=1e-3) and np.isnan(slope[:, 3]).all()
    assert read('go_hmmwv.tif').tolist() == [[tr.GO_OK, tr.GO_OK, tr.GO_OK, 255],
                                             [tr.GO_OK, tr.GO_OK, tr.NOT_ASSESSED, 255]]
    assert read('go_marder.tif')[0, 2] == tr.NO_GO and read('factor_marder.tif')[0, 2] == tr.F_FOREST
    speed = read('speed_kmh_hmmwv.tif')
    loss = CONFIG['forest_rule']['slow_go_speed_loss']
    assert speed[0, 2] == pytest.approx(np.interp(np.degrees(np.arctan(0.1)), [0, 5, 10], [60, 56, 53]) * (1 - loss),
                                        abs=0.01)
    assert read('factor_hmmwv.tif')[0, 2] == tr.F_FOREST_SLOW
    manifest = json.loads((out / 'MANIFEST.json').read_text())
    assert manifest['task'] == '0201' and set(manifest['dtm_tiles']) == {'tile_0.tif', 'tile_1.tif'}
    assert set(manifest['files']) == {'ground.tif', 'slope_deg.tif'} | {
        f'{kind}_{v}.tif' for kind in ('speed_kmh', 'go', 'factor') for v in ('hmmwv', 'marder')}
    assert manifest['summary']['hmmwv']['go'] == {'go': 0.8333, 'not_assessed': 0.1667}
    assert manifest['summary']['marder']['go'] == {'no_go': 0.1667, 'go': 0.6667, 'not_assessed': 0.1667}
    assert manifest['summary']['wet_fine_by_missing_markfukt'] is None   # no wet cell in this area
    assert 'diameter' in manifest['inputs'] and manifest['summary']['forest_without_stem_data'] == 0
    assert {key: manifest['parameters'][f'forest_{key}'] for key in ('slow_go_margin_m', 'slow_go_speed_loss')} == {
        key: CONFIG['forest_rule'][key] for key in ('slow_go_margin_m', 'slow_go_speed_loss')}
    with pytest.raises(FileExistsError):   # an output directory is never reused
        tr.main(argv(area))


def test_forest_without_a_diameter_is_counted(area):
    write_raster(area['--diameter'], np.full((2, 4), np.nan, np.float32), W, N, 10.0, nodata=np.nan)
    assert tr.main(argv(area)) == 0
    summary = json.loads((area['--out'] / 'MANIFEST.json').read_text())['summary']
    assert summary['forest_without_stem_data'] == 1.0   # the one forest cell has spacing but no diameter


def test_missing_markfukt_share_of_wet_cells(area):
    write_raster(area['--markfukt'], np.array([[30, 30, 30, 30], [0, 50, 30, 30]], np.uint8), W, N, 10.0, nodata=0)
    assert tr.main(argv(area)) == 0
    summary = json.loads((area['--out'] / 'MANIFEST.json').read_text())['summary']
    assert summary['ground']['wet_fine'] == pytest.approx(2 / 6, abs=1e-4)
    assert summary['wet_fine_by_missing_markfukt'] == 0.5


def shifted(path, dx=0.0, resolution=10.0, nodata='keep'):
    """Rewrite a raster with its origin moved dx metres east, another pixel size or another nodata."""
    with rasterio.open(path) as src:
        array, transform, old = src.read(1), src.transform, src.nodata
    write_raster(path, array, transform.c + dx, transform.f, resolution, nodata=old if nodata == 'keep' else nodata)


@pytest.mark.parametrize('break_input, message', [
    (lambda a: shifted(a['--stem-spacing'], dx=10.0), 'differs from the land cover'),
    (lambda a: shifted(a['--diameter'], dx=10.0), 'differs from the land cover'),
    (lambda a: shifted(a['--diameter'], nodata=-9999.0), 'nodata is -9999'),
    (lambda a: [shifted(a[key], resolution=20.0)
                for key in ('--land-cover', '--stem-spacing', '--diameter', '--markfukt')],
     'expected a 10 m grid'),
    (lambda a: shifted(a['--stem-spacing'], nodata=-9999.0), 'nodata is -9999'),
    (lambda a: shifted(a['--markfukt'], nodata=255), 'the rules assume 0'),
    (lambda a: gpd.read_file(a['--soil'], layer='grundlager').to_crs('EPSG:3857').to_file(
        a['--soil'], layer='grundlager'), 'expected EPSG:3006'),
    (lambda a: write_raster(a['--dtm'] / 'tile_2.tif', np.zeros((5, 5), np.float32), W + 100, N, 2.0,
                            nodata=-9999.0), 'one square resolution'),
])
def test_inputs_the_rules_cannot_trust_stop_the_build(area, break_input, message):
    break_input(area)
    with pytest.raises(ValueError, match=message):
        tr.main(argv(area))
    assert not area['--out'].exists()


def test_a_geotiff_that_does_not_read_back_is_refused(tmp_path, monkeypatch):
    grid = {'crs': rasterio.crs.CRS.from_epsg(3006), 'transform': from_origin(W, N, 10, 10), 'shape': (1, 1)}
    monkeypatch.setattr(tr.np, 'array_equal', lambda *args, **kwargs: False)
    with pytest.raises(ValueError, match='round-trip'):
        tr.write_tif(tmp_path / 'x.tif', np.zeros((1, 1), np.uint8), grid)
