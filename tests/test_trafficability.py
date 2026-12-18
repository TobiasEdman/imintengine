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
    assert MARDER['width_m'] == pytest.approx(2.72 + 0.44)


@pytest.mark.parametrize('change, message', [
    (lambda c: c['vehicles']['hmmwv']['speed_kmh']['firm'].__setitem__(3, None), 'only at the end'),
    (lambda c: c['vehicles']['marder']['slopes_deg'].reverse(), 'rise strictly'),
    (lambda c: c['vehicles']['marder']['speed_kmh'].pop('wet_fine'), 'cover exactly'),
    (lambda c: c['sgu_soil']['fine'].append(890), 'two soil kinds'),
    (lambda c: c.__setitem__('slope_resolution_m', 3), 'divide the 10 m cell'),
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
    rank = np.array([[1, 2, 2, 2, 2, 3, 4, 1, 1, 1, 1, 0]], np.uint8)
    markfukt = np.array([[30, 30, 70, 0, 30, 30, 30, 30, 30, 30, 30, 30]], np.uint8)
    land = np.array([[8, 8, 8, 8, 7, 8, 8, 10, 9, 23, 255, 8]], np.uint8)
    names = [tr.GROUND[g] for g in tr.ground_type(land, rank, markfukt, CONFIG)[0]]
    assert names == ['firm', 'dry_fine', 'wet_fine', 'wet_fine', 'wet_fine', 'organic', 'water',
                     'water', 'developed', 'organic', 'no_data', 'no_data']


def write_soil(path):
    """Clay-silt west, bedrock east; thin peat on the clay's north half, thin till on its south-west."""
    crs = 'EPSG:3006'
    gpd.GeoDataFrame({'jg2': [86, 890]}, geometry=[box(W, N - 20, W + 20, N), box(W + 20, N - 20, W + 40, N)],
                     crs=crs).to_file(path, layer='grundlager', driver='GPKG')
    gpd.GeoDataFrame({'jy1': [75, 100]}, geometry=[box(W, N - 10, W + 20, N), box(W, N - 20, W + 10, N - 10)],
                     crs=crs).to_file(path, layer='ytlager', driver='GPKG')


def test_soil_rank_takes_the_worse_of_grundlager_and_ytlager(tmp_path):
    write_soil(tmp_path / 'soil.gpkg')
    rank = tr.soil_rank(tmp_path / 'soil.gpkg', from_origin(W, N, 10, 10), (2, 4), CONFIG['sgu_soil'])
    assert rank.tolist() == [[3, 3, 1, 1], [2, 2, 1, 1]]   # peat over clay counts as peat, till over clay as clay


def test_an_unmapped_sgu_code_stops_the_build(tmp_path):
    path = tmp_path / 'soil.gpkg'
    gpd.GeoDataFrame({'jg2': [86, 4242]}, geometry=[box(W, N - 10, W + 10, N), box(W + 10, N - 10, W + 20, N)],
                     crs='EPSG:3006').to_file(path, layer='grundlager', driver='GPKG')
    with pytest.raises(ValueError, match=r'codes \[4242\]'):
        tr.soil_rank(path, from_origin(W, N, 10, 10), (1, 2), CONFIG['sgu_soil'])


def run_assess(ground, slope, vehicle, spacing=np.nan, land=8):
    shape = (1, len(ground))
    return tr.assess(np.array([ground], np.uint8), np.array([slope], np.float32),
                     np.full(shape, spacing, np.float32), np.full(shape, land, np.uint8), vehicle, FOREST)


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


def test_forest_denser_than_the_vehicle_is_no_go_only_in_forest():
    for spacing, land, expected in [(2.0, 1, (tr.NO_GO, tr.NO_GO)), (3.0, 1, (tr.GO_OK, tr.NO_GO)),
                                    (np.nan, 1, (tr.GO_OK, tr.GO_OK)), (1.0, 8, (tr.GO_OK, tr.GO_OK))]:
        got = tuple(int(run_assess([tr.FIRM], [3], v, spacing, land)[1][0, 0]) for v in (HMMWV, MARDER))
        assert got == expected, (spacing, land)
    speed, _, factor = run_assess([tr.FIRM], [3], MARDER, 2.0, 1)
    assert np.isnan(speed[0, 0]) and factor[0, 0] == tr.F_FOREST


def test_water_organic_developed_and_missing_data():
    ground = [tr.WATER, tr.ORGANIC, tr.DEVELOPED, tr.NO_DATA, tr.FIRM]
    speed, go, factor = run_assess(ground, [0, 0, 0, 0, np.nan], HMMWV, spacing=1.0, land=1)
    assert go[0].tolist() == [tr.NO_GO, tr.NOT_ASSESSED, tr.NOT_ASSESSED, tr.NOT_ASSESSED, tr.NO_GO]
    assert factor[0].tolist() == [tr.F_WATER, tr.F_ORGANIC, tr.F_DEVELOPED, tr.F_NO_DATA, tr.F_FOREST]
    assert np.isnan(speed).all()
    _, go, factor = run_assess([tr.FIRM], [np.nan], HMMWV)   # no slope and no forest: not assessed
    assert (go[0, 0], factor[0, 0]) == (tr.NOT_ASSESSED, tr.F_NO_DATA)


def test_end_to_end_on_a_synthetic_area(tmp_path):
    land = np.array([[8, 8, 1, 8], [8, 8, 9, 10]], np.uint8)   # forest on the bedrock at [0, 2]
    spacing = np.full((2, 4), np.nan, np.float32)
    spacing[0, 2] = 2.5   # wider than the HMMWV, narrower than the Marder
    write_raster(tmp_path / 'land.tif', land, W, N, 10.0, nodata=255)
    write_raster(tmp_path / 'spacing.tif', spacing, W, N, 10.0, nodata=np.nan)
    write_raster(tmp_path / 'markfukt.tif', np.full((2, 4), 30, np.uint8), W, N, 10.0, nodata=0)
    write_soil(tmp_path / 'soil.gpkg')
    write_dtm(tmp_path / 'dtm', W - 10, N + 10, 40)
    area = tmp_path / 'area.gpkg'   # leaves the easternmost column outside
    gpd.GeoDataFrame(geometry=[box(W, N - 20, W + 30, N)], crs='EPSG:3006').to_file(area, driver='GPKG')
    out = tmp_path / 'out'
    args = ['--land-cover', str(tmp_path / 'land.tif'), '--stem-spacing', str(tmp_path / 'spacing.tif'),
            '--markfukt', str(tmp_path / 'markfukt.tif'), '--soil', str(tmp_path / 'soil.gpkg'),
            '--dtm', str(tmp_path / 'dtm'), '--area', str(area), '--out', str(out)]
    assert tr.main(args) == 0

    def read(name):
        with rasterio.open(out / name) as src:
            assert src.crs.to_epsg() == 3006 and src.transform == from_origin(W, N, 10, 10)
            return src.read(1)
    assert [[tr.GROUND.get(g, 'outside') for g in row] for row in read('ground.tif')] == [
        ['organic', 'organic', 'firm', 'outside'], ['dry_fine', 'dry_fine', 'developed', 'outside']]
    assert np.allclose(read('slope_deg.tif')[:, :3], np.degrees(np.arctan(0.1)), atol=1e-3)
    assert read('go_hmmwv.tif').tolist() == [[tr.NOT_ASSESSED, tr.NOT_ASSESSED, tr.GO_OK, 255],
                                             [tr.GO_OK, tr.GO_OK, tr.NOT_ASSESSED, 255]]
    assert read('go_marder.tif')[0, 2] == tr.NO_GO and read('factor_marder.tif')[0, 2] == tr.F_FOREST
    speed = read('speed_kmh_hmmwv.tif')
    assert speed[0, 2] == pytest.approx(np.interp(np.degrees(np.arctan(0.1)), [0, 5, 10], [60, 56, 53]), abs=0.01)
    manifest = json.loads((out / 'MANIFEST.json').read_text())
    assert manifest['task'] == '0201' and set(manifest['dtm_tiles']) == {'tile_0.tif', 'tile_1.tif'}
    assert set(manifest['files']) == {'ground.tif', 'slope_deg.tif'} | {
        f'{kind}_{v}.tif' for kind in ('speed_kmh', 'go', 'factor') for v in ('hmmwv', 'marder')}
    assert manifest['summary']['hmmwv']['go'] == {'go': 0.5, 'not_assessed': 0.5}
    assert manifest['summary']['marder']['go'] == {'no_go': 0.1667, 'go': 0.3333, 'not_assessed': 0.5}
    with pytest.raises(FileExistsError):   # an output directory is never reused
        tr.main(args)
