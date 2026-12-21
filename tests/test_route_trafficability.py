"""Least-time routes over a trafficability run: synthetic speed and Go/No-Go rasters."""
import json

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from scripts import build_trafficability as tr
from scripts import route_trafficability as rt

W, N = 500000.0, 6500000.0   # north-west corner, EPSG:3006
T = from_origin(W, N, 10, 10)


def uniform(shape, kmh=36.0):
    """36 km/h = 10 m/s: one second per 10 m cell, so times are easy to check."""
    return np.full(shape, kmh, np.float32), np.full(shape, tr.GO_OK, np.uint8)


def test_a_straight_and_a_diagonal_route_take_the_expected_time():
    speed, go = uniform((5, 7))
    cost = rt.crossing_seconds(speed, go)
    straight, diagonal = rt.least_time_routes(cost, [(2, 0), (2, 6)], T) + \
        rt.least_time_routes(cost, [(0, 0), (4, 4)], T)
    # minutes are kept to two decimals (0.6 s), lengths to the metre
    assert straight['minutes'] == pytest.approx(6 / 60, abs=0.005) and straight['length_km'] == 0.06
    assert diagonal['minutes'] == pytest.approx(4 * np.sqrt(2) / 60, abs=0.005)
    assert diagonal['length_km'] == pytest.approx(0.04 * np.sqrt(2), abs=1e-3)
    assert straight['path'][0] == T * (0.5, 2.5) and straight['path'][-1] == T * (6.5, 2.5)


def test_a_route_goes_round_no_go_and_slow_cells():
    speed, go = uniform((5, 7))
    go[:4, 3] = tr.NO_GO   # a wall with a gap at the bottom row
    speed[4, 3] = 18.0     # the gap is slow: two seconds per cell
    route = rt.least_time_routes(rt.crossing_seconds(speed, go), [(0, 0), (0, 6)], T)[0]
    cells = [rasterio.transform.rowcol(T, x, y) for x, y in route['path']]
    assert (4, 3) in cells and all(go[r, c] == tr.GO_OK for r, c in cells)
    assert route['minutes'] > 6 / 60


def test_an_enclosed_or_impassable_point_is_unreachable():
    speed, go = uniform((5, 5))
    go[1:4, 1:4] = tr.NO_GO
    go[2, 2] = tr.GO_OK   # a Go cell walled in
    cost = rt.crossing_seconds(speed, go)
    assert rt.least_time_routes(cost, [(0, 0), (2, 2)], T)[0]['minutes'] is None
    go[0, 0] = tr.NOT_ASSESSED   # the start itself cannot be entered
    assert rt.least_time_routes(rt.crossing_seconds(speed, go), [(0, 0), (4, 4)], T)[0]['minutes'] is None


def test_points_are_spread_clockwise_from_the_north_inside_the_perimeter():
    square = box(0, 0, 1000, 1000)
    points = rt.perimeter_points(square, 4, 100)   # the ring is the 800 m square from 100 to 900
    assert [tuple(round(v) for v in p) for p in points] == [(100, 900), (900, 900), (900, 100), (100, 100)]
    with pytest.raises(ValueError, match='no interior'):
        rt.perimeter_points(square, 4, 600)


def test_points_snap_to_the_nearest_passable_cell():
    passable = np.zeros((10, 10), bool)
    passable[5, 7] = True
    assert rt.snap([(W + 55, N - 55)], T, passable, 100) == [(5, 7)]   # cell (5, 5) -> 20 m away
    with pytest.raises(ValueError, match='no passable cell within 10'):
        rt.snap([(W + 5, N - 5)], T, passable, 10)


def write(path, array, nodata):
    with rasterio.open(path, 'w', driver='GTiff', width=array.shape[1], height=array.shape[0], count=1,
                       dtype=array.dtype.name, crs='EPSG:3006', transform=T, nodata=nodata) as dst:
        dst.write(array, 1)


@pytest.fixture
def run(tmp_path):
    """A 40 x 40 cell run for two vehicles; the second cannot cross a north-south wall."""
    directory = tmp_path / 'run'
    directory.mkdir()
    shape = (40, 40)
    write(directory / 'ground.tif', np.zeros(shape, np.uint8), 255)
    for name, wall in (('fast', False), ('blocked', True)):
        speed, go = uniform(shape)
        if wall:
            go[:, 20] = tr.NO_GO
        write(directory / f'speed_kmh_{name}.tif', np.where(go == tr.GO_OK, speed, np.nan).astype(np.float32), np.nan)
        write(directory / f'go_{name}.tif', go, 255)
    (directory / 'MANIFEST.json').write_text('{}')
    gpd.GeoDataFrame(geometry=[box(W, N - 400, W + 400, N)], crs='EPSG:3006').to_file(tmp_path / 'area.gpkg')
    return directory


def test_end_to_end_points_then_routes(run, tmp_path):
    points = tmp_path / 'points.geojson'
    assert rt.main(['points', '--area', str(tmp_path / 'area.gpkg'), '--run', str(run), '--n', '4',
                    '--inset', '50', '--out', str(points)]) == 0
    features = json.loads(points.read_text())['features']
    assert [f['properties']['id'] for f in features] == [1, 2, 3, 4]
    out = tmp_path / 'routes'
    assert rt.main(['routes', '--run', str(run), '--points', str(points), '--out', str(out)]) == 0
    fast = json.loads((out / 'times_fast.json').read_text())['minutes']
    assert all(fast[i][j] == fast[j][i] and fast[i][j] > 0 for i in range(4) for j in range(4) if i != j)
    blocked = json.loads((out / 'times_blocked.json').read_text())['minutes']
    assert blocked[0][1] is None and blocked[0][3] is not None   # points 1-2 sit across the wall, 1-4 do not
    assert len(json.loads((out / 'routes_fast.geojson').read_text())['features']) == 6
    manifest = json.loads((out / 'MANIFEST.json').read_text())
    assert manifest['summary']['blocked']['reachable'] == 2 and manifest['summary']['fast']['reachable'] == 6
    with pytest.raises(FileExistsError):
        rt.main(['routes', '--run', str(run), '--points', str(points), '--out', str(out)])
