"""Least-time routes over a trafficability run: synthetic speed and Go/No-Go rasters."""
import hashlib
import json

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import MultiPolygon, box

from scripts import build_trafficability as tr
from scripts import route_trafficability as rt

W, N = 500000.0, 6500000.0   # north-west corner, EPSG:3006
T = from_origin(W, N, 10, 10)
SHAPE = (40, 40)


def uniform(shape, kmh=36.0):
    """36 km/h = 10 m/s: one second per 10 m cell, so times are easy to check."""
    return np.full(shape, kmh, np.float32), np.full(shape, tr.GO_OK, np.uint8)


def test_only_go_cells_with_a_positive_speed_can_be_entered():
    speed = np.array([[36.0, np.nan, 0.0, -36.0, 36.0]], np.float32)
    go = np.array([[tr.GO_OK] * 4 + [tr.NO_GO]], np.uint8)
    assert rt.crossing_seconds(speed, go).tolist() == [[1.0] + [np.inf] * 4]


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


def test_points_follow_the_largest_part_of_the_area():
    small = box(2000, 3000, 2300, 3300)   # farther north than the large part
    points = rt.perimeter_points(MultiPolygon([box(0, 0, 1000, 1000), small]), 4, 100)
    assert [tuple(round(v) for v in p) for p in points] == [(100, 900), (900, 900), (900, 100), (100, 100)]


def test_points_snap_to_the_nearest_passable_cell():
    passable = np.zeros((10, 10), bool)
    passable[5, 7] = True
    assert rt.snap([(W + 55, N - 55)], T, passable, 100) == [((5, 7), (W + 75, N - 55), 20.0)]   # cell (5, 5)
    assert rt.snap([(W + 55, N - 55)], T, passable, 20)[0][2] == 20.0   # exactly at the limit is allowed
    with pytest.raises(ValueError, match='no passable cell within 10'):
        rt.snap([(W + 5, N - 5)], T, passable, 10)


def test_the_snap_limit_is_the_recorded_distance_from_the_point():
    """From a cell corner, (5, 7)'s centre is 25.5 m away, though the cell centres are 20 m apart."""
    passable = np.zeros((10, 10), bool)
    passable[5, 7] = True
    with pytest.raises(ValueError, match='no passable cell within 25'):
        rt.snap([(W + 50, N - 50)], T, passable, 25)
    [(cell, _, metres)] = rt.snap([(W + 50, N - 50)], T, passable, 25.5)
    assert cell == (5, 7) and metres == pytest.approx(np.hypot(25, 5))


WIDE = (40, 30)   # rows, cols: a non-square grid, so a swapped shape check fails


@pytest.mark.parametrize('side, x, y', [('north', W + 5, N + 5), ('west', W - 5, N - 5),
                                        ('south', W + 5, N - 405), ('east', W + 305, N - 5)])
def test_a_point_off_the_grid_is_refused(side, x, y):
    """North or west of the grid, rowcol gives -1, which would wrap to the opposite edge."""
    with pytest.raises(ValueError, match='point 1 .* outside the grid'):
        rt.grid_cell(T, WIDE, 1, x, y)
    with pytest.raises(ValueError, match='outside the grid'):
        rt.snap([(x, y)], T, np.ones(WIDE, bool), 1000)


def test_the_last_cell_is_on_the_grid():
    assert rt.grid_cell(T, WIDE, 1, W + 295, N - 395) == (39, 29)


def write(path, array, nodata, transform=T):
    with rasterio.open(path, 'w', driver='GTiff', width=array.shape[1], height=array.shape[0], count=1,
                       dtype=array.dtype.name, crs='EPSG:3006', transform=transform, nodata=nodata) as dst:
        dst.write(array, 1)


def make_run(directory, gos, speed_transform=T):
    """A run with the given Go/No-Go array per vehicle and 36 km/h on every Go cell."""
    directory.mkdir()
    write(directory / 'ground.tif', np.zeros(SHAPE, np.uint8), 255)
    for name, go in gos.items():
        speed = np.where(go == tr.GO_OK, 36.0, np.nan).astype(np.float32)
        write(directory / f'speed_kmh_{name}.tif', speed, np.nan, speed_transform)
        write(directory / f'go_{name}.tif', go, 255)
    (directory / 'MANIFEST.json').write_text('{}')
    return directory


def make_area(path, geometry=box(W, N - 400, W + 400, N), crs='EPSG:3006'):
    gpd.GeoDataFrame(geometry=[geometry], crs=crs).to_file(path)
    return path


def make_points(path, cells, ids=None, crs=rt.CRS):
    """A points file at the centres of the given (row, col) cells."""
    features = [{'type': 'Feature', 'properties': {'id': k},
                 'geometry': {'type': 'Point', 'coordinates': list(T * (col + 0.5, row + 0.5))}}
                for k, (row, col) in zip(ids or range(1, len(cells) + 1), cells)]
    path.write_text(json.dumps({'type': 'FeatureCollection', 'crs': crs, 'features': features}))
    return path


def file_id(path):
    """The identity a points file or MANIFEST records, computed without the code under test."""
    return {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'size': path.stat().st_size}


def go_everywhere():
    return np.full(SHAPE, tr.GO_OK, np.uint8)


@pytest.fixture
def run(tmp_path):
    """A 40 x 40 cell run for two vehicles; the second cannot cross a north-south wall."""
    blocked = go_everywhere()
    blocked[:, 20] = tr.NO_GO
    make_area(tmp_path / 'area.gpkg')
    return make_run(tmp_path / 'run', {'fast': go_everywhere(), 'blocked': blocked})


def points_args(run, area, out, n='4', inset='50', max_snap='300'):
    return ['points', '--area', str(area), '--run', str(run), '--n', n, '--inset', inset, '--max-snap', max_snap,
            '--out', str(out)]


def snapped(points):
    """(row, col) and snap distance of each point in a points file."""
    return [(rasterio.transform.rowcol(T, *f['geometry']['coordinates']), f['properties']['snap_m'])
            for f in json.loads(points.read_text())['features']]


def test_points_snap_to_cells_go_for_every_vehicle(tmp_path):
    first = go_everywhere()
    first[3:8, 3:8] = tr.NO_GO   # around point 1, which falls in cell (5, 5)
    run = make_run(tmp_path / 'run', {'a': first, 'b': go_everywhere()})
    points = tmp_path / 'points.geojson'
    assert rt.main(points_args(run, make_area(tmp_path / 'area.gpkg'), points)) == 0
    (row, col), snap_m = snapped(points)[0]
    assert first[row, col] == tr.GO_OK and sorted((abs(row - 5), abs(col - 5))) == [0, 3]
    cx, cy = T * (col + 0.5, row + 0.5)
    assert snap_m == round(float(np.hypot(cx - (W + 50), cy - (N - 50))), 1)   # from the ring point at (W+50, N-50)


def test_points_snap_to_cells_inside_the_area(tmp_path):
    go = go_everywhere()
    go[10:23, 10:23] = tr.NO_GO   # the area's cells around point 1, in cell (15, 15)
    run = make_run(tmp_path / 'run', {'v': go})
    area = make_area(tmp_path / 'area.gpkg', box(W + 100, N - 300, W + 300, N - 100))   # rows and cols 10-29
    points = tmp_path / 'points.geojson'
    assert rt.main(points_args(run, area, points)) == 0
    (row, col), _ = snapped(points)[0]
    # the nearest Go cell is outside the area, 6 cells west or north; inside, 8 cells south or east
    assert min(row, col) >= 10 and sorted((abs(row - 15), abs(col - 15))) == [0, 8]
    assert rt.main(points_args(run, area, tmp_path / 'perimeter.geojson', inset='0')) == 0   # ring on the edge


def test_bad_inputs_are_refused(run, tmp_path):
    area, points = tmp_path / 'area.gpkg', tmp_path / 'points.geojson'
    for bad in ({'n': '1'}, {'max_snap': 'inf'}, {'max_snap': '-1'}, {'inset': 'nan'}, {'inset': '-50'}):
        with pytest.raises(SystemExit):
            rt.main(points_args(run, area, points, **bad))
        assert not points.exists()
    wgs84 = make_area(tmp_path / 'wgs84.gpkg', box(15.0, 58.0, 15.1, 58.1), crs='EPSG:4326')
    with pytest.raises(ValueError, match='EPSG:3006'):
        rt.main(points_args(run, wgs84, points))
    assert rt.main(points_args(run, area, points)) == 0
    with pytest.raises(FileExistsError):
        rt.main(points_args(run, area, points))
    for name, bad, message in (
            ('ids.geojson', make_points(tmp_path / 'ids.geojson', [(5, 5), (5, 30)], ids=[1, 3]), 'ids must run'),
            ('crs.geojson', make_points(tmp_path / 'crs.geojson', [(5, 5), (5, 30)], crs=None), 'EPSG:3006'),
            ('off.geojson', make_points(tmp_path / 'off.geojson', [(5, 5), (-1, 5)]), 'point 2 .* outside')):
        with pytest.raises(ValueError, match=message):
            rt.main(['routes', '--run', str(run), '--points', str(bad), '--out', str(tmp_path / name[:-8])])
    shift = from_origin(W + 10, N, 10, 10)
    shifted_speed = make_run(tmp_path / 'shifted_speed', {'v': go_everywhere()}, speed_transform=shift)
    shifted_go = make_run(tmp_path / 'shifted_go', {'v': go_everywhere()})
    write(shifted_go / 'go_v.tif', go_everywhere(), 255, shift)
    for step in ('routes', 'current'):
        for shifted in (shifted_speed, shifted_go):
            with pytest.raises(ValueError, match='differs'):
                rt.main([step, '--run', str(shifted), '--points', str(points),
                         '--out', str(tmp_path / f'{step}-{shifted.name}')])


def test_a_points_file_that_cannot_be_written_is_not_left_behind(run, tmp_path, monkeypatch):
    monkeypatch.setattr(rt, 'git_sha', lambda: float('nan'))   # not JSON-compliant
    points = tmp_path / 'points.geojson'
    with pytest.raises(ValueError, match='not JSON compliant'):
        rt.main(points_args(run, tmp_path / 'area.gpkg', points))
    assert not points.exists()


def test_a_walled_in_point_is_named_isolated(tmp_path):
    go = go_everywhere()
    go[9:14, 9:14] = tr.NO_GO
    go[11, 11] = tr.GO_OK   # point 2 sits on a one-cell island
    run = make_run(tmp_path / 'run', {'v': go})
    points = make_points(tmp_path / 'points.geojson', [(2, 2), (11, 11), (30, 30)])
    for step in ('routes', 'current'):
        out = tmp_path / step
        assert rt.main([step, '--run', str(run), '--points', str(points), '--out', str(out)]) == 0
        summary = json.loads((out / 'MANIFEST.json').read_text())['summary']['v']
        assert summary['isolated'] == [2] and (summary['pairs'], summary['reachable']) == (3, 1)


def test_end_to_end_points_then_routes(run, tmp_path):
    points = tmp_path / 'points.geojson'
    assert rt.main(points_args(run, tmp_path / 'area.gpkg', points)) == 0
    collection = json.loads(points.read_text())
    assert [f['properties']['id'] for f in collection['features']] == [1, 2, 3, 4]
    assert collection['properties'] == {'n': 4, 'inset_m': 50.0, 'max_snap_m': 300.0,
                                        'reference_run': file_id(run / 'MANIFEST.json'),
                                        'area': file_id(tmp_path / 'area.gpkg'), 'git_sha': rt.git_sha()}
    out = tmp_path / 'routes'
    argv = ['routes', '--run', str(run), '--points', str(points), '--out', str(out)]
    assert rt.main(argv) == 0
    fast = json.loads((out / 'times_fast.json').read_text())['minutes']
    assert all(fast[i][i] == 0.0 for i in range(4))
    assert all(fast[i][j] == fast[j][i] and fast[i][j] > 0 for i in range(4) for j in range(4) if i != j)
    blocked = json.loads((out / 'times_blocked.json').read_text())['minutes']
    assert blocked[0][1] is None and blocked[0][3] is not None   # points 1-2 sit across the wall, 1-4 do not
    assert len(json.loads((out / 'routes_fast.geojson').read_text())['features']) == 6
    manifest = json.loads((out / 'MANIFEST.json').read_text())
    assert manifest['argv'] == argv and 'only Go cells' in manifest['method']
    assert manifest['inputs'] == {'run_manifest': file_id(run / 'MANIFEST.json'), 'points': file_id(points)}
    pairs = [fast[i][j] for i in range(4) for j in range(i + 1, 4)]   # four sides, two longer diagonals
    assert manifest['summary']['fast'] == {'pairs': 6, 'reachable': 6, 'isolated': [], 'minutes': {
        'min': min(pairs), 'median': round(float(np.median(pairs)), 2), 'max': max(pairs)}}
    assert manifest['summary']['blocked']['reachable'] == 2 and manifest['summary']['blocked']['isolated'] == []
    with pytest.raises(FileExistsError):
        rt.main(argv)


def strip(costs):
    """A 3-row grid where only the middle row conducts, with the given crossing times."""
    cost = np.full((3, len(costs)), np.inf)
    cost[1] = costs
    return cost


def test_a_corridor_conducts_like_its_least_time():
    """In series, the resistance is the sum of the edges' mean crossing times: the least time."""
    cost = strip([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    current, seconds = rt.pairwise_current(cost, [(1, 0), (1, 5)])
    assert seconds[0][1] == pytest.approx(1.5 + 2.5 + 3.5 + 4.5 + 5.5) and seconds[0][0] == 0.0
    route = rt.least_time_routes(cost, [(1, 0), (1, 5)], T)[0]
    assert seconds[0][1] == pytest.approx(60 * route['minutes'], abs=0.6)   # minutes keep two decimals
    assert current[1].tolist() == pytest.approx([1.0] * 6)   # 1 A through every cell, the ends included
    assert np.isnan(current[[0, 2]]).all()
    diagonal = np.where(np.eye(4, dtype=bool), 2.0, np.inf)
    assert rt.pairwise_current(diagonal, [(0, 0), (3, 3)])[1][0][1] == pytest.approx(3 * 2.0 * np.sqrt(2))


def test_points_on_one_cell_have_no_resistance():
    current, seconds = rt.pairwise_current(strip([1.0, 1.0, 1.0]), [(1, 1), (1, 1)])
    assert seconds[0][1] == 0.0 and current[1].tolist() == [0.0, 1.0, 0.0]


def test_parallel_corridors_conduct_better_than_one():
    open_grid = np.ones((5, 5))
    walled = open_grid.copy()
    walled[:4, 2] = np.inf   # one gap left, in the bottom row
    ends = [(2, 0), (2, 4)]
    r_open, r_walled = (rt.pairwise_current(c, ends)[1][0][1] for c in (open_grid, walled))
    assert 0 < r_open < 4.0   # the straight least time
    assert r_open < r_walled < 4 * np.sqrt(2)   # the least time through the gap: four diagonal steps


def dense_reference(cost, cells):
    """Effective resistance and summed cell current from the minimum-norm solve of a Laplacian built cell by cell.

    lstsq, not pinv: numpy 2.5.5's pinv returns results quantized to about 1e-4 on Linux x86-64, while lstsq
    gives the same minimum-norm solution to round-off there (CI run 50912186984, test (3.12))."""
    index = {cell: k for k, cell in enumerate(zip(*np.nonzero(np.isfinite(cost))))}
    laplacian = np.zeros((len(index), len(index)))
    links = []
    for (r, c), k in index.items():
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                m = index.get((r + dr, c + dc))
                if m is not None and (dr, dc) != (0, 0):
                    g = 1 / ((cost[r, c] + cost[r + dr, c + dc]) / 2 * np.hypot(dr, dc))
                    laplacian[k, m] -= g
                    laplacian[k, k] += g
                    links.append((k, m, g))
    resistance, through = {}, np.zeros(len(index))
    for x, i in enumerate(cells):
        for j in cells[x + 1:]:
            injected = np.zeros(len(index))
            injected[index[i]], injected[index[j]] = 1, -1
            v = np.linalg.lstsq(laplacian, injected, rcond=None)[0]
            resistance[i, j] = v[index[i]] - v[index[j]]
            pair = np.abs(injected)
            for k, m, g in links:   # each link twice, once from each end
                pair[k] += abs(g * (v[k] - v[m]))
            through += pair / 2
    current = np.full(cost.shape, np.nan)
    for cell, k in index.items():
        current[cell] = through[k]
    return resistance, current


def test_the_sparse_solve_matches_a_dense_reference():
    cost = np.random.default_rng(7).uniform(1, 5, (6, 7))
    for hole in ((1, 1), (2, 4), (4, 2), (3, 5)):
        cost[hole] = np.inf
    cells = [(0, 0), (5, 6), (3, 0), (0, 6)]
    current, seconds = rt.pairwise_current(cost, cells)
    resistance, reference = dense_reference(cost, cells)
    assert all(seconds[i][j] == pytest.approx(resistance[cells[i], cells[j]], rel=1e-9)
               for i in range(4) for j in range(i + 1, 4))
    assert np.allclose(current, reference, equal_nan=True, rtol=1e-9)


def test_points_in_separate_parts_or_on_impassable_cells_are_not_connected():
    cost = np.full((5, 9), np.inf)
    cost[1, 0:3] = cost[1, 5:9] = 1.0   # two islands
    cells = [(1, 0), (1, 2), (1, 5), (1, 8), (3, 3), (3, 3)]   # the last two share an impassable cell
    current, seconds = rt.pairwise_current(cost, cells)
    assert seconds[0][1] == pytest.approx(2.0) and seconds[2][3] == pytest.approx(3.0)
    assert all(seconds[i][j] is None for i, j in ((0, 2), (1, 3), (0, 4), (3, 4), (4, 5)))
    assert rt.isolated(seconds) == [5, 6] and np.isnan(current[3, 3])
    assert current[1, 0:3].tolist() == pytest.approx([1.0] * 3) and current[1, 5:9].tolist() == pytest.approx([1.0] * 4)


def test_on_one_corridor_the_resistance_is_the_route_time(tmp_path):
    go = np.full(SHAPE, tr.NO_GO, np.uint8)
    go[7, 3:31] = tr.GO_OK
    run = make_run(tmp_path / 'run', {'v': go})
    points = make_points(tmp_path / 'points.geojson', [(7, 3), (7, 30)])
    for step in ('routes', 'current'):
        assert rt.main([step, '--run', str(run), '--points', str(points), '--out', str(tmp_path / step)]) == 0
    resistance = json.loads((tmp_path / 'current' / 'resistance_v.json').read_text())['minutes']
    assert resistance == json.loads((tmp_path / 'routes' / 'times_v.json').read_text())['minutes'] == [
        [0.0, 0.45], [0.45, 0.0]]   # 27 steps of one second


def test_end_to_end_points_then_current(run, tmp_path):
    points = tmp_path / 'points.geojson'
    assert rt.main(points_args(run, tmp_path / 'area.gpkg', points)) == 0
    assert rt.main(['routes', '--run', str(run), '--points', str(points), '--out', str(tmp_path / 'routes')]) == 0
    out = tmp_path / 'current'
    argv = ['current', '--run', str(run), '--points', str(points), '--out', str(out)]
    assert rt.main(argv) == 0
    manifest = json.loads((out / 'MANIFEST.json').read_text())
    for name in ('fast', 'blocked'):
        resistance = json.loads((out / f'resistance_{name}.json').read_text())['minutes']
        with rasterio.open(out / f'current_{name}.tif') as src:
            assert manifest['summary'][name]['max_current_a'] == round(float(np.nanmax(src.read(1))), 3) > 0
        times = json.loads((tmp_path / 'routes' / f'times_{name}.json').read_text())['minutes']
        assert all(resistance[i][i] == 0.0 for i in range(4))
        for i in range(4):
            for j in range(4):
                assert resistance[i][j] == resistance[j][i] and (resistance[i][j] is None) == (times[i][j] is None)
                assert resistance[i][j] is None or resistance[i][j] <= times[i][j]
    with rasterio.open(out / 'current_blocked.tif') as src:
        blocked = src.read(1)
    assert np.isnan(blocked[:, 20]).all() and np.nanmin(blocked) >= 0 and np.nanmax(blocked) > 0
    assert manifest['inputs'] == {'run_manifest': file_id(run / 'MANIFEST.json'), 'points': file_id(points)}
    assert manifest['argv'] == argv and 'Circuitscape pairwise' in manifest['method']
    assert set(manifest['files']) == {f'{kind}_{name}.{ext}' for name in ('fast', 'blocked')
                                      for kind, ext in (('current', 'tif'), ('resistance', 'json'))}
    assert (manifest['summary']['blocked']['pairs'], manifest['summary']['blocked']['reachable']) == (6, 2)
    assert manifest['summary']['fast']['isolated'] == [] and manifest['summary']['fast']['reachable'] == 6
    with pytest.raises(FileExistsError):
        rt.main(argv)


def dense_wall(cost, sources, block, radius):
    """The wall step's summed current from one dense solve per tile, written without the code under test."""
    height, width = cost.shape
    total = np.zeros(cost.shape)
    for r in range(0, height, block):
        for c in range(0, width, block):
            bottom, right = min(r + block, height), min(c + block, width)
            cells = [(i, j) for i in range(r, bottom) for j in range(c, right) if sources[i, j]]
            if not cells:
                continue
            centre = ((r + bottom - 1) / 2, (c + right - 1) / 2)
            target = min(cells, key=lambda q: (q[0] - centre[0]) ** 2 + (q[1] - centre[1]) ** 2)
            inside = lambda q: (0 <= q[0] < height and 0 <= q[1] < width and np.isfinite(cost[q])
                                and (q[0] - target[0]) ** 2 + (q[1] - target[1]) ** 2 <= radius ** 2)
            part, stack = {target}, [target]
            while stack:   # the target's connected part, 8-neighbours
                i, j = stack.pop()
                for q in ((i + di, j + dj) for di in (-1, 0, 1) for dj in (-1, 0, 1)):
                    if q not in part and inside(q):
                        part.add(q)
                        stack.append(q)
            order = sorted(part)
            index = {q: k for k, q in enumerate(order)}
            laplacian, links = np.zeros((len(order), len(order))), []
            for (i, j), k in index.items():
                for q in ((i + di, j + dj) for di in (-1, 0, 1) for dj in (-1, 0, 1) if (di, dj) != (0, 0)):
                    if q in index:
                        g = 1 / ((cost[i, j] + cost[q]) / 2 * np.hypot(q[0] - i, q[1] - j))
                        laplacian[k, index[q]] -= g
                        laplacian[k, k] += g
                        links.append((k, index[q], g))
            injected = np.array([len(cells) if sources[q] and q != target else 0.0 for q in order])
            injected[index[target]] = -injected.sum()
            v = np.linalg.lstsq(laplacian, injected, rcond=None)[0]
            through = np.abs(injected)
            for k, m, g in links:   # each link twice, once from each end
                through[k] += abs(g * (v[k] - v[m]))
            for q, k in index.items():
                total[q] += through[k] / 2
    return np.where(np.isfinite(cost), total, np.nan)


@pytest.mark.parametrize('block, radius', [(1, 20), (3, 2), (4, 3)])
def test_the_wall_step_matches_a_dense_reference(block, radius):
    cost = np.random.default_rng(11).uniform(1, 5, (7, 8))
    for hole in ((1, 1), (2, 5), (5, 2), (4, 6), (6, 0)):
        cost[hole] = np.inf
    sources = np.isfinite(cost)
    sources[3, 3] = False   # a passable cell that is no source
    current = rt.wall_current(cost, sources, rt.block_targets(sources, block), radius)
    assert np.allclose(current, dense_wall(cost, sources, block, radius), rtol=1e-9, equal_nan=True)


def test_one_window_conserves_current():
    """Every source of a strip drains through the cells between it and the target."""
    cost = strip([1.0, 2.0, 1.0, 3.0, 1.0])
    rows, cols, through = rt.window_current(cost, np.isfinite(cost), (1, 0), 10, 2)
    assert (rows, cols) == (slice(0, 3), slice(0, 5))
    assert through[1].tolist() == pytest.approx([8.0, 8.0, 6.0, 4.0, 2.0]) and not through[[0, 2]].any()


def test_the_radius_limits_the_window():
    cost = strip([1.0] * 11)
    rows, cols, through = rt.window_current(cost, np.isfinite(cost), (1, 5), 3, 1)
    assert (cols.start, cols.stop) == (2, 9) and through[1].tolist() == pytest.approx([1, 2, 3, 6, 3, 2, 1])


def test_targets_are_the_source_cells_nearest_each_tile_centre():
    sources = np.ones((4, 5), bool)
    sources[1, 1] = False   # the first tile's centre
    sources[3, 3:] = False   # an empty tile
    assert rt.block_targets(sources, 3) == [((0, 1), 8), ((1, 3), 6), ((3, 1), 3)]


def test_without_barriers_the_normalized_current_is_one():
    """Current depends on resistances only through their ratios, so a uniform surface is its own flow potential."""
    sources = np.ones((9, 9), bool)
    targets = rt.block_targets(sources, 3)
    current = rt.wall_current(np.full((9, 9), 2.5), sources, targets, 4)
    assert np.allclose(current / rt.wall_current(np.ones((9, 9)), sources, targets, 4), 1.0, rtol=1e-12)


def test_a_wall_with_a_gap_channels_and_impedes():
    cost = np.ones((9, 9))
    cost[:8, 4] = np.inf   # a wall with one gap, in the bottom row
    sources = np.isfinite(cost)
    targets = rt.block_targets(sources, 3)
    normalized = rt.wall_current(cost, sources, targets, 6) / rt.wall_current(np.ones((9, 9)), sources, targets, 6)
    assert np.isnan(normalized[:8, 4]).all() and normalized[8, 4] > 1 and np.nanmin(normalized) < 1


def test_the_windows_shared_out_over_processes_give_the_same_sum():
    cost = np.random.default_rng(5).uniform(1, 5, (12, 12))
    cost[4:8, 6] = np.inf
    sources = np.isfinite(cost)
    targets = rt.block_targets(sources, 3)
    assert np.allclose(rt.wall_current(cost, sources, targets, 5, workers=2),
                       rt.wall_current(cost, sources, targets, 5), rtol=1e-12, equal_nan=True)


def read_tif(path):
    with rasterio.open(path) as src:
        return src.read(1)


def test_end_to_end_wall(run, tmp_path):
    out = tmp_path / 'wall'
    argv = ['wall', '--run', str(run), '--radius', '100', '--block', '5', '--out', str(out)]
    for bad in (['--radius', '5'], ['--radius', 'inf'], ['--block', '0'], ['--workers', '0']):
        with pytest.raises(SystemExit):
            rt.main(argv[:-2] + bad + ['--out', str(out)])
    assert not out.exists()
    assert rt.main(argv) == 0
    manifest = json.loads((out / 'MANIFEST.json').read_text())
    assert manifest['inputs'] == {'run_manifest': file_id(run / 'MANIFEST.json')} and manifest['argv'] == argv
    assert manifest['parameters'] == {'radius_m': 100.0, 'radius_cells': 10, 'block_cells': 5, 'block_m': 50.0,
                                      'workers': 1}
    assert set(manifest['files']) == {f'wall_{kind}_{name}.tif' for kind in ('current', 'flow_potential', 'normalized')
                                      for name in ('fast', 'blocked')}
    current, flow, blocked, fast = (read_tif(out / f'wall_{kind}_{name}.tif') for kind, name in (
        ('current', 'blocked'), ('flow_potential', 'blocked'), ('normalized', 'blocked'), ('normalized', 'fast')))
    assert np.isnan(blocked[:, 20]).all() and np.isfinite(np.delete(blocked, 20, axis=1)).all()
    assert np.isfinite(flow).all()   # the flow potential crosses the wall
    assert np.allclose(blocked, current / flow, rtol=1e-5, equal_nan=True)
    assert np.nanmin(blocked) < 1 < np.nanmax(blocked)   # impeded and channelled cells beside the wall
    assert np.allclose(fast, 1.0, rtol=1e-5)   # no barriers: the fast vehicle's surface is uniform
    assert manifest['summary']['fast']['targets'] == 64 and manifest['summary']['blocked']['sources'] == 40 * 39
    with pytest.raises(FileExistsError):
        rt.main(argv)


def test_the_flow_potential_stays_inside_the_area(tmp_path):
    """Cells outside the run's area carry no current in either surface."""
    directory = tmp_path / 'run'
    directory.mkdir()
    ground = np.zeros(SHAPE, np.uint8)
    ground[:, 30:] = tr.OUTSIDE
    write(directory / 'ground.tif', ground, 255)
    go = np.where(ground == tr.OUTSIDE, tr.OUTSIDE, tr.GO_OK).astype(np.uint8)
    go[5:35, 15] = tr.NO_GO
    write(directory / 'speed_kmh_v.tif', np.where(go == tr.GO_OK, 36.0, np.nan).astype(np.float32), np.nan)
    write(directory / 'go_v.tif', go, 255)
    (directory / 'MANIFEST.json').write_text('{}')
    out = tmp_path / 'wall'
    assert rt.main(['wall', '--run', str(directory), '--radius', '120', '--block', '5', '--out', str(out)]) == 0
    flow = read_tif(out / 'wall_flow_potential_v.tif')
    assert np.isnan(flow[:, 30:]).all() and np.isfinite(flow[:, :30]).all()


def test_a_vehicle_with_no_passable_cell_gets_empty_maps(tmp_path):
    run = make_run(tmp_path / 'run', {'stuck': np.full(SHAPE, tr.NO_GO, np.uint8), 'v': go_everywhere()})
    out = tmp_path / 'wall'
    assert rt.main(['wall', '--run', str(run), '--radius', '100', '--block', '5', '--workers', '2',
                    '--out', str(out)]) == 0
    summary = json.loads((out / 'MANIFEST.json').read_text())['summary']
    assert summary['stuck'] == {'targets': 0, 'sources': 0, 'normalized_percentiles': None}
    assert np.isnan(read_tif(out / 'wall_current_stuck.tif')).all()
    assert np.isnan(read_tif(out / 'wall_normalized_stuck.tif')).all()
    assert not read_tif(out / 'wall_flow_potential_stuck.tif').any()   # the uniform surface conducts, but no window
    assert summary['v']['normalized_percentiles'] == {'p5': 1.0, 'p50': 1.0, 'p95': 1.0}
