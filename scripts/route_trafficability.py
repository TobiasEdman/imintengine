#!/usr/bin/env python3
"""Least-time routes over a trafficability run (scripts/build_trafficability.py).

Two steps, so every year and vehicle uses the same points:

  points  N points spread evenly along a ring --inset metres inside the area's perimeter, starting
          at its northernmost vertex and going clockwise, each snapped to the nearest cell that is
          Go for every vehicle in a reference run (at most --max-snap metres away).
  routes  For one run, the least-time route between every pair of points, per vehicle: 8-connected
          cells (scikit-image MCP_Geometric), each costing the time to cross it at the run's speed.
          A cell that is not Go (No-Go, water, deep peat, developed land, no data) cannot be
          entered, so a pair can be unreachable. The cost is symmetric: A to B equals B to A.

Writes routes_<vehicle>.geojson (LineStrings in EPSG:3006 with minutes and length), times_<vehicle>.json
(the minute matrix, null where unreachable), the points and MANIFEST.json. The output directory must
not exist.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from imint.inference.lclu import public_identity, write_json
from imint.sealed_io import file_identity
from scripts.build_trafficability import CELL_M, GO_OK, area_mask, git_sha, read_grid

CRS = {'type': 'name', 'properties': {'name': 'urn:ogc:def:crs:EPSG::3006'}}


def perimeter_points(area, n: int, inset: float) -> list[tuple[float, float]]:
    """n points evenly spaced along the ring `inset` m inside the area's largest part, clockwise from north."""
    from shapely.geometry import LineString, Polygon
    from shapely.geometry.polygon import orient

    ring = area.buffer(-inset)
    if ring.is_empty:
        raise ValueError(f'the area has no interior {inset} m inside its perimeter')
    part = max(getattr(ring, 'geoms', [ring]), key=lambda g: g.area)
    coords = list(orient(Polygon(part.exterior), sign=-1.0).exterior.coords)[:-1]   # clockwise
    start = max(range(len(coords)), key=lambda k: (coords[k][1], -coords[k][0]))
    line = LineString(coords[start:] + coords[:start + 1])
    return [(p.x, p.y) for p in (line.interpolate(k * line.length / n) for k in range(n))]


def snap(points, transform, passable: np.ndarray, max_m: float) -> list[tuple[int, int]]:
    """The nearest passable cell (row, col) to each point; refuses a point farther than max_m."""
    from rasterio.transform import rowcol
    from scipy.ndimage import distance_transform_edt

    if not passable.any():
        raise ValueError('no passable cell to snap to')
    _, (rows, cols) = distance_transform_edt(~passable, return_indices=True)
    cells = []
    for k, (x, y) in enumerate(points, 1):
        row, col = rowcol(transform, x, y)
        if not (0 <= row < passable.shape[0] and 0 <= col < passable.shape[1]):
            raise ValueError(f'point {k} ({x:.0f}, {y:.0f}) is outside the grid')
        near = int(rows[row, col]), int(cols[row, col])
        if CELL_M * np.hypot(near[0] - row, near[1] - col) > max_m:
            raise ValueError(f'point {k}: no passable cell within {max_m} m')
        cells.append(near)
    return cells


def crossing_seconds(speed_kmh: np.ndarray, go: np.ndarray) -> np.ndarray:
    """Seconds to cross one cell length; infinite (impassable) unless the cell is Go."""
    with np.errstate(divide='ignore', invalid='ignore'):
        seconds = CELL_M * 3.6 / speed_kmh.astype(np.float64)
    return np.where((go == GO_OK) & np.isfinite(seconds) & (seconds > 0), seconds, np.inf)


def least_time_routes(cost: np.ndarray, cells: list[tuple[int, int]], transform) -> list[dict]:
    """The least-time route between every pair of cells (i < j): minutes, km and the cell-centre path."""
    from skimage.graph import MCP_Geometric

    routes = []
    for i, start in enumerate(cells):
        graph = MCP_Geometric(cost, fully_connected=True)
        cumulative, _ = graph.find_costs([start])
        for j in range(i + 1, len(cells)):
            seconds = float(cumulative[cells[j]])
            if not (np.isfinite(cost[start]) and np.isfinite(seconds)):
                routes.append({'from': i + 1, 'to': j + 1, 'minutes': None, 'length_km': None, 'path': []})
                continue
            path = [transform * (col + 0.5, row + 0.5) for row, col in graph.traceback(cells[j])]
            steps = np.diff(np.asarray(path), axis=0)
            routes.append({'from': i + 1, 'to': j + 1, 'minutes': round(seconds / 60, 2),
                           'length_km': round(float(np.hypot(*steps.T).sum()) / 1000, 3), 'path': path})
    return routes


def vehicles(run: Path) -> list[str]:
    names = sorted(p.name[len('speed_kmh_'):-len('.tif')] for p in run.glob('speed_kmh_*.tif'))
    if not names:
        raise ValueError(f'{run}: no speed_kmh_<vehicle>.tif')
    return names


def make_points(args) -> int:
    import geopandas as gpd

    _, grid = read_grid(args.run / 'ground.tif', 255)
    passable = np.ones(grid['shape'], bool)
    for name in vehicles(args.run):
        go, _ = read_grid(args.run / f'go_{name}.tif', 255, grid)
        passable &= go == GO_OK
    frame = gpd.read_file(args.area)
    if frame.crs is None or frame.crs.to_epsg() != 3006:
        raise ValueError(f'{args.area}: expected EPSG:3006, got {frame.crs}')
    passable &= area_mask(args.area, grid)
    cells = snap(perimeter_points(frame.union_all(), args.n, args.inset), grid['transform'], passable, args.max_snap)
    features = [{'type': 'Feature', 'properties': {'id': k},
                 'geometry': {'type': 'Point', 'coordinates': list(grid['transform'] * (col + 0.5, row + 0.5))}}
                for k, (row, col) in enumerate(cells, 1)]
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.write_text(json.dumps({'type': 'FeatureCollection', 'crs': CRS, 'features': features,
                                    'properties': {'n': args.n, 'inset_m': args.inset, 'reference_run': str(args.run),
                                                   'git_sha': git_sha()}}, indent=1) + '\n')
    print(f'{args.out}: {len(features)} points')
    return 0


def make_routes(args) -> int:
    from rasterio.transform import rowcol

    _, grid = read_grid(args.run / 'ground.tif', 255)
    points = json.loads(args.points.read_text())['features']
    if [f['properties']['id'] for f in points] != list(range(1, len(points) + 1)):
        raise ValueError(f'{args.points}: point ids must run 1..n')
    cells = [rowcol(grid['transform'], *f['geometry']['coordinates']) for f in points]
    args.out.mkdir(parents=True)   # never reused or overwritten
    files, summary = {}, {}
    for name in vehicles(args.run):
        speed, _ = read_grid(args.run / f'speed_kmh_{name}.tif', np.nan, grid)
        go, _ = read_grid(args.run / f'go_{name}.tif', 255, grid)
        routes = least_time_routes(crossing_seconds(speed, go), cells, grid['transform'])
        n = len(cells)
        matrix = [[0.0 if i == j else None for j in range(n)] for i in range(n)]
        for r in routes:
            matrix[r['from'] - 1][r['to'] - 1] = matrix[r['to'] - 1][r['from'] - 1] = r['minutes']
        collection = {'type': 'FeatureCollection', 'crs': CRS, 'features': [
            {'type': 'Feature', 'properties': {k: r[k] for k in ('from', 'to', 'minutes', 'length_km')},
             'geometry': {'type': 'LineString', 'coordinates': [list(p) for p in r['path']]}}
            for r in routes if r['minutes'] is not None]}
        for path, value in ((args.out / f'routes_{name}.geojson', collection),
                            (args.out / f'times_{name}.json', {'points': list(range(1, n + 1)), 'minutes': matrix})):
            write_json(path, value)
            files[path.name] = public_identity(file_identity(path))
        minutes = [r['minutes'] for r in routes if r['minutes'] is not None]
        summary[name] = {'pairs': len(routes), 'reachable': len(minutes),
                         'minutes': ({'min': min(minutes), 'median': round(float(np.median(minutes)), 2),
                                      'max': max(minutes)} if minutes else None)}
    inputs = {'run_manifest': args.run / 'MANIFEST.json', 'points': args.points}
    write_json(args.out / 'MANIFEST.json', {
        'git_sha': git_sha(), 'argv': sys.argv[1:] if args.argv is None else args.argv,
        'produced_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'inputs': {k: {'path': str(p), **public_identity(file_identity(p))} for k, p in inputs.items()},
        'method': 'least time, 8-connected (skimage MCP_Geometric); a cell costs 10 m / speed; only Go cells '
                  'can be entered; symmetric', 'summary': summary, 'files': files})
    print(json.dumps(summary, indent=1))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    steps = parser.add_subparsers(dest='step', required=True)
    points = steps.add_parser('points', help='place the points once, from a reference run')
    points.add_argument('--area', type=Path, required=True, help='area polygon(s), EPSG:3006')
    points.add_argument('--run', type=Path, required=True, help='reference build_trafficability run')
    points.add_argument('--n', type=int, default=8)
    points.add_argument('--inset', type=float, default=200.0, help='metres inside the perimeter')
    points.add_argument('--max-snap', type=float, default=300.0, help='metres to the nearest passable cell')
    points.add_argument('--out', type=Path, required=True, help='new points GeoJSON')
    routes = steps.add_parser('routes', help='least-time routes between every pair of points, per vehicle')
    routes.add_argument('--run', type=Path, required=True, help='build_trafficability run')
    routes.add_argument('--points', type=Path, required=True)
    routes.add_argument('--out', type=Path, required=True, help='new output directory')
    args = parser.parse_args(argv)
    args.argv = argv
    if args.step == 'points' and args.n < 2:
        parser.error('--n must be at least 2')
    return make_points(args) if args.step == 'points' else make_routes(args)


if __name__ == '__main__':
    sys.exit(main())
