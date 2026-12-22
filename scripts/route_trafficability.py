#!/usr/bin/env python3
"""Least-time routes and circuit-theory current over a trafficability run (scripts/build_trafficability.py).

Four steps; routes and current use the same points for every year and vehicle:

  points  N points spread evenly along a ring --inset metres inside the area's perimeter, starting
          at its northernmost vertex and going clockwise, each snapped to the cell nearest its own
          cell that lies inside the area and is Go for every vehicle in a reference run. The snap
          distance, from the ring point to the snapped cell's centre, is at most --max-snap metres
          and is recorded per point with the reference run and the area.
  routes  For one run, the least-time route between every pair of points, per vehicle: 8-connected
          cells (scikit-image MCP_Geometric), each costing the time to cross it at the run's speed.
          A cell that is not Go (No-Go, water, deep peat, developed land, no data) cannot be
          entered, so a pair can be unreachable. The cost is symmetric: A to B equals B to A.
  current Circuitscape's pairwise mode (McRae et al. 2008, Ecology 89:2712) on the same network: the
          passable cells as resistors, a cell's resistance its crossing time, an edge's the mean of its
          two cells times the step length (the routes' edge cost, so one corridor's resistance is its
          least time). 1 A flows from each point to each other point it is connected to; the current
          through a cell, summed over the pairs, shows where movement concentrates, and the effective
          resistance is at most the least time, lower where parallel corridors exist.
  wall    Wall-to-wall connectivity in the manner of Omniscape (McRae et al. 2016; Landau et al. 2021,
          JOSS 6:2829), without chosen points: a circular window of --radius metres around each
          --block x --block tile; every passable cell in the window connected to the tile's target
          (its passable cell nearest the tile centre) injects as many amperes as the tile has passable
          cells, all drained at the target. The current is summed over the windows, the same is done
          on a uniform surface over the whole area (the flow potential: geometry alone), and their
          ratio, the normalized current, is above 1 where movement is channelled and below 1 where it
          is impeded.

routes writes routes_<vehicle>.geojson (LineStrings in EPSG:3006 with minutes and length) and
times_<vehicle>.json (the minute matrix: 0 on the diagonal, null where unreachable); current writes
current_<vehicle>.tif (amperes summed over the pairs, NaN where impassable) and resistance_<vehicle>.json
(the effective resistance in minutes, laid out like the times); wall writes wall_current_<vehicle>.tif,
wall_flow_potential_<vehicle>.tif and wall_normalized_<vehicle>.tif (NaN where impassable). Each writes a
MANIFEST.json; for routes and current its summary names the points that reach no other point. No step
overwrites an output.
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
from scripts.build_trafficability import (CELL_M, GO_OK, OUTSIDE, area_mask, git_sha, read_area, read_grid,
                                         write_tif)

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


def grid_cell(transform, shape: tuple[int, int], k: int, x: float, y: float) -> tuple[int, int]:
    """The (row, col) holding point k. A point off the grid is refused: a negative index would wrap."""
    from rasterio.transform import rowcol

    row, col = rowcol(transform, x, y)
    if not (0 <= row < shape[0] and 0 <= col < shape[1]):
        raise ValueError(f'point {k} ({x:.0f}, {y:.0f}) is outside the grid')
    return int(row), int(col)


def snap(points, transform, passable: np.ndarray,
         max_m: float) -> list[tuple[tuple[int, int], tuple[float, float], float]]:
    """The passable cell (row, col) nearest each point's cell, its centre and the metres from the point
    to that centre; refuses a point whose snapped centre is farther than max_m."""
    from scipy.ndimage import distance_transform_edt

    if not passable.any():
        raise ValueError('no passable cell to snap to')
    _, (rows, cols) = distance_transform_edt(~passable, return_indices=True)
    snapped = []
    for k, (x, y) in enumerate(points, 1):
        row, col = grid_cell(transform, passable.shape, k, x, y)
        near = int(rows[row, col]), int(cols[row, col])
        cx, cy = transform * (near[1] + 0.5, near[0] + 0.5)
        metres = float(np.hypot(cx - x, cy - y))
        if metres > max_m:
            raise ValueError(f'point {k}: no passable cell within {max_m} m')
        snapped.append((near, (cx, cy), metres))
    return snapped


def crossing_seconds(speed_kmh: np.ndarray, go: np.ndarray) -> np.ndarray:
    """Seconds to cross one cell length; infinite (impassable) unless the cell is Go with a positive speed."""
    with np.errstate(divide='ignore', invalid='ignore'):
        seconds = CELL_M * 3.6 / speed_kmh.astype(np.float64)
    return np.where((go == GO_OK) & (seconds > 0), seconds, np.inf)   # a NaN speed compares False


def least_time_routes(cost: np.ndarray, cells: list[tuple[int, int]], transform) -> list[dict]:
    """The least-time route between every pair of cells (i < j): minutes, km and the cell-centre path."""
    from skimage.graph import MCP_Geometric

    routes = []
    for i, start in enumerate(cells[:-1]):
        ends = cells[i + 1:]
        cumulative = None
        if np.isfinite(cost[start]):   # an impassable start reaches nothing
            graph = MCP_Geometric(cost, fully_connected=True)
            cumulative, _ = graph.find_costs([start], ends=ends, find_all_ends=True)   # stops once all are settled
        for j, end in enumerate(ends, i + 1):
            seconds = np.inf if cumulative is None else float(cumulative[end])
            if not np.isfinite(seconds):
                routes.append({'from': i + 1, 'to': j + 1, 'minutes': None, 'length_km': None, 'path': []})
                continue
            path = [transform * (col + 0.5, row + 0.5) for row, col in graph.traceback(end)]
            steps = np.diff(np.asarray(path), axis=0)
            routes.append({'from': i + 1, 'to': j + 1, 'minutes': round(seconds / 60, 2),
                           'length_km': round(float(np.hypot(*steps.T).sum()) / 1000, 3), 'path': path})
    return routes


# The four neighbour directions that cover every 8-connected pair once: east, south, south-east, south-west.
STEPS = ((0, 1, 1.0), (1, 0, 1.0), (1, 1, np.sqrt(2)), (1, -1, np.sqrt(2)))


def edges(cost: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every 8-connected pair of passable cells, as flat cell indices (a, b), and its conductance: 1 / (the
    mean of the two crossing times x the step in cells). That is Circuitscape's average-resistance scheme and
    the edge cost MCP_Geometric gives the routes."""
    height, width = cost.shape
    flat = np.arange(cost.size).reshape(cost.shape)
    a, b, g = [], [], []
    for dr, dc, step in STEPS:
        here = (slice(0, height - dr), slice(max(0, -dc), width - max(0, dc)))
        there = (slice(dr, height), slice(max(0, dc), width - max(0, -dc)))
        both = np.isfinite(cost[here]) & np.isfinite(cost[there])
        a.append(flat[here][both])
        b.append(flat[there][both])
        g.append(2 / ((cost[here][both] + cost[there][both]) * step))
    return np.concatenate(a), np.concatenate(b), np.concatenate(g)


def local_edges(a, b, g, keep, nodes):
    """The edges selected by `keep`, with their ends as positions in the sorted node indices `nodes`."""
    return np.searchsorted(nodes, a[keep]), np.searchsorted(nodes, b[keep]), g[keep]


def grounded_factor(ea, eb, eg, size: int, ground: int):
    """The sparse LU of a connected part's Laplacian with the ground node removed, and the kept-node mask. The
    grounded Laplacian is SPD, so the pivots stay on the diagonal with a symmetric ordering."""
    from scipy import sparse
    from scipy.sparse.linalg import splu

    off = sparse.coo_matrix((eg, (ea, eb)), shape=(size, size))
    off = (off + off.T).tocsc()
    laplacian = (sparse.diags(np.asarray(off.sum(axis=0)).ravel()) - off).tocsc()
    keep = np.ones(size, bool)
    keep[ground] = False
    return splu(laplacian[keep][:, keep], permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0.0,
                options={'SymmetricMode': True}), keep


def edge_throughput(ea, eb, eg, v, size: int) -> np.ndarray:
    """Per node, the sum of the absolute currents on its edges at potentials v (each edge counted at both ends)."""
    flow = np.abs(eg * (v[ea] - v[eb]))
    return np.bincount(ea, flow, size) + np.bincount(eb, flow, size)


def pairwise_current(cost: np.ndarray, cells: list[tuple[int, int]]):
    """Circuitscape's pairwise mode: 1 A from each point to each other point in its connected part of the
    network, solved by one sparse factorization per part, grounded at its last point. Returns the current
    through every cell summed over the pairs (NaN where impassable) and the effective resistance in seconds
    (0 on the diagonal, None between points that are not connected)."""
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components

    a, b, g = edges(cost)
    _, part = connected_components(sparse.coo_matrix((g, (a, b)), shape=(cost.size, cost.size)), directed=False)
    at = [row * cost.shape[1] + col for row, col in cells]
    n = len(cells)
    resistance = [[0.0 if i == j else None for j in range(n)] for i in range(n)]
    current = np.where(np.isfinite(cost), 0.0, np.nan).ravel()
    for label in {part[x] for x in at}:
        members = [i for i in range(n) if part[at[i]] == label and np.isfinite(cost.flat[at[i]])]
        if len(members) < 2:
            continue
        nodes = np.flatnonzero(part == label)
        ea, eb, eg = local_edges(a, b, g, part[a] == label, nodes)
        node = {i: int(np.searchsorted(nodes, at[i])) for i in members}
        factor, keep = grounded_factor(ea, eb, eg, nodes.size, node[members[-1]])   # grounded at the last point
        potential = {}   # 1 A in at the point, out at the ground
        for i in members:
            potential[i] = np.zeros(nodes.size)
            if keep[node[i]]:
                injected = np.zeros(nodes.size)
                injected[node[i]] = 1.0
                potential[i][keep] = factor.solve(injected[keep])
        for x, i in enumerate(members):
            for j in members[x + 1:]:
                v = potential[i] - potential[j]   # superposition: 1 A in at i, out at j
                resistance[i][j] = resistance[j][i] = float(v[node[i]] - v[node[j]])
                through = edge_throughput(ea, eb, eg, v, nodes.size)
                np.add.at(through, [node[i], node[j]], 1.0)   # the injected and the extracted ampere
                current[nodes] += through / 2   # every ampere through a cell is counted going in and out
    return current.reshape(cost.shape), resistance


def block_targets(sources: np.ndarray, block: int) -> list[tuple[tuple[int, int], int]]:
    """Per block x block tile with a source cell: the target (its source cell nearest the tile centre, the
    first in row order on a tie) and the tile's number of source cells, its strength."""
    targets = []
    for r in range(0, sources.shape[0], block):
        for c in range(0, sources.shape[1], block):
            tile = sources[r:r + block, c:c + block]
            rows, cols = np.nonzero(tile)
            if rows.size:
                k = int(np.argmin((rows - (tile.shape[0] - 1) / 2) ** 2 + (cols - (tile.shape[1] - 1) / 2) ** 2))
                targets.append(((r + int(rows[k]), c + int(cols[k])), rows.size))
    return targets


def window_current(cost: np.ndarray, sources: np.ndarray, target: tuple[int, int], radius: int, strength: int):
    """One moving window: every source cell within `radius` cells of the target and connected to it injects
    `strength` A, all drained at the target. Returns the window's (rows, cols) slices and the current through
    each of its cells (0 outside the target's connected part)."""
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components

    (r0, c0), (height, width) = target, cost.shape
    rows = slice(max(0, r0 - radius), min(height, r0 + radius + 1))
    cols = slice(max(0, c0 - radius), min(width, c0 + radius + 1))
    y, x = np.ogrid[rows, cols]
    window = np.where((y - r0) ** 2 + (x - c0) ** 2 <= radius ** 2, cost[rows, cols], np.inf)
    a, b, g = edges(window)
    _, part = connected_components(sparse.coo_matrix((g, (a, b)), shape=(window.size, window.size)), directed=False)
    at = (r0 - rows.start) * window.shape[1] + (c0 - cols.start)
    nodes = np.flatnonzero(part == part[at])   # the target's part; an impassable cell is a part of its own
    through = np.zeros(window.size)
    if nodes.size > 1:
        ea, eb, eg = local_edges(a, b, g, part[a] == part[at], nodes)
        ground = int(np.searchsorted(nodes, at))
        injected = np.where(sources[rows, cols].ravel()[nodes], float(strength), 0.0)
        injected[ground] = 0.0
        injected[ground] = -injected.sum()
        factor, keep = grounded_factor(ea, eb, eg, nodes.size, ground)
        v = np.zeros(nodes.size)
        v[keep] = factor.solve(injected[keep])
        through[nodes] = (edge_throughput(ea, eb, eg, v, nodes.size) + np.abs(injected)) / 2
    return rows, cols, through.reshape(window.shape)


def summed_windows(cost: np.ndarray, sources: np.ndarray, targets, radius: int) -> np.ndarray:
    total = np.zeros(cost.shape)
    for target, strength in targets:
        rows, cols, through = window_current(cost, sources, target, radius, strength)
        total[rows, cols] += through
    return total


def wall_current(cost: np.ndarray, sources: np.ndarray, targets, radius: int, workers: int = 1) -> np.ndarray:
    """The current through every cell summed over the targets' windows (NaN where impassable), the windows
    shared out over `workers` processes."""
    if workers == 1:
        total = summed_windows(cost, sources, targets, radius)
    else:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(workers) as pool:
            total = sum(pool.map(summed_windows, [cost] * workers, [sources] * workers,
                                 [targets[k::workers] for k in range(workers)], [radius] * workers))
    return np.where(np.isfinite(cost), total, np.nan)


def vehicles(run: Path) -> list[str]:
    names = sorted(p.name[len('speed_kmh_'):-len('.tif')] for p in run.glob('speed_kmh_*.tif'))
    if not names:
        raise ValueError(f'{run}: no speed_kmh_<vehicle>.tif')
    return names


def identity(path: Path) -> dict:
    return {'path': str(path), **public_identity(file_identity(path))}


def load_points(path: Path, grid: dict) -> list[tuple[int, int]]:
    """The cells of a points file from the points step: EPSG:3006, ids 1..n, every point on the grid."""
    collection = json.loads(path.read_text())
    if collection.get('crs') != CRS:
        raise ValueError(f'{path}: expected EPSG:3006 points, got {collection.get("crs")}')
    points = collection['features']
    if [f['properties']['id'] for f in points] != list(range(1, len(points) + 1)):
        raise ValueError(f'{path}: point ids must run 1..n')
    return [grid_cell(grid['transform'], grid['shape'], k, *f['geometry']['coordinates'])
            for k, f in enumerate(points, 1)]


def pairwise_inputs(args) -> tuple[dict, list[tuple[int, int]]]:
    """The run's grid and the points' cells; creates the output directory, which is never reused or overwritten."""
    _, grid = read_grid(args.run / 'ground.tif', 255)
    cells = load_points(args.points, grid)
    args.out.mkdir(parents=True)
    return grid, cells


def vehicle_cost(run: Path, name: str, grid: dict) -> np.ndarray:
    """A vehicle's crossing seconds per cell (crossing_seconds), its rasters checked against the run's grid."""
    speed, _ = read_grid(run / f'speed_kmh_{name}.tif', np.nan, grid)
    go, _ = read_grid(run / f'go_{name}.tif', 255, grid)
    return crossing_seconds(speed, go)


def isolated(matrix: list[list[float | None]]) -> list[int]:
    """The points (1-based) that reach no other point."""
    return [k + 1 for k, row in enumerate(matrix) if all(v is None for j, v in enumerate(row) if j != k)]


def spread(values: list[float]) -> dict | None:
    return ({'min': min(values), 'median': round(float(np.median(values)), 2), 'max': max(values)}
            if values else None)


def write_manifest(args, inputs: dict, method: str, summary: dict, files: dict, **extra) -> None:
    write_json(args.out / 'MANIFEST.json', {
        'git_sha': git_sha(), 'argv': sys.argv[1:] if args.argv is None else args.argv,
        'produced_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'inputs': {k: identity(p) for k, p in inputs.items()}, **extra,
        'method': method, 'summary': summary, 'files': files})


def pairwise_manifest(args, method: str, summary: dict, files: dict) -> None:
    write_manifest(args, {'run_manifest': args.run / 'MANIFEST.json', 'points': args.points}, method, summary, files)


def make_points(args) -> int:
    _, grid = read_grid(args.run / 'ground.tif', 255)
    area = read_area(args.area)
    passable = area_mask(area, grid)
    for name in vehicles(args.run):
        go, _ = read_grid(args.run / f'go_{name}.tif', 255, grid)
        passable &= go == GO_OK
    snapped = snap(perimeter_points(area.union_all(), args.n, args.inset), grid['transform'], passable,
                   args.max_snap)
    features = [{'type': 'Feature', 'properties': {'id': k, 'snap_m': round(metres, 1)},
                 'geometry': {'type': 'Point', 'coordinates': list(centre)}}
                for k, (_, centre, metres) in enumerate(snapped, 1)]
    collection = {'type': 'FeatureCollection', 'crs': CRS, 'features': features,
                  'properties': {'n': args.n, 'inset_m': args.inset, 'max_snap_m': args.max_snap,
                                 'reference_run': identity(args.run / 'MANIFEST.json'), 'area': identity(args.area),
                                 'git_sha': git_sha()}}
    text = json.dumps(collection, indent=1, allow_nan=False) + '\n'   # a failure here leaves no file
    with args.out.open('x') as stream:   # never overwritten
        stream.write(text)
    print(f'{args.out}: {len(features)} points')
    return 0


def make_routes(args) -> int:
    grid, cells = pairwise_inputs(args)
    files, summary = {}, {}
    for name in vehicles(args.run):
        routes = least_time_routes(vehicle_cost(args.run, name, grid), cells, grid['transform'])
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
        summary[name] = {'pairs': len(routes), 'reachable': len(minutes), 'isolated': isolated(matrix),
                         'minutes': spread(minutes)}
    pairwise_manifest(args, 'least time, 8-connected (skimage MCP_Geometric); a cell costs 10 m / speed; only Go '
                         'cells can be entered; symmetric', summary, files)
    print(json.dumps(summary, indent=1))
    return 0


def make_current(args) -> int:
    grid, cells = pairwise_inputs(args)
    files, summary = {}, {}
    for name in vehicles(args.run):
        current, seconds = pairwise_current(vehicle_cost(args.run, name, grid), cells)
        minutes = [[None if v is None else round(v / 60, 2) for v in row] for row in seconds]
        files[f'current_{name}.tif'] = write_tif(args.out / f'current_{name}.tif', current.astype(np.float32), grid)
        path = args.out / f'resistance_{name}.json'
        write_json(path, {'points': list(range(1, len(cells) + 1)), 'minutes': minutes})
        files[path.name] = public_identity(file_identity(path))
        values = [v for i, row in enumerate(minutes) for v in row[i + 1:] if v is not None]
        summary[name] = {'pairs': len(cells) * (len(cells) - 1) // 2, 'reachable': len(values),
                         'isolated': isolated(minutes), 'resistance_minutes': spread(values),
                         'max_current_a': round(float(np.nanmax(current)), 3)}
    pairwise_manifest(args, "Circuitscape pairwise mode: 8-connected resistors, a cell's resistance its crossing "
                         "time (10 m / speed), an edge's the mean of its two cells x the step length; only Go cells "
                         'conduct; 1 A per connected pair; current summed over the pairs; sparse LU per connected part',
                   summary, files)
    print(json.dumps(summary, indent=1))
    return 0


def make_wall(args) -> int:
    ground, grid = read_grid(args.run / 'ground.tif', 255)
    uniform = np.where(ground != OUTSIDE, 1.0, np.inf)   # the flow potential's surface: the area, no barriers
    radius = round(args.radius / CELL_M)
    args.out.mkdir(parents=True)   # never reused or overwritten
    files, summary = {}, {}
    for name in vehicles(args.run):
        cost = vehicle_cost(args.run, name, grid)
        sources = np.isfinite(cost)
        targets = block_targets(sources, args.block)
        current = wall_current(cost, sources, targets, radius, args.workers)
        flow = wall_current(uniform, sources, targets, radius, args.workers)
        with np.errstate(divide='ignore', invalid='ignore'):
            normalized = np.where(sources & (flow > 0), current / flow, np.nan)
        for kind, array in (('current', current), ('flow_potential', flow), ('normalized', normalized)):
            path = args.out / f'wall_{kind}_{name}.tif'
            files[path.name] = write_tif(path, array.astype(np.float32), grid)
        finite = normalized[np.isfinite(normalized)]   # empty for a vehicle with no passable cell
        summary[name] = {'targets': len(targets), 'sources': int(sources.sum()),
                         'normalized_percentiles': dict(zip(('p5', 'p50', 'p95'),
                                                            np.round(np.percentile(finite, [5, 50, 95]), 3).tolist()))
                         if finite.size else None}
    write_manifest(args, {'run_manifest': args.run / 'MANIFEST.json'},
                   "Omniscape-style moving window on the current step's resistor network: every passable cell a "
                   'source of strength 1, a target per block (its passable cell nearest the centre) drawing the '
                   "tile's strength from every connected source in the window; summed over the windows; flow "
                   'potential the same on a uniform surface over the area; normalized = current / flow potential',
                   summary, files, parameters={'radius_m': args.radius, 'radius_cells': radius,
                                               'block_cells': args.block, 'block_m': args.block * CELL_M,
                                               'workers': args.workers})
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
    points.add_argument('--max-snap', type=float, default=300.0,
                        help='metres from a ring point to its snapped cell centre')
    points.add_argument('--out', type=Path, required=True, help='new points GeoJSON')
    for step, text in (('routes', 'least-time routes between every pair of points, per vehicle'),
                       ('current', 'circuit-theory current between every pair of points, per vehicle')):
        pairwise = steps.add_parser(step, help=text)
        pairwise.add_argument('--run', type=Path, required=True, help='build_trafficability run')
        pairwise.add_argument('--points', type=Path, required=True)
        pairwise.add_argument('--out', type=Path, required=True, help='new output directory')
    wall = steps.add_parser('wall', help='wall-to-wall moving-window current, per vehicle')
    wall.add_argument('--run', type=Path, required=True, help='build_trafficability run')
    wall.add_argument('--radius', type=float, required=True, help='window radius in metres')
    wall.add_argument('--block', type=int, required=True, help='target tile side in cells')
    wall.add_argument('--workers', type=int, default=1, help='processes sharing the windows')
    wall.add_argument('--out', type=Path, required=True, help='new output directory')
    args = parser.parse_args(argv)
    args.argv = argv
    if args.step == 'points' and args.n < 2:
        parser.error('--n must be at least 2')
    if args.step == 'points' and not all(np.isfinite(v) and v >= 0 for v in (args.inset, args.max_snap)):
        parser.error('--inset and --max-snap must be finite and not negative')
    if args.step == 'wall' and not (np.isfinite(args.radius) and args.radius >= CELL_M and args.block >= 1
                                    and args.workers >= 1):
        parser.error('--radius must be finite and at least one cell; --block and --workers at least 1')
    return {'points': make_points, 'routes': make_routes, 'current': make_current, 'wall': make_wall}[args.step](args)


if __name__ == '__main__':
    sys.exit(main())
