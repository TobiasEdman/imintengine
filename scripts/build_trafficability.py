#!/usr/bin/env python3
"""Rule-based trafficability for FOI's two vehicle models on an area's 10 m grid (task 0201).

FOI-R--5717--SE tabulates the speed 20 m into a climb for a wheeled (HMMWV) and a tracked
(Marder) model on three ground types, firm, dry fine-grained and wet fine-grained, at
0-33° (its tables 9-10). FOI mapped Kvarn from slope alone. This adds the ground, per cell:

- soil: SGU Jordarter, the worse of grundlager and ytlager (firm < fine < organic < water),
  except that thin peat or gyttja (ytlager) over mineral soil counts as wet fine-grained, the
  softest ground FOI tabulates, and keeps its own ground type. Where SGU maps water the soil is
  taken from the nearest cell with a land soil: water comes from the land cover alone;
- moisture: fine-grained soil is wet where SLU markfukt >= ``markfukt_wet_from``, where
  markfukt has no data, or where the land cover is wetland;
- slope: Lantmäteriet's 1 m DTM averaged to FOI's 2.5 m, Horn's slope, and the
  ``slope_percentile`` of the 16 slopes inside each 10 m cell;
- land cover: water is No-Go; developed land and deep organic soil (outside FOI's tables)
  are not assessed;
- forest: in forest classes, the corridor rule of Rada et al. 2020: T = mean stem spacing -
  mean stem diameter - vehicle width; No-Go if T < 0, SLOW GO (a configured speed loss) if
  0 <= T <= the configured margin.

The speed is FOI's table interpolated linearly in slope, with the vehicle heading straight up
the slope (FOI's conservative map). A slope past the table's last speed is No-Go. Writes, on
the land-cover raster's grid: ground.tif, slope_deg.tif, and per vehicle speed_kmh_<v>.tif,
go_<v>.tif and factor_<v>.tif, plus MANIFEST.json. The output directory must not exist.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import warnings

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from imint.inference.lclu import public_identity, write_json
from imint.sealed_io import file_identity

GROUND = {0: 'firm', 1: 'dry_fine', 2: 'wet_fine', 3: 'organic', 4: 'water', 5: 'developed', 6: 'no_data',
          7: 'thin_organic_on_firm', 8: 'thin_organic_on_fine'}
FIRM, DRY, WET, ORGANIC, WATER, DEVELOPED, NO_DATA, THIN_ON_FIRM, THIN_ON_FINE = range(9)
# Ground type -> FOI table. Thin peat or gyttja over mineral soil takes wet fine-grained, the
# softest ground FOI tabulates.
TABLE_GROUNDS = ((FIRM, 'firm'), (DRY, 'dry_fine'), (WET, 'wet_fine'),
                 (THIN_ON_FIRM, 'wet_fine'), (THIN_ON_FINE, 'wet_fine'))
SOIL_KINDS = ('firm', 'fine', 'organic', 'water')   # soil codes 1-4 by severity; 0 = no soil polygon
SOIL_THIN_ON = {1: 5, 2: 6}   # an organic ytlager over firm (1) or fine (2) grundlager
SOIL_LAYERS = (('grundlager', 'jg2'), ('ytlager', 'jy1'))
GO = {0: 'no_go', 1: 'go', 2: 'not_assessed'}
NO_GO, GO_OK, NOT_ASSESSED = range(3)
FACTOR = {1: 'water', 2: 'forest density', 3: 'slope past the table', 4: 'slope', 5: 'ground type',
          6: 'organic soil (outside the tables)', 7: 'developed land', 8: 'no data', 9: 'forest (slow go)'}
F_WATER, F_FOREST, F_SLOPE_PAST, F_SLOPE, F_GROUND, F_ORGANIC, F_DEVELOPED, F_NO_DATA, F_FOREST_SLOW = range(1, 10)
OUTSIDE = 255
CELL_M = 10.0


def load_config(path: Path) -> dict:
    """The FOI tables and mappings, checked for shape before anything is read."""
    config = json.loads(path.read_text())
    for key, vehicle in config['vehicles'].items():
        slopes = vehicle['slopes_deg']
        if sorted(slopes) != slopes or len(set(slopes)) != len(slopes) or slopes[0] != 0:
            raise ValueError(f'{key}: slopes must rise strictly from 0°')
        tables = sorted({name for _, name in TABLE_GROUNDS})
        if sorted(vehicle['speed_kmh']) != tables:
            raise ValueError(f'{key}: speeds must cover exactly {tables}')
        for ground, speeds in vehicle['speed_kmh'].items():
            known = [v for v in speeds if v is not None]
            if len(speeds) != len(slopes) or len(known) < 2 or speeds[:len(known)] != known:
                raise ValueError(f'{key} {ground}: one speed per slope, No-Go (null) only at the end')
    soil = config['sgu_soil']
    for kind in SOIL_KINDS:   # JSON keys are strings: code -> SGU name
        soil[kind] = {int(code): name for code, name in soil[kind].items()}
    codes = [code for kind in SOIL_KINDS for code in soil[kind]]
    if len(codes) != len(set(codes)):
        raise ValueError('An SGU code is mapped to two soil kinds')
    rule = config['forest_rule']
    if not (rule['slow_go_margin_m'] > 0 and 0 <= rule['slow_go_speed_loss'] < 1):
        raise ValueError('forest_rule: slow_go_margin_m must be > 0 and slow_go_speed_loss in [0, 1)')
    steps = CELL_M / config['slope_resolution_m']
    if steps != round(steps):
        raise ValueError('slope_resolution_m must divide the 10 m cell')
    return config


def soil_kind(path: Path, transform, shape: tuple[int, int], sgu: dict) -> np.ndarray:
    """Per cell, the SGU soil code: 1 firm, 2 fine, 3 organic, 4 water (0 = no polygon), and 5 or 6
    for a thin organic surface layer (ytlager peat or gyttja) over firm or fine grundlager.

    Otherwise the worse of grundlager and ytlager counts: a conservative modelling choice (thin
    till over clay counts as clay), although a vehicle runs on the surface layer.
    """
    import geopandas as gpd
    from rasterio.features import rasterize

    code_of = {code: rank for rank, kind in enumerate(SOIL_KINDS, 1) for code in sgu[kind]}
    burned = {}
    for layer, column in SOIL_LAYERS:
        frame = gpd.read_file(path, layer=layer)
        if frame.crs is None or frame.crs.to_epsg() != 3006:
            raise ValueError(f'{path} {layer}: expected EPSG:3006, got {frame.crs}')
        codes = frame[column].astype(int)
        unknown = sorted(set(codes) - set(code_of))
        if unknown:
            raise ValueError(f'{layer}: SGU codes {unknown} are not mapped in the config')
        burned[layer] = (rasterize(zip(frame.geometry, codes.map(code_of)), out_shape=shape,
                                   transform=transform, fill=0, dtype='uint8')
                         if len(frame) else np.zeros(shape, np.uint8))
    base, top = burned['grundlager'], burned['ytlager']
    kind = np.maximum(base, top)
    organic = SOIL_KINDS.index('organic') + 1
    for mineral, thin in SOIL_THIN_ON.items():
        kind[(top == organic) & (base == mineral)] = thin
    return fill_soil_water(kind)


def fill_soil_water(kind: np.ndarray) -> np.ndarray:
    """Cells SGU maps as water take the soil code of the nearest cell with a land soil.

    Water comes from the land cover (10 m, per year); SGU's shorelines are 50-200 m off, so where the
    land cover sees land, the soil beside it is the best estimate. Cells without any SGU polygon
    (0) are left as they are.
    """
    from scipy.ndimage import distance_transform_edt

    water = kind == SOIL_KINDS.index('water') + 1
    land = (kind != 0) & ~water
    if not water.any() or not land.any():
        return kind
    _, (rows, cols) = distance_transform_edt(~land, return_indices=True)
    filled = kind.copy()
    filled[water] = kind[rows[water], cols[water]]
    return filled


def dtm_mosaic(tiles: list[Path], bounds, resolution: float) -> np.ndarray:
    """The DTM averaged onto a grid of `resolution` over bounds plus one cell on every side.

    The tiles are merged at their own resolution first, over that box snapped outward to the
    tiles' grid, and averaged once: averaging tile by tile lets a tile's edge column overwrite
    the cell on the far side of the seam.
    """
    import rasterio
    from rasterio.merge import merge
    from rasterio.transform import from_origin
    from rasterio.warp import Resampling, reproject

    steps = set()
    for tile in tiles:
        with rasterio.open(tile) as src:
            if src.crs is None or src.crs.to_epsg() != 3006:
                raise ValueError(f'{tile}: expected EPSG:3006, got {src.crs}')
            steps.add(src.res)
    if len(steps) != 1 or len({*next(iter(steps))}) != 1:
        raise ValueError(f'DTM tiles must share one square resolution, got {sorted(steps)}')
    step = next(iter(steps))[0]
    west, south, east, north = (bounds[0] - resolution, bounds[1] - resolution,
                                bounds[2] + resolution, bounds[3] + resolution)
    outer = (np.floor(west / step) * step, np.floor(south / step) * step,
             np.ceil(east / step) * step, np.ceil(north / step) * step)
    merged, merged_transform = merge([str(tile) for tile in tiles], bounds=outer, nodata=np.nan, dtype='float32')
    dem = np.full((round((north - south) / resolution), round((east - west) / resolution)), np.nan, np.float32)
    reproject(merged[0], dem, src_transform=merged_transform, src_crs='EPSG:3006', src_nodata=np.nan,
              dst_transform=from_origin(west, north, resolution, resolution), dst_crs='EPSG:3006',
              dst_nodata=np.nan, resampling=Resampling.average)
    return dem


def horn_slope(dem: np.ndarray, resolution: float) -> np.ndarray:
    """Slope in degrees by Horn's 3x3 method; the outer ring and cells next to NaN are NaN."""
    z = dem.astype(np.float64)
    a, b, c = z[:-2, :-2], z[:-2, 1:-1], z[:-2, 2:]
    d, f = z[1:-1, :-2], z[1:-1, 2:]
    g, h, i = z[2:, :-2], z[2:, 1:-1], z[2:, 2:]
    dz_dx = ((c + 2 * f + i) - (a + 2 * d + g)) / (8 * resolution)
    dz_dy = ((g + 2 * h + i) - (a + 2 * b + c)) / (8 * resolution)
    slope = np.full(z.shape, np.nan, np.float32)
    slope[1:-1, 1:-1] = np.degrees(np.arctan(np.hypot(dz_dx, dz_dy)))
    return slope


def cell_slope(fine: np.ndarray, steps: int, percentile: float) -> np.ndarray:
    """The percentile of the steps x steps fine slopes inside each 10 m cell (NaN if none)."""
    height, width = fine.shape[0] // steps, fine.shape[1] // steps
    if fine.shape != (height * steps, width * steps):
        raise ValueError(f'{fine.shape} is not a whole number of {steps}x{steps} blocks')
    blocks = fine.reshape(height, steps, width, steps).transpose(0, 2, 1, 3).reshape(height, width, -1)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', 'All-NaN slice encountered', RuntimeWarning)
        return np.nanpercentile(blocks, percentile, axis=-1).astype(np.float32)


def ground_type(land_cover: np.ndarray, soil: np.ndarray, markfukt: np.ndarray, config: dict) -> np.ndarray:
    """FOI ground type per cell; land cover overrides the soil map where it is more specific."""
    classes = config['land_cover']
    wet = ((markfukt >= config['markfukt_wet_from'])   # 101 (water) counts as wet
           | (markfukt == 0)   # no markfukt data: assumed wet
           | np.isin(land_cover, classes['wetland']))
    ground = np.full(land_cover.shape, NO_DATA, np.uint8)
    ground[soil == 1] = FIRM
    ground[(soil == 2) & wet] = WET
    ground[(soil == 2) & ~wet] = DRY
    ground[soil == 3] = ORGANIC   # SGU water (4) is gap-filled upstream; only the land cover makes water
    ground[soil == SOIL_THIN_ON[1]] = THIN_ON_FIRM
    ground[soil == SOIL_THIN_ON[2]] = THIN_ON_FINE
    for name, code in (('organic', ORGANIC), ('developed', DEVELOPED), ('water', WATER), ('no_data', NO_DATA)):
        ground[np.isin(land_cover, classes[name])] = code
    return ground


def assess(ground: np.ndarray, slope: np.ndarray, spacing: np.ndarray, diameter_cm: np.ndarray,
           land_cover: np.ndarray, vehicle: dict, forest: list[int],
           rule: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Speed (km/h, NaN unless Go), Go/No-Go and the limiting factor for one vehicle.

    A Go cell's factor is whichever takes more off the vehicle's best speed (firm, 0°): the ground
    type or the slope; a tie, flat firm ground included, counts as slope. In forest the corridor
    T = spacing - diameter - width decides: T < 0 is No-Go, 0 <= T <= the margin is SLOW GO, whose
    speed loss and factor replace the ground/slope factor. A cell without spacing or diameter gets
    no forest rule. Where several No-Go reasons apply, water is reported over forest and forest
    over a slope past the table.
    """
    shape, slopes = ground.shape, vehicle['slopes_deg']
    speed = np.full(shape, np.nan, np.float32)
    go = np.full(shape, NOT_ASSESSED, np.uint8)
    factor = np.full(shape, F_NO_DATA, np.uint8)
    best = vehicle['speed_kmh']['firm'][0]
    for code, name in TABLE_GROUNDS:
        table = [v for v in vehicle['speed_kmh'][name] if v is not None]
        last = slopes[len(table) - 1]
        cell = ground == code   # a NaN slope is neither within nor past the table: no data
        within = cell & (slope <= last)
        speed[within] = np.interp(slope[within], slopes[:len(table)], table)
        ground_loss, slope_loss = best - table[0], table[0] - speed[within]
        factor[within] = np.where(ground_loss > slope_loss, F_GROUND, F_SLOPE)
        go[within] = GO_OK
        past = cell & (slope > last)
        go[past], factor[past] = NO_GO, F_SLOPE_PAST
    in_forest = np.isin(ground, [code for code, _ in TABLE_GROUNDS]) & np.isin(land_cover, forest)
    corridor = spacing - diameter_cm / 100 - vehicle['width_m']   # NaN compares False: no forest rule
    slow = in_forest & (corridor >= 0) & (corridor <= rule['slow_go_margin_m']) & (go == GO_OK)
    speed[slow] *= 1 - rule['slow_go_speed_loss']
    factor[slow] = F_FOREST_SLOW
    dense = in_forest & (corridor < 0)
    for mask, status, reason in ((dense, NO_GO, F_FOREST), (ground == WATER, NO_GO, F_WATER),
                                 (ground == ORGANIC, NOT_ASSESSED, F_ORGANIC),
                                 (ground == DEVELOPED, NOT_ASSESSED, F_DEVELOPED)):
        go[mask], factor[mask] = status, reason
    speed[go != GO_OK] = np.nan
    return speed, go, factor


def read_grid(path: Path, nodata: float, template=None):
    """A single-band raster and its grid. Its nodata must be the one the rules assume, and with a
    template the grids must match exactly."""
    import rasterio

    with rasterio.open(path) as src:
        grid = {'crs': src.crs, 'transform': src.transform, 'shape': src.shape}
        array, found = src.read(1), src.nodata
    if found is None or not (found == nodata or (np.isnan(nodata) and np.isnan(found))):
        raise ValueError(f'{path}: nodata is {found}, the rules assume {nodata}')
    if grid['crs'] is None or grid['crs'].to_epsg() != 3006:
        raise ValueError(f'{path}: expected EPSG:3006, got {grid["crs"]}')
    if template is not None and grid != template:   # both are EPSG:3006 by now
        raise ValueError(f'{path}: grid {tuple(grid["transform"])[:6]} {grid["shape"]} differs from the land '
                         f'cover {tuple(template["transform"])[:6]} {template["shape"]}')
    return array, grid


def read_area(path: Path):
    """The area polygon(s) as a GeoDataFrame, which must be in EPSG:3006."""
    import geopandas as gpd

    frame = gpd.read_file(path)
    if frame.crs is None or frame.crs.to_epsg() != 3006:
        raise ValueError(f'{path}: expected EPSG:3006, got {frame.crs}')
    return frame


def area_mask(frame, grid: dict) -> np.ndarray:
    """True inside the area polygon(s) of a read_area frame."""
    from rasterio.features import geometry_mask

    return geometry_mask(frame.geometry, out_shape=grid['shape'], transform=grid['transform'], invert=True)


def write_tif(path: Path, array: np.ndarray, grid: dict) -> dict:
    """GeoTIFF on the grid (uint8 nodata 255, float32 nodata NaN), reopened and compared."""
    import rasterio

    is_float = array.dtype == np.float32
    with rasterio.open(path, 'w', driver='GTiff', width=grid['shape'][1], height=grid['shape'][0],
                       count=1, dtype=array.dtype.name, crs=grid['crs'], transform=grid['transform'],
                       nodata=np.nan if is_float else OUTSIDE, compress='deflate') as dst:
        dst.write(array, 1)
    with rasterio.open(path) as src:
        if not np.array_equal(src.read(1), array, equal_nan=is_float):
            raise ValueError(f'{path}: GeoTIFF round-trip verification failed')
    return public_identity(file_identity(path))


def git_sha() -> str | None:
    """HEAD of the checkout the script runs from, or None outside a git checkout."""
    try:
        out = subprocess.run(['git', '-C', str(Path(__file__).resolve().parent), 'rev-parse', 'HEAD'],
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def shares(array: np.ndarray, inside: np.ndarray, names: dict) -> dict:
    values, counts = np.unique(array[inside], return_counts=True)
    return {names[int(v)]: round(int(n) / int(inside.sum()), 4) for v, n in zip(values, counts)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--land-cover', type=Path, required=True, help='uint8 class raster; sets the grid')
    parser.add_argument('--stem-spacing', type=Path, required=True, help='mean stem spacing, m (NaN = none)')
    parser.add_argument('--diameter', type=Path, required=True, help='mean stem diameter, cm (NaN = none)')
    parser.add_argument('--markfukt', type=Path, required=True, help='SLU markfukt, 1-100, 101 water, 0 nodata')
    parser.add_argument('--soil', type=Path, required=True, help='SGU Jordarter GeoPackage (grundlager, ytlager)')
    parser.add_argument('--dtm', type=Path, required=True, help='directory of 1 m DTM GeoTIFF tiles')
    parser.add_argument('--area', type=Path, help='area polygon(s) in EPSG:3006; cells outside become nodata')
    parser.add_argument('--config', type=Path, default=Path(__file__).resolve().parents[1]
                        / 'config/trafficability/foi_r5717.json')
    parser.add_argument('--out', type=Path, required=True, help='new output directory')
    args = parser.parse_args(argv)
    config = load_config(args.config)
    tiles = sorted(args.dtm.glob('*.tif'))
    if not tiles:
        raise ValueError(f'{args.dtm}: no DTM tiles')

    land_cover, grid = read_grid(args.land_cover, OUTSIDE)
    spacing, _ = read_grid(args.stem_spacing, np.nan, grid)
    diameter, _ = read_grid(args.diameter, np.nan, grid)
    markfukt, _ = read_grid(args.markfukt, 0, grid)
    transform, shape = grid['transform'], grid['shape']
    if (transform.a, transform.e) != (CELL_M, -CELL_M):
        raise ValueError(f'{args.land_cover}: expected a {CELL_M:g} m grid')
    bounds = (transform.c, transform.f - CELL_M * shape[0], transform.c + CELL_M * shape[1], transform.f)
    inside = area_mask(read_area(args.area), grid) if args.area else np.ones(shape, bool)

    resolution = config['slope_resolution_m']
    fine = horn_slope(dtm_mosaic(tiles, bounds, resolution), resolution)[1:-1, 1:-1]
    slope = cell_slope(fine, round(CELL_M / resolution), config['slope_percentile'])
    ground = ground_type(land_cover, soil_kind(args.soil, transform, shape, config['sgu_soil']), markfukt, config)
    ground[~inside], slope[~inside] = OUTSIDE, np.nan

    args.out.mkdir(parents=True)   # never reused or overwritten
    files = {'ground.tif': write_tif(args.out / 'ground.tif', ground, grid),
             'slope_deg.tif': write_tif(args.out / 'slope_deg.tif', slope, grid)}
    summary = {'ground': shares(ground, inside, GROUND)}
    for key, vehicle in config['vehicles'].items():
        speed, go, factor = assess(ground, slope, spacing, diameter, land_cover, vehicle,
                                   config['land_cover']['forest'], config['forest_rule'])
        go[~inside], factor[~inside] = OUTSIDE, OUTSIDE
        for name, array in ((f'speed_kmh_{key}', speed), (f'go_{key}', go), (f'factor_{key}', factor)):
            files[f'{name}.tif'] = write_tif(args.out / f'{name}.tif', array, grid)
        summary[key] = {'go': shares(go, inside, GO), 'factor': shares(factor, inside, FACTOR),
                        'median_go_speed_kmh': round(float(np.median(speed[go == GO_OK])), 1)
                        if (go == GO_OK).any() else None}
    forest = np.isin(land_cover, config['land_cover']['forest']) & inside
    stems = np.isfinite(spacing) & np.isfinite(diameter)
    summary['forest_without_stem_data'] = round(float(np.mean(~stems[forest])), 4) if forest.any() else None
    summary['cells_without_slope'] = round(float(np.mean(~np.isfinite(slope[inside]))), 4)
    wet = ground == WET
    summary['wet_fine_by_missing_markfukt'] = round(float(np.mean(markfukt[wet] == 0)), 4) if wet.any() else None

    inputs = {'land_cover': args.land_cover, 'stem_spacing': args.stem_spacing,
              'diameter': args.diameter, 'markfukt': args.markfukt,
              'soil': args.soil, 'config': args.config, **({'area': args.area} if args.area else {})}
    manifest = {
        'task': '0201', 'source': config['source'], 'git_sha': git_sha(),
        'argv': sys.argv[1:] if argv is None else argv,
        'produced_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'grid': {'crs': 'EPSG:3006', 'transform': list(transform)[:6], 'shape': list(shape)},
        'inputs': {name: {'path': str(path), **public_identity(file_identity(path))} for name, path in inputs.items()},
        'dtm_tiles': {tile.name: public_identity(file_identity(tile)) for tile in tiles},
        'parameters': {key: config[key] for key in ('slope_resolution_m', 'slope_percentile', 'markfukt_wet_from',
                                                    'width_definition')}
                      | {f'{key}_width_m': vehicle['width_m'] for key, vehicle in config['vehicles'].items()}
                      | {f'forest_{key}': config['forest_rule'][key]
                         for key in ('slow_go_margin_m', 'slow_go_speed_loss')},
        'legends': {'ground': GROUND, 'go': GO, 'factor': FACTOR, 'nodata_uint8': OUTSIDE, 'nodata_float': 'NaN'},
        'summary': summary, 'files': files,
        'notes': ['Speed: FOI-R--5717--SE tables 9-10, linear in slope, heading straight up the slope.',
                  'The HMMWV on firm ground is No-Go from 29°, the last tabulated speed; FOI tabulates No-Go '
                  'only at 33°, so 29-33° is our conservative reading.',
                  'Deep peat and gyttja (grundlager) and peat extraction are outside FOI\'s tables and are '
                  'not assessed: their trafficability is unknown, not passable.',
                  'Thin peat or gyttja (ytlager) over mineral soil takes FOI\'s wet fine-grained speeds, the '
                  'softest ground FOI tabulates, and keeps its own ground type (on firm, on fine).',
                  'Water comes from the land cover alone. Where SGU maps water and the land cover sees land, '
                  'the soil is the nearest SGU land soil (SGU shorelines are 50-200 m off).',
                  'Sand and gravel count as firm ground: an assumption, FOI has no table for them.',
                  'Soil is the worse of grundlager and ytlager (thin till over clay counts as clay): a '
                  'conservative modelling choice, although a vehicle runs on the surface layer.',
                  'Fine-grained soil is wet where markfukt is at least the threshold (101, water, included), '
                  'where markfukt has no data, or on wetland; wet_fine_by_missing_markfukt gives the share '
                  'that rests on missing markfukt alone.',
                  'Widths are FOI\'s running gear, not the body. FOI\'s method ignores trees. The forest rule is '
                  'the corridor rule of Rada et al. 2020 (No-Go if spacing - diameter - width < 0, SLOW GO up to '
                  'the margin); the SLOW GO speed loss is an assumption from one UAZ-469 test.',
                  'Stem spacing comes from basal area and the basal-area-weighted diameter, an upper '
                  'estimate of the true spacing, so the forest rule errs towards Go; the basal-area-weighted '
                  'diameter, larger than the mean DBH the rule assumes, errs slightly the other way.',
                  'A Go cell\'s factor is the larger speed loss, ground type or slope; ties count as slope.',
                  'Tree override, boulders, ditches below 2.5 m, roads and winter conditions are not modelled.'],
    }
    write_json(args.out / 'MANIFEST.json', manifest)
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    print(f'{args.out}: {len(files)} GeoTIFFs and MANIFEST.json')
    return 0


if __name__ == '__main__':
    sys.exit(main())
