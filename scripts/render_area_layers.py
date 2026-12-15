#!/usr/bin/env python3
"""Terrain layers on a scope's AOI grid, beside its per-year land-cover maps (task 0197).

Reads each layer once on the AOI's 10 m grid in EPSG:3006 with the repo's own fetchers:
SKS grunddata (volume, basal area, mean diameter), Trädhöjd, SLU markfukt (the open-data
mirror under ``--data``) and Copernicus GLO-30 (public). Derives two forest-obstacle
estimates from basal area G (m²/ha) and the basal-area-weighted mean diameter d (cm):
stems per hectare N = 40000·G / (π·d²) and mean stem spacing 100/√N m. Weighting by
basal area makes d exceed the arithmetic mean, so N is a lower estimate.

Writes ``<out>/layers/<name>.tif`` (float32 or uint8, nodata explicit), a display PNG
per layer and ``layers/MANIFEST.json`` (image, git SHA, run args, source identities,
value ranges). Nothing is filled or substituted: nodata stays nodata.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from imint.inference import lclu
from imint.training import copernicus_dem, skg_grunddata, skg_open, slu_markfukt
from scripts.cache_predict import contract_pin, file_identity
from scripts.render_fire_tessera_years import aoi_shape, aoi_transform, check_scope

# Display ramps (low -> high): viridis anchors for forest and terrain, blues for wetness.
VIRIDIS = ((68, 1, 84), (59, 82, 139), (33, 145, 140), (94, 201, 98), (253, 231, 37))
BLUES = ((247, 251, 255), (198, 219, 239), (107, 174, 214), (33, 113, 181), (8, 48, 107))
WATER = (31, 120, 180)
# name -> (unit, ramp, display range or None for the layer's 2nd-98th percentile)
LAYERS = {
    'volume': ('m³sk/ha', VIRIDIS, None),
    'basal_area': ('m²/ha', VIRIDIS, None),
    'diameter': ('cm', VIRIDIS, None),
    'tree_height': ('m', VIRIDIS, None),
    'stems_per_ha': ('stems/ha', VIRIDIS, None),
    'stem_spacing': ('m', VIRIDIS, None),
    'markfukt': ('index 1-100 (101 water)', BLUES, (1, 100)),
    'dem': ('m (EGM2008)', VIRIDIS, None),
}


def read_layers(bounds, data: Path) -> dict[str, np.ndarray]:
    """Every layer on the AOI grid, nodata as NaN (markfukt keeps its uint8 encoding)."""
    os.environ[skg_open.ENV_MIRROR_DIR] = str(data / 'skg_open')   # explicit, not the default
    shape = aoi_shape(bounds)
    west, south, east, north = bounds
    grunddata = {name: fetch(west, south, east, north, size_px=shape).astype(np.float32)
                 for name, fetch in (('volume', skg_grunddata.fetch_volume_tile),
                                     ('basal_area', skg_grunddata.fetch_basal_area_tile),
                                     ('diameter', skg_grunddata.fetch_diameter_tile))}
    layers = {name: np.where(array > 0, array, np.nan) for name, array in grunddata.items()}
    layers['tree_height'] = skg_grunddata.fetch_tree_height_tile(west, south, east, north, size_px=shape)
    basal, diameter = layers['basal_area'], layers['diameter']
    with np.errstate(divide='ignore', invalid='ignore'):
        stems = 40000.0 * basal / (np.pi * diameter ** 2)
    layers['stems_per_ha'] = np.where(np.isfinite(stems) & (stems > 0), stems, np.nan).astype(np.float32)
    with np.errstate(divide='ignore', invalid='ignore'):
        layers['stem_spacing'] = (100.0 / np.sqrt(layers['stems_per_ha'])).astype(np.float32)
    layers['markfukt'] = slu_markfukt.fetch_markfukt_tile(west, south, east, north, size_px=shape)
    dem = copernicus_dem.fetch_dem_tile(west, south, east, north, size_px=shape).astype(np.float32)
    layers['dem'] = np.where(dem != 0, dem, np.nan)
    for name, array in layers.items():
        if array.shape != shape:
            raise ValueError(f'{name}: {array.shape} is not the AOI grid {shape}')
    return layers


def ramp(values: np.ndarray, anchors) -> np.ndarray:
    """Values in [0, 1] -> RGB by piecewise-linear interpolation between anchor colours."""
    anchors = np.asarray(anchors, np.float32)
    position = np.clip(values, 0, 1) * (len(anchors) - 1)
    low = np.minimum(position.astype(int), len(anchors) - 2)
    weight = (position - low)[..., None]
    return ((1 - weight) * anchors[low] + weight * anchors[low + 1]).round().astype(np.uint8)


def display(name: str, array: np.ndarray) -> tuple[np.ndarray, list[float]]:
    """RGBA for the page; nodata transparent. Returns the image and its display range."""
    unit, anchors, fixed = LAYERS[name]
    rgba = np.zeros((*array.shape, 4), np.uint8)
    if name == 'markfukt':
        valid = (array >= 1) & (array <= 100)
        low, high = fixed
        rgba[valid, :3] = ramp((array[valid].astype(np.float32) - low) / (high - low), anchors)
        rgba[valid, 3] = 255
        rgba[array == 101] = (*WATER, 255)
        return rgba, [low, high]
    valid = np.isfinite(array)
    if not valid.any():
        raise ValueError(f'{name}: no valid pixel on the AOI')
    low, high = (float(v) for v in np.percentile(array[valid], [2, 98]))
    if high <= low:
        high = low + 1.0
    rgba[valid, :3] = ramp((array[valid] - low) / (high - low), anchors)
    rgba[valid, 3] = 255
    return rgba, [round(low, 3), round(high, 3)]


def write_layer(directory: Path, name: str, array: np.ndarray, bounds) -> dict:
    """GeoTIFF on the AOI grid and its display PNG, both reopened and checked."""
    import rasterio
    from PIL import Image

    transform, (height, width) = aoi_transform(bounds), aoi_shape(bounds)
    is_uint8 = name == 'markfukt'
    tif, png = directory / f'{name}.tif', directory / f'{name}.png'
    with rasterio.open(tif, 'w', driver='GTiff', width=width, height=height, count=1,
                       dtype='uint8' if is_uint8 else 'float32', crs='EPSG:3006',
                       transform=transform, nodata=0 if is_uint8 else np.nan,
                       compress='deflate') as dst:
        dst.write(array, 1)
    with rasterio.open(tif) as src:
        if (src.crs.to_epsg() != 3006 or src.transform != transform or src.shape != (height, width)
                or not np.array_equal(src.read(1), array, equal_nan=not is_uint8)):
            raise ValueError(f'{name}: GeoTIFF round-trip verification failed')
    rgba, value_range = display(name, array)
    Image.fromarray(rgba).save(png)
    with Image.open(png) as image:
        if image.size != (width, height) or image.mode != 'RGBA':
            raise ValueError(f'{name}: PNG round-trip verification failed')
    valid = (array >= 1) & (array <= 101) if is_uint8 else np.isfinite(array)
    return {'unit': LAYERS[name][0], 'display_range': value_range,
            'valid_fraction': round(float(valid.mean()), 4),
            'files': {path.name: lclu.public_identity(file_identity(path)) for path in (tif, png)}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--scope', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True, help='read-only reference data root')
    parser.add_argument('--run', type=Path, required=True, help='the render run directory')
    parser.add_argument('--image', required=True, help='repository@sha256:… of this pod')
    parser.add_argument('--git-sha', required=True, help='commit the source tree was fetched at')
    args = parser.parse_args()
    if not re.fullmatch(r'[a-z0-9./_-]+@sha256:[0-9a-f]{64}', args.image):
        raise ValueError('A digest-pinned image is required')
    if not re.fullmatch(r'[0-9a-f]{40}', args.git_sha):
        raise ValueError('A full git commit SHA is required')
    scope = json.loads(args.scope.read_text())
    bounds, _, _ = check_scope(scope)
    directory = args.run / 'layers'
    directory.mkdir(parents=True)   # never reused or overwritten
    layers = read_layers(bounds, args.data.resolve())
    records = {name: write_layer(directory, name, array, bounds) for name, array in layers.items()}
    sources = {'skg_open_manifest': lclu.public_identity(file_identity(args.data / 'skg_open/MANIFEST.json')),
               'dem': 'Copernicus DEM GLO-30 (public AWS COGs, read by imint.training.copernicus_dem)'}
    manifest = {
        'image': args.image, 'image_digest': args.image.split('@', 1)[1], 'git_sha': args.git_sha,
        'run_args': {k: str(v) for k, v in vars(args).items()},
        'produced_at': datetime.now(timezone.utc).isoformat(),
        'input_data_hash': contract_pin({'scope': lclu.public_identity(file_identity(args.scope)),
                                         **sources}),
        'aoi': {'crs': 'EPSG:3006', 'bounds_3006': list(bounds),
                'transform': list(aoi_transform(bounds))[:6], 'shape': list(aoi_shape(bounds))},
        'sources': sources, 'layers': records,
        'notes': {'stems_per_ha': 'N = 40000*G/(pi*d^2) from basal area G and the basal-area-weighted '
                                  'mean diameter d: a lower estimate of the stem count',
                  'stem_spacing': '100/sqrt(N) m, the mean spacing of a square lattice'},
    }
    lclu.write_json(directory / 'MANIFEST.json', manifest)
    print(directory, flush=True)


if __name__ == '__main__':
    main()
