# Plan — trafficability inputs from Sentinel-1/2 where laser and soil maps are missing

**Status:** PROPOSED (task 0207) · **Created:** 2026-12-23

## Why
`scripts/build_trafficability.py` needs four national layers: Lantmäteriet's 1 m DTM (slope), SGU's soil map (ground type), SLU's soil-moisture map (wetness) and Skogsstyrelsen's forest data (stem spacing and diameter for the corridor rule). Outside Sweden, or wherever one of them is missing, the layer cannot be built. Sentinel-1/2 and a global DEM cover everywhere. **This plan develops and validates the substitute inside Sweden only**: the national layers are withheld from the satellite version, so its result can be measured against them. Using it where the national layers are truly absent is a later step, which needs its own validation (see Not in scope).

## Approach: predict the inputs, keep the rules
Satellite models predict each input of the rule engine, and the FOI tables then compute speed and Go/No-Go as they do today. The rules stay traceable, and every input gets its own error and uncertainty. A model that learns speed or Go/No-Go directly would only learn to imitate our rule layer.

| Input today | Satellite substitute | Expected quality |
|---|---|---|
| Slope, p90 of 2.5 m Horn per 10 m cell (LM 1 m) | Copernicus GLO-30 (`imint/training/copernicus_dem.py`) plus a regression of the 1 m p90 slope from GLO-30 slope, relief and S1/S2 texture | Moderate: 30 m smooths steep ground, so without the correction it errs toward Go |
| Ground type (SGU soil + markfukt rule) | Classification into the engine's soil codes (see the contract below) | Good for peat and wetland; weak for clay, till and sand under forest |
| Wetness (SLU markfukt index) | Regression from seasonal S1 backscatter (`imint/training/pc_s1_rtc.py`, PC RTC season composites) plus DEM wetness indices | Good for surface and seasonal wetness; not the same quantity as SLU's index |
| Stem spacing, diameter (SKS) | Regression | Weak to moderate: Sentinel-1/2 see canopy cover and height better than stem spacing or diameter, which the national data derive from basal area |

**Soil and wetness contract.** The predicted inputs enter the engine at the same points as the national ones, so `ground_type()` in `build_trafficability.py` still decides firm, dry or wet fine, organic, water and developed:
- **Soil head → `--soil-raster`.** This is a new input, mutually exclusive with `--soil` (the SGU file). It is a raster on the run's grid holding the engine's internal soil codes: 1 firm, 2 fine, 3 deep organic, 5 thin organic on firm, 6 thin organic on fine. Code 0 (no soil) marks a land cell where the head abstains or the embeddings are missing; the engine turns it into ground class 6, not assessed. The head never predicts water or developed land.
- **Wetness head → `--markfukt`.** It writes an index raster in SLU's format, and the engine's existing rule makes fine soil wet where the index is at least the configured threshold, where it is missing (0), or where the land cover is wetland. The dry or wet split of fine soil therefore comes from the predicted wetness, exactly as it comes from SLU's map today.
- **Land cover** still sets water, developed and wetland, and overrides the soil (see below).

**Validity per input.** An abstaining head writes the nodata the engine already handles for that input, so its rules apply unchanged:

| Input | When the head abstains | Engine behaviour today |
|---|---|---|
| Soil | soil code 0 | ground class 6, not assessed |
| Wetness | markfukt nodata (0) | fine soil counts as wet (the conservative side) |
| Stem spacing, diameter | NaN | no forest rule in that cell (the optimistic side, as today; reported) |
| Slope p90 | never abstains | always predicted, with its interval |

The MANIFEST records which inputs were predicted. Abstention in the success criterion counts only soil abstention (soil code 0 on land).

**Land cover (not a substituted input):** the current layer already takes land cover from the repo's TESSERA R4 annual model (`--land-cover` is the render run's `classification.tif`; unified schema: 10 water, 9 developed, plus the forest and wetland classes the rules use). That model needs no national data at inference and runs wherever the embeddings exist, so this plan does not replace or re-validate it. Its accuracy is the LULC model's own validation, outside this plan. In a new area, the agreement of water and developed with ESA WorldCover (global, 10 m: permanent water, built-up; IoU per class) is written into the MANIFEST as information, not as a gate. Inside Sweden, the held-out comparison in step 3 uses R4 land cover in both layers, so the comparison isolates the predicted soil, wetness, slope and forest inputs.

**Inputs:** TESSERA annual 128-D embeddings (Sentinel-1/2, 10 m, global; `imint/fm/loaders/tessera.py`, `scripts/enrich_tiles_tessera.py`), GLO-30 with derived slope and wetness indices, and optionally the S1 season composites. All of these use the repo's existing fetchers.

**Models:** small per-target heads on the embeddings, the same kind as `imint/fm/tessera_seg.py`. Each predicts a value or class and an uncertainty (quantiles or an ensemble).

## Steps
0. **Freeze the evaluation before any training.** A private evaluation record (JSON, kept with the area's results, not in the repo) fixes:
   - the test-area polygon (file and sha256);
   - the spatial-block grid and its assignment to training, validation and test (a seeded assignment file and its sha256);
   - the label year;
   - the TESSERA embedding year;
   - the national-input reference layer N (run directory and its MANIFEST sha256);
   - the points file (step 3) and its sha256;
   - the thresholds below.

   The record's own sha256 goes into this task before the first head is trained. Nothing in it may change after training or model selection starts. A change means a new record and a new task, and every result names the record it was scored against.
1. **Labels and tiles.** Sample training tiles across Sweden, stratified by soil, land cover and region. Labels come from the national layers at the label year: slope p90; the engine's internal soil code (1, 2, 3, 5, 6), as `build_trafficability.py` rasterizes it from SGU before `ground_type()` applies wetness and land cover; the markfukt index; spacing and diameter. The data are split into three parts by spatial blocks: training, validation (for calibration and thresholds) and test. The test area and the blocks around it sit in the test part and are never used to fit or tune anything.
2. **Heads.** Train one head per input. On spatial-block hold-out, report F1 per soil code for the soil head and MAE for slope, wetness, spacing and diameter. Report the derived ground class separately: `ground_type()` applied to the predicted soil, the predicted wetness and R4 land cover, against the same function on the national inputs. That separates soil errors from wetness errors.
3. **End to end.** Run `build_trafficability.py` on the held-out test area twice, once with predicted inputs and once with the national ones. Compare the two:
   - Go/No-Go agreement;
   - speed error;
   - route time difference (`route_trafficability.py routes`);
   - current-map correlation (`current`).
4. **Uncertainty.** Calibrate each head on the validation blocks: temperature scaling for the classes, and interval coverage for the regressions. On the test blocks, report:
   - the coverage of the 80 % and 95 % intervals;
   - the expected calibration error and a reliability curve per class;
   - the abstention rate.

   The soil abstention threshold (soil code 0) is chosen on the validation blocks, as the lowest uncertainty cut that keeps abstention under a cap fixed with the success criterion, never on the test area. The calibrated uncertainty is then propagated through the rules by Monte Carlo. K input sets (K = 32) are sampled from the calibrated heads, with a fixed seed recorded in the MANIFEST:
   - **Soil class:** drawn per cell from the temperature-scaled softmax.
   - **Each regression:** drawn per cell by inverse CDF from its calibrated quantiles (5, 10, 25, 50, 75, 90, 95 %), interpolated linearly and clamped at the 5 % and 95 % quantiles.
   - **Dependencies:** one uniform draw per head and set is shared by all cells of a 30 × 30-cell block. Draws are independent across blocks and across heads. Errors are therefore treated as correlated within about 300 m and independent between inputs. That is a stated assumption; the reliability of the Go probability on the test area shows whether it holds.

   `build_trafficability.py` runs once per set, unchanged and deterministic, and the share of runs in which a cell is Go is written as `go_probability_<vehicle>.tif` beside the layer. The success criterion uses only the deterministic run from the point predictions (the most likely class and the median value). The Go probability is reported, with its reliability on the test area.
5. **Integration.** `build_trafficability.py` accepts predicted rasters under the same grid and nodata contract, and records in its MANIFEST which inputs were predicted.

## Success criterion
These thresholds were fixed by Tobias on 2026-12-23, before any result was produced. They are measured on the held-out test area, the satellite-input layer against the national-input layer, for both vehicles:

| Measure | Threshold |
|---|---|
| Go/No-Go agreement (land cells, under the shared contract) | ≥ 85 % |
| Speed MAE on cells that are Go in both layers | ≤ 5 km/h |
| Median absolute relative route-time difference (see below) | ≤ 15 % |
| Spearman correlation of the pairwise current maps | ≥ 0.7 |
| Coverage of the 80 % intervals, per regression head (test blocks) | 75–85 % |
| Abstention (no data from the heads), share of land cells | ≤ 10 % |

**Exact calculations** (the test area, its national-input layer N and its satellite-input layer S):
- **Points.** The points are created once, from N, and frozen before S exists: `route_trafficability.py points --area <test-area polygon> --run <N> --n 8 --inset 200`, at the default `--max-snap`. The points file is kept with the frozen evaluation record, not in the repo, because the area's results are private. Its sha256 goes into the record.
- **Go/No-Go agreement.** Each cell inside the area (`go != 255` in N) gets one of three states in each layer: Go (go = 1, slow go included), No-Go (go = 0), or not assessed (go = 2, which includes no data and an abstaining head). Agreement is the share of those cells where the two states are equal, so an abstention where N assessed counts as disagreement.
- **Speed MAE.** The mean of |speed_S − speed_N| over the cells that are Go in both layers.
- **Route time.** For every pair (i, j) that N can reach, d_ij = |t_S − t_N| / t_N, where d_ij = ∞ if S cannot reach the pair. The criterion is the median of d_ij over all those pairs. Pairs that only S can reach are listed but not scored.
- **Current maps.** Spearman's ρ between the two `current` maps over the cells passable in both layers, for the same points.

**What gates and what is reported:** only the table above gates pass or fail. The class calibration (ECE, reliability curves), the abstention quality and the Go probability's reliability are reported alongside, with no thresholds of their own, and the plan claims no more for them.

The satellite version passes only if every threshold holds for both vehicles. The thresholds, the split and the test area do not change after the first result.

## Not in scope
- field validation of trafficability;
- new vehicle models;
- sensors other than Sentinel-1/2 and the global DEM;
- running the predicted layer in a target area outside Sweden. That needs its own validation, at least a few reference sites there.

## Risks
- **Noisy labels.** The labels are themselves maps or models; SGU positions, for example, are uncertain by 50–200 m. The heads inherit that error. There is no ground truth for trafficability.
- **Domain shift.** The heads are trained on Swedish geology, climate and forestry, and transfer elsewhere is unproven.
- **Slope.** A 30 m DEM hides the short, steep slopes that decide Go/No-Go for the wheeled vehicle. Of the four inputs, the slope correction has the most at stake.

## Open decisions
- the extent of the training region and the number of tiles;
- compute (ICE GPU or local) and the TESSERA year(s);
