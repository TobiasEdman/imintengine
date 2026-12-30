# TESSERA v2 R5 pilot: preparation and fixed acceptance

> **Status: closed 2026-12-28.** All seven steps ran and Tobias closed the
> pilot after the comparison. The outcome is recorded privately; no result
> belongs in this repository. Do not restart R5 without his order.
>
> The outputs moved on 2026-12-30 from ice to icekube: namespace
> `prithvi-training-default`, PVC `training-data-cephfs`, `/cephfs/r5`, same
> layout. All 9,558 files were checked by sha256 on both sides before the ice
> copy was deleted. The rest of this document is the design record as it
> stood during the run, so its paths on ice are historical.

This prepares the 2026-10-19 decision: R5 adds LUCAS crop type to R4,
using TESSERA only, after the NFI freeze. No production dataset, checkpoint,
cluster job or GPU budget is changed by this PR. The experiment declaration is
[`config/r5_tessera_pilot.json`](../../config/r5_tessera_pilot.json).

## Fixed criterion

Both conditions must hold before calling the pilot successful:

1. Held-out LUCAS crop accuracy is strictly higher for R5 than R4.
2. LULC validation mIoU under `miou-ignore-target-v2` falls by at most 0.005.

"R4" here is read as the IM-023 TESSERA control (decision below). Crop
accuracy samples the **28-class segmentation prediction** at the
protected crop points. Its denominator includes every protected crop row;
non-crop predictions count as errors. There is no renormalization among crop
logits and no substitution of the auxiliary MLP's accuracy. Both arms use the
same point order, truth, vocabulary, tile bytes, centre crop, pixel masks,
validation labels and evaluator/runtime. The comparator recalculates both
metrics from confusion matrices and rejects missing or unequal identity hashes
or target supports. Its 1e-12 mIoU boundary tolerance covers float arithmetic.

Crop accuracy is also reported on the protected points that lie outside every
footprint of R5's training tiles (Tobias, 2026-12-15), with its own key digest
and paired support. That figure is reported beside the criterion; it does not
change it. On ice, 246 of the 1,064 protected points lie inside a footprint of
R5's training tiles (238 from 2022, 8 from 2018), none in a training tile of
its own year; the remaining 818 cover all 11 crops. The control trained on the
whole cohort, including the tiles R5 leaves out because they hold protected
points, so the clean subset is not to be read as unseen by the control: the
bundle counts the protected points inside the control's training footprints
too.

The historical crop OOF table used retired v1 embeddings. The historical R4
mIoU v2 rescore changed the metric, not the embedding dataset or validation
membership. Neither is a reproducible promoted-v2 baseline. Keep those results
as historical context; do not supply them as acceptance records.

## Baseline: the IM-023 TESSERA control

**Decision (Tobias, 2026-12-09):** the baseline is the IM-023 TESSERA
control: R4's labels (`/cephfs/distill/tessera_r2`) and recipe, 28 classes,
trained with the corrected FractionLoss
([`retrain_barrblandskog.md`](class-separability/retrain_barrblandskog.md),
`k8s/im023/train-tessera-control-job.yaml`). Checkpoint
`/cephfs/checkpoints/im023/tessera_control/best_model.pt`, sha256
`d2f3e390ceddc53ff7ca49b114740c1a058b6145bdc6ed8a34c768bc465508e8`. It
trained on the promoted v2 embeddings. The control is evaluated, not
retrained; only R5 trains.

**Decision (Tobias, 2026-12-10):** the control is also the crop head's
teacher, not R4. R4 trained on the retired v1 embeddings: the canonical
`tessera` key became v2 on 2026-10-07, and 36.6 % of the values differ. The
control trained on v2 on 2026-11-06, so teacher, student and baseline share
their inputs ("v2 only", 2026-10-19). One bound artifact holds both roles;
the bundle names each role explicitly.

The unified schema stays at 29 classes for output (class 28 barrblandskog),
while the control's head, and R5's, has 28 classes, IDs 0–27 (Tobias,
2026-12-10). R5 does not change that.

`evaluate-control` runs the control through the same code as R5's
`evaluate`: the same protected crop points in the same order, the same truth,
the same LULC validation tiles, labels and masks, the same runtime and image.

R5's student reproduces the control's recipe. It runs the control's
entrypoint, `scripts/train_unified.py`, with the arguments that
`scripts/im023_retrain.py --variant control --epochs 30` builds. Only two
differ: `--label-dir` (R5's labels) and `--checkpoint-dir`. The label
directory is also the cohort filter. The loader reads the data root's split
files and drops every tile without a sidecar in `--label-dir`, as the
control's loader did with R4's labels. R5's directory holds no sidecar for a
tile with a protected crop point. Everything else is the control's: flags, class weights
from `<data_dir>/class_stats.json`, the corrected fraction loss, 30 epochs,
seed, batch and bf16 precision. The hardware profile is the control job's:
one H100, 16 CPU, 80 Gi, 32 Gi shared memory, a 12 h pod cap. After
training, R5's resolved `TrainingConfig` is compared field by field with the
control's `training_log.json`. Any difference other than `checkpoint_dir`
(and `epochs` for the probe) refuses the run.

**Decision (Tobias, 2026-12-10): crop labels change only in the LUCAS survey
years.** LUCAS crop truth is valid only for the year it was surveyed, 2018
and 2022. R5 therefore replaces crop pixels only on training tiles of those
years. Every other training tile keeps the control's labels byte-identical,
its crop classes from that year's LPIS. The R5 label directory still covers
the full control cohort, so the loader and recipe are unchanged. `prepare`
derives the survey years from the truth and refuses if they differ from the
declaration (`lucas_years`). The producer manifest records treated and
copied tiles per year.

Caveats, to report with any result:

- The control, like R4, trained on all tiles, including those that hold
  protected crop points. It saw their imagery and their map labels (LPIS crop
  classes among them), never their LUCAS labels. R5's student trains on the
  filtered cohort, so it has fewer training tiles than the control.
- R5 changes crop labels on 2018 and 2022 training tiles only. The
  comparison with the control measures that change, not a crop treatment of
  the whole cohort.
- Training and validation tiles with a TESSERA defect stay in the cohort, as
  they were for the control, and get no crop relabel (below). On ice 67
  training tiles keep their LPIS crop labels this way: 66 all-zero (31 from
  2018, 35 from 2022) and one 2018 tile whose complete embedding was never
  promoted to v2 (no `tessera_source`). 5 validation tiles are all-zero.

## Training exposure

The frozen crop split used `(tile_name, point_id)`, so one physical point can
appear on both sides under different tiles or years. The previously observed
404 shared IDs are a finding to recompute, not a constant to subtract.

The preparation reads the hash-bound frozen distill and protected parquets,
and joins them to a hash-bound full LUCAS source index. Frozen label and pixel
coordinates must match that source exactly. The source restores `Year`, which
the six-column frozen parquet does not carry. Canonical integer and decimal
string point IDs normalize to the same identity; aliases, nulls, floats and
booleans are refused.

All protected point IDs are excluded from head fitting across **all source
index years and tiles**. Any tile containing such an ID is also excluded from
student training. The clean head-training partition is intersected with the
retained student train split.

This protects LUCAS truth exposure and known indexed tile co-location. It does
not establish unseen imagery for the control, teacher and baseline alike: it
learned from map labels and imagery on the full cohort. Nor does the index prove absence of
exposure in unindexed overlapping footprints. Report those limits with
results. The NFI freeze is a sequencing prerequisite; this preparation does
not rerun or change its experiment.

## Concrete producer

[`scripts/r5_tessera_pilot.py`](../../scripts/r5_tessera_pilot.py) provides:

- `prepare`: verify frozen inputs, recompute exclusion, require all 11 crop
  classes after exclusion, check promoted embeddings and exact annual
  matching, then create a private bundle with byte inventories,
  clean/protected indices and train/validation membership. It binds the
  control checkpoint by its pinned digest, in two named roles (teacher and
  baseline), and the control's final training log by its pinned digest
  (`5548efd8…`). The log must sit beside the checkpoint and name its
  directory. It also binds the data root's `class_stats.json`, the source
  of the control's class and tile-sampling weights. It is required and must
  match the file the control read (`control_class_stats`): without it the
  trainer silently falls back to uniform weights, which no config check sees.
  No input is modified and an existing output directory is refused.
- `produce`: authenticate that bundle and the sealed image, load the bound
  control as teacher with the existing strict checkpoint loader, use the existing
  pre-classifier extraction path, fit the standardized 128-hidden MLP, and use
  existing dense inference and numpy head forwarding to produce crop sidecars.
  Keys and truth must exactly match the clean training index. The head uses a
  fixed 500-iteration limit with no random point-wise early-stopping partition;
  the protected holdout never selects a head or epoch. The label directory it
  writes also holds byte-identical copies of the control's validation labels,
  because `train_unified.py` reads one `--label-dir` for both splits.
- `compare`: consume the control and R5 evaluation records and recompute the
  fixed acceptance decision. Failure is exit 2; incomparable records raise an
  error.

Only already-crop pixels (classes 11..21) in the 504×504 centre window of each
512×512 training label of a LUCAS survey year without a TESSERA defect are
replaced. `label_mask` contains raw SJV crop
codes, not Boolean validity; it remains byte-identical metadata. Forest,
background, crop/non-crop boundaries, border pixels and all other sidecar
arrays remain identical. Fraction sidecars stay separately
bound to their original bytes; finite four-species percentages in [0,100],
exact tile geometry and a binary uncertainty mask are checked before
production. Malformed fractions fail closed. No holdout or validation
pseudo-labels are produced; both arms validate against the control's labels.

`backbone=tessera_v1` is the registry architecture name. The data contract is
**`tessera_source=geotessera-0.10.2`**, with valid nonempty `(128,512,512)` arrays,
positive presence flags and exact embedding/spectral/label year agreement.
Holdout tiles must meet all of it. On training and validation tiles a
departure is reported instead (TESSERA defects, below), but shape and
finiteness hold for every embedding that is read.
Geometry uses the shared bbox resolver; no missing geometry is silently accepted.

**A refusal means stop, never filter.** No guard drops a tile or a point to
let the inputs pass. The guards in `prepare`:

- The roots must be the control's (`scripts/im023_retrain.py` `PATHS`):
  `data_dir`, `label_dir` (`/cephfs/distill/tessera_r2`, with `_GATE_OK`) and
  `frac_dir`.
- The `cohort` must equal the control's loader membership, resolved by the
  loader itself (`UnifiedDataset` with the control's split-relevant
  arguments). The control's `train_unified.py` passed no `--split-dir`, and
  its data root holds no split file. So `_load_tile_list` takes every `*.npz`
  in the data root and puts it in validation when
  `int(md5(file name)) % 100 < 10`, otherwise in training; the label-dir gate
  then drops tiles without a sidecar. Each tile's side depends on its own
  name only, so the split is reproducible from the files. A `tiles/`
  subdirectory, which would become the loader's tile root, is refused, and
  so is a split file the control's loader did not see.
- The number of training tiles must lie in 7049–7055, the range the
  control's pinned training log admits. Its epoch-1 learning rate,
  6.659108087679517e-05, is the decoder's 1e-4 ramped over warmup:
  1e-4 · ⌊N/8⌋ / int(30 · ⌈N/8⌉ · 0.05) with `drop_last=True` and one
  sampled tile per training tile. That equals 881/1323 only for these N.
  The validation count leaves no trace in the log and cannot be recovered.
  The bundle records both counts.
- **Protected points inside training footprints: report** (Tobias,
  2026-12-15). A protected crop point inside any footprint of R5's training
  tiles, whatever the tile's name or year, is flagged in `holdout.parquet`
  (`in_training_footprint`), listed as (point ID, year) and counted per year
  in the bundle, and still scored. The points outside must cover all 11
  crops, since their accuracy is reported too. The points inside the
  control's training footprints (the whole cohort) are counted, not flagged.
  Overlap between training and validation footprints is reported as a
  count, not refused: the control's split has the same.
- **`frame_2016`: report** (Tobias, 2026-12-10), under the declared policy
  (`training_tile_checks`). Training tiles without the 2016 frame are counted
  and listed in the bundle and the training manifest, and stay in training
  as they did for the control. This is an explicit exception to the repo
  rule that training tiles must carry `frame_2016`: R5 reproduces the
  control's cohort.
- **Truth years refuse, always.** Every LUCAS row R5 uses must lie on a tile
  of its own year (no year fallback for crops). That means the clean
  head-training rows on training tiles, whose year must also be a declared
  LUCAS year, and the protected rows on evaluation tiles. This is not a
  property of the control's cohort, since the control reads no LUCAS, so no
  policy can relax it: otherwise the head could fit on a non-LUCAS-year
  tile. `produce` repeats the check before it fits the head.
- **TESSERA defects: report** (Tobias, 2026-12-14). On training and
  validation tiles, an unreadable file (a zero-byte file or an archive cut short:
  `np.load` raises `EOFError` or `BadZipFile`), a missing
  embedding, an all-zero one, a
  `has_tessera` other than 1, another `tessera_source`, an unresolved year or
  a `tessera_year` other than the tile's is counted per condition and year
  and listed in the bundle. The tile stays in the cohort, as it did for the
  control: its loader feeds the zeros or substitutes the next tile for an
  unreadable one. Such a tile gets no crop relabel; its sidecar is a byte
  copy of the control's, like a non-LUCAS-year tile, and the runner checks
  both kinds of copy. Tobias named all-zero and unreadable tiles; the rule
  covers every reported defect, because the embedding is then absent, zero
  or not trusted. On ice this matters for one tile: the 2018 tile without
  `tessera_source`, which the first count, run as uid 2000, could not open
  (it is mode 0640, owned by uid 0; the R5 Jobs run as uid 0).
  LUCAS rows on a defect tile are left out of the crop head's fit (counted
  per year), for the same reason. Still refused: a wrong shape or
  non-finite values on any tile, which the control never trained on; an
  archive that opens but whose embedding cannot be read, which the
  control's loader would have failed on; a file that is no npz archive
  (`np.load`'s pickle refusal), and one the Job cannot read at all (a
  permission or I/O error is a fault of the environment, not of the tile);
  any defect on a protected holdout
  tile, which is checked as holdout even when the loader's split also puts
  it in validation; and an unreadable or missing embedding on a validation
  tile, which the evaluator reads.

The old all-backbone crop split is not rebuilt: its immutable point identities
are reused, while a new inventory records the promoted embedding bytes.

## Private input manifest

`prepare --inputs <private-json> --out <new-private-directory>` requires these
JSON fields. Every artifact record contains `path` and a reviewed full
`sha256`; there are no automatic "accept current bytes" defaults. A
`teacher_checkpoint` field is refused: the teacher is the control.

| Field | Required artifact |
|---|---|
| `crop_freeze` | Existing crop split MANIFEST.json; binds both parquets |
| `source_index` | Full LUCAS index, including integer `Year` |
| `nfi_freeze` | Completed NFI `manifest.json`; verifies its holdout bytes |
| `baseline_checkpoint` | IM-023 TESSERA control checkpoint: comparison baseline and crop-head teacher |
| `baseline_training_log` | The control's `training_log.json`, beside its checkpoint |
| `cohort` | JSON with explicit original `train` and `val` tile stems |
| `data_dir` | Flat promoted input tile root |
| `label_dir` | The control's (R4's) forest-distilled label root |
| `frac_dir` | Original Trädslag fraction root |

The cohort is the control's resolved membership: the tiles its loader
admitted from the data root by the filename-hash split and the R4 label
sidecars.
`prepare` refuses any other cohort, and a training count outside the
range the control's training log admits (above). The control did not log
its tiles and its pod is gone, so that range is the only check against the
control's actual run; the validation count cannot be checked. If the range
check fails, stop and report rather than substitute a reconstruction: the
control is not retrained, so the validation tiles must be tiles it did not
train on. All indices, inventories and per-tile outputs
remain on private storage. Commit no real IDs, coordinates, tile names or
results to the public repository.

The output `manifest.json` is the commit marker for a preparation bundle.
A failed or interrupted run with no marker is incomplete. Existing directories
are never automatically discarded or restarted. `produce` additionally takes
`--bundle-sha256`, `--runtime-manifest`, `--source-git-sha`, `--image`,
`--device` and a fresh `--out` directory. It reuses the crop-distill image's
source seal and requires its model interpreter. Rebuild that existing runtime
from a reviewed source commit before pinning a real digest; the old image does
not contain this producer.

## Remaining execution boundary

This PR implements and locally verifies preparation, the crop producer,
student runner and paired evaluator. It does **not authorize a training launch**. Before any GPU work, review the private
preparation counts, pin the new image/source, and authorize one measured cell.
Record GPU model/count, extraction and dense-pass seconds, peak VRAM, CPU head
fit seconds, tile/point counts, image/source and input-bundle hashes. Use that
measurement plus a student epoch probe to propose the cost of R5's training
and one control evaluation pass;
GPU-hour cost is a user decision. A single forward pass is not a reliable
estimate of 30-epoch student training cost.

[`scripts/run_r5_tessera.py`](../../scripts/run_r5_tessera.py) supplies the
actual `probe`, `train`, `evaluate` and `evaluate-control` entrypoints. All
require the verified bundle and the sealed runtime. `probe`, `train` and
`evaluate` also take a hash-bound producer/training artifact;
`evaluate-control` takes none and reads the bundle's baseline.
`train` also takes this run's hash-bound `probe_complete` manifest: same
bundle, runtime and production, same arguments except `--epochs` and
`--checkpoint-dir`. Training and both evaluations run on CUDA only, and the
device is part of the evaluation identity.
`probe` and `train` run `train_unified.main()` in process with the control's
arguments as described above, into `r5_student_probe` and `r5_student`. They
refuse to start if an `IMINT_*` variable would override the arguments. They
also refuse if the training code differs from the control's: the declaration
records the sha256 at `59bd048` of every file under `imint/training`,
`imint/fm` and `imint/schema`, and of every repo module that
`train_unified.py`, `im023_retrain.py` and the trainer import. `produce`
checks the same before it starts. The image smoke loads `train_unified.py`
and the trainer but does not check the pin: the image is shared and must
not be frozen to the control's training code. The loader drops a listed tile it cannot find or
that has no label sidecar, so the runner requires the train and validation
counts it reports to equal the bundle's. Each training report retains the canonical producer
manifest, the exact arguments, the resolved cohort counts and the recipe
differences; evaluation carries the complete training manifest identity.

`probe` changes epochs to one, measures elapsed time and peak GPU memory, then
marks the result `probe_complete`. It uses the complete fixed cohort and runs
the recipe check, so a diverging recipe is caught before the 30-epoch run.
`evaluate` (R5) and `evaluate-control` (the bound control) share one
evaluator. It writes actual ordered key/truth hashes,
LULC sample/mask/label hashes, per-point predictions, cached rasters and both
confusion matrices. The LULC mask is `target != 0`, exactly the shared v2
metric. The comparator rejects probe results even if their numeric metrics
happen to meet the criterion. It also checks the training manifest R5's
record carries: completed, no problems, recipe differences only in
`checkpoint_dir`, the evaluated checkpoint its own and not the control's.
The teacher and both evaluated checkpoints must declare the control's
ordered aux channels. LUCAS holdout accuracy never selects an R5 epoch.

Two parts of the control's run are not reproduced. The control ran in
`python:3.11-slim` with torch 2.5.1+cu121 and unpinned timm, numpy, scipy and
scikit-learn at source `59bd048`; R5 runs in the sealed crop-distill image.
The trainer, config, dataset and `train_unified.py` are unchanged between
`59bd048` and this source. The control's membership was not logged (see the
input manifest).

The existing `docker/ladder-crop-distill/build.sh` and Dockerfile build this
code from a committed source SHA. Their archive selection includes all
`config/`, `imint/` and `scripts/` files and the runtime seal hashes the full
payload. CI now selects that image when either R5 entrypoint, its declaration
or the dataset changes; push selection covers the full event commit range.
The image's model smoke imports both new entrypoints.
A real published digest and its CI smoke remain a bootstrap requirement.

Only after review, image publication, the one-cell measurement and budget
approval may an
explicit suspended Kubernetes Job be rendered with real image and input
identities. There is no placeholder Job, no change to `RUNGS`, and no R5 queue
entry. A preparation report or successful synthetic test is not a pilot result.

## Local verification

`python -m pytest tests/test_r5_tessera_pilot.py -q` runs synthetic CPU tests,
including an actual registry TESSERA checkpoint through the existing strict
loader, feature extractor, MLP, dense inference, sidecar write and readback.
A synthetic control is trained through `im023_retrain`'s control arguments,
then R5 through its own (a probe and a training run, one CPU epoch each).
Both are evaluated with verified identical evaluation hashes. The comparison
accepts those records and refuses probes, another baseline checkpoint and
differing evaluation identities. A static test holds R5's arguments to the
control's except the two named flags, and the declared hardware to the
control job.
The integration fixture uses a smaller grid for CPU testing; it does not claim
production resolution performance, production-data readiness or GPU timing.
Tests assert cross-year point and spatial exclusion, source truth integrity, rejected v1 /
empty / wrong-year inputs, immutable bundle bytes, unchanged forest/metadata,
and failed comparisons when evaluation identities differ.
