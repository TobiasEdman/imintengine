# R5 TESSERA pilot Jobs on ice

> **Status: closed 2026-12-28.** All seven steps ran; Tobias closed the pilot
> and the outcome is recorded privately. These manifests are kept as the
> record of what ran. They cannot run again as written: on 2026-12-30 the
> outputs under `/cephfs/r5` moved from the PVC `imint-data` on ice to
> icekube (namespace `prithvi-training-default`, PVC `training-data-cephfs`,
> `/cephfs/r5`, same layout, every file checked by sha256), and the ice copy
> was deleted on Tobias's go. Do not restart R5 without his order.

Seven Jobs, one per step of
[`docs/experiments/r5_tessera_pilot.md`](../../docs/experiments/r5_tessera_pilot.md),
in namespace `mmm-nlp-group` on the PVC `imint-data`. Tobias gave the go to
train (probe and 30-epoch run) on 2026-12-10; the GPU cost is his decision.

| Step | File | Hardware | Writes |
|---|---|---|---|
| 1 | `r5-prepare-job.yaml` | CPU, kube-ice-worker | `/cephfs/r5/2026-12-10c/prepare/` |
| 2 | `r5-produce-job.yaml` | 1× 2080 Ti | `…/produce/` |
| 3 | `r5-probe-job.yaml` | 1× H100 NVL, the control's profile | `…/probe/` |
| 4 | `r5-train-job.yaml` | 1× H100 NVL, the control's profile and 12 h cap | `…/train/` |
| 5 | `r5-evaluate-control-job.yaml` | 1× 2080 Ti | `…/evaluate-control/` |
| 6 | `r5-evaluate-r5-job.yaml` | 1× 2080 Ti | `…/evaluate-r5/` |
| 7 | `r5-compare-job.yaml` | CPU, kube-ice-worker | `…/compare/` |

Each Job mounts the PVC read-only except its own step directory, runs the
image's fail-closed runtime preflight, and refuses before any model runs
unless every file it reads from an earlier step exists with the sha256 that
step printed. Every R5 script also re-verifies those bytes itself.

## Pinning and filling the placeholders

1. The image and source are pinned to `f899a25` (#194) and the image
   build-pipeline-images published and signed for it (run 49662384840,
   `sha256:d48e2849…ddc0`).
2. Run the steps in order. Each step's log ends with
   `<step> output <path> sha256 <hex>`. Copy that `<hex>` into the matching
   placeholder of every later step before creating it:

   | From step | Placeholder | Used by |
   |---|---|---|
   | prepare | `REPLACE_WITH_BUNDLE_SHA256` | produce, probe, train, evaluate-control, evaluate-r5 |
   | produce | `REPLACE_WITH_PRODUCE_SHA256` | probe, train |
   | probe | `REPLACE_WITH_PROBE_SHA256` | train |
   | train | `REPLACE_WITH_TRAIN_SHA256` | evaluate-r5 |
   | evaluate-control | `REPLACE_WITH_CONTROL_RECORD_SHA256` | compare |
   | evaluate-r5 | `REPLACE_WITH_R5_RECORD_SHA256` | compare |

   Never guess a value: a placeholder or a wrong digest refuses the step. If
   a log is lost, read the file's sha256 on the PVC with a read-only pod.
3. `kubectl --context ice create --dry-run=server -f <file>` before each
   create.

Steps 5 and 6 may run in parallel once their inputs exist; step 5 needs only
the bundle. The comparison's log shows no result, only the report's digest.

## When a step fails

Outputs are create-only and never deleted. A failed or interrupted step gets
a fresh output directory: change the date component of that Job's writable
subPath (for example `2026-12-10` to `2026-12-10b`) and the matching bound
paths in every later Job, then fill their bindings from the new run's log line.
Keep the failed directory as evidence.

`/cephfs/r5/2026-12-10/prepare/` is such evidence: the 2026-12-13 attempt
wrote `cohort.json` and `inputs.json` there and then refused tiles with
TESSERA defects (#192 made those report-only). The run continues under
`/cephfs/r5/2026-12-10b/`, all seven steps.

`/cephfs/r5/2026-12-10b/prepare/` holds the 2026-12-15 attempt's `cohort.json`
and `inputs.json`: it refused 246 protected points inside training footprints
(#194 made that a report). The run continues under `/cephfs/r5/2026-12-10c/`,
all seven steps.
