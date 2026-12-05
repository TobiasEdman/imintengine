#!/usr/bin/env python3
"""Score the IM-023 amendment-2 cells on the frozen NFI holdout (moments 3 and 5).

Run only after Tobias's go and after all six cells' dumps exist. Reads saved
predictions; never constructs a model. Both analyses verify the amendment,
the frozen holdout, this process's source and runtime and every dump, and
sample the frozen NMD rasters for the common coverage of the primary NFI
scoring, as score_nfi_amendment.py does for amendment 1, whose scoring code
this imports.

``primary`` (moment 3, reading 1): amendment 1's primary report on all six
cells (28 folded by the fraction head, the frozen paired report with its own
support, blocks, bootstrap and Holm family, 28 as its own confusion column,
the contorta sensitivity). No verdict, except reading 6's condition 3:
Prithvi f5 not significantly worse than the Prithvi control by the report's
own test.

``mixed`` (moment 5, readings 2, 3, 4 and 6), on amendment 1's populations
and with amendment 1's predictors a-d, plus e/f (TESSERA f5 hard / share
rule) and pe/pf/pb/pc (Prithvi f5 and control, hard / share rule):

- reading 2: step 3's barrblandskog reading with e in a's place, under
  amendment 1's one-sided bounds, SESOI and undefined-bound rule;
- reading 3: F1(e) - F1(a) for barrblandskog, pure tall and pure gran, each
  with a two-sided 95 % interval of the same paired block bootstrap, no Holm;
- reading 6: F1(pe) - F1(pc) for barrblandskog wholly above 0, F1(pe) - F1(pb)
  for pure tall and pure gran not wholly below 0, and condition 3, recomputed
  from the same frozen paired report as ``primary``;
- reading 4: everything again without plots where contorta is at least 30 %
  of the pine volume, descriptive, without verdict.

An undefined interval draws no conclusion and is reported as such.

With ``--amendment1-inference-dir`` (amendment 1's published dumps; the Job
always passes it), both reports also say, per cell, whether main's,
control's and R4's prediction_sha256 equals amendment 1's, read from
amendment 1's dump metadata only. "Tillägg 2, förregistrerat": reported,
conditions nothing; it enters no verdict.

    /opt/venvs/model/bin/python /opt/imintengine/scripts/score_nfi_amendment_f5.py primary \
        --amendment-manifest M --expected-amendment-sha256 S --dump-dir D \
        --amendment1-inference-dir /cephfs/nfi/im023_amendment_2026-11-06/inference \
        --nmd2023 /cephfs/nmd2023/NMD2023bas_v2_1.tif \
        --nmd2018 /cephfs/nmd/nmd2018bas_ogeneraliserad_v1_1.tif --out primary.json
    /opt/venvs/model/bin/python /opt/imintengine/scripts/score_nfi_amendment_f5.py mixed ... --out mixed.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from imint.eval.fieldtruth import restrict_to_frozen
from imint.eval.nfi_amendment import (
    AMENDMENT_PROTOCOL_ID as AMENDMENT_1_PROTOCOL_ID, BLANDSKOG, GRANSKOG, TALLSKOG, _HEX64,
    _matches, contorta_share, derive_barrblandskog, dump_name, total_volume, verify_amendment_dump,
)
from imint.eval.nfi_amendment_f5 import (
    AMENDMENT_1_CELLS, AMENDMENT_CELLS, PRITHVI_PAIR, load_amended_holdout, verify_amendment_source,
)
import score_nfi_amendment as amendment1
from race_rigor_stats import block_ids
from score_nfi_holdout import paired_report, tract_block_frame
from validate_against_nfi import derive_nfi_forest_class

#: Predictor -> (cell, head): amendment 1's a-d and R4, then amendment 2's.
PREDICTORS = {**amendment1.PREDICTORS,
              "e": ("im023_f5", "hard"), "f": ("im023_f5", "share"),
              "pe": ("im023_prithvi_f5", "hard"), "pf": ("im023_prithvi_f5", "share"),
              "pb": ("im023_prithvi_control", "hard"), "pc": ("im023_prithvi_control", "share")}
#: Hard heads without class 28 cannot predict barrblandskog and are not scored for it.
WITH_28 = [name for name, (cell, head) in PREDICTORS.items()
           if head == "share" or AMENDMENT_CELLS[cell] == 29]
EVALUATED = {"blandskog": ("volume", list(PREDICTORS)),
             "barrblandskog": ("volume", WITH_28),
             "tallskog": ("pure", list(PREDICTORS)),
             "granskog": ("pure", list(PREDICTORS))}
CLASS_IDS = amendment1.CLASS_IDS
PURE = ("tallskog", "granskog")


# ── shared ───────────────────────────────────────────────────────────────────

def load_scored_cells(args) -> tuple[pd.DataFrame, dict, dict, dict, dict[str, pd.DataFrame], dict]:
    """Verified frozen holdout, manifests, runtime and one dump per cell, in holdout order."""
    holdout, amendment, base = load_amended_holdout(args.amendment_manifest,
                                                    args.expected_amendment_sha256)
    runtime_identity = verify_amendment_source(amendment, environment="model")
    if args.out.exists():
        raise ValueError("result already exists; choose a new output")
    cells, hashes = {}, {}
    for cell in sorted(amendment["cells"]):
        dump = verify_amendment_dump(args.dump_dir / dump_name(cell), cell, amendment)
        selected = restrict_to_frozen(dump, holdout)
        if not np.array_equal(selected["nfi_forest"].to_numpy(), holdout["nfi_forest"].to_numpy()):
            raise ValueError(f"{cell}: truth differs from frozen observations")
        cells[cell] = selected
        hashes[cell] = dump.attrs["authenticated_sha256"]
    return holdout, amendment, base, runtime_identity, cells, hashes


def amendment_1_predictions(directory: Path, amendment: dict, hashes: dict) -> dict:
    """Per cell of amendment 1's (main, control, r4): whether this amendment's
    prediction_sha256 equals amendment 1's. Descriptive, never a verdict.

    The digest covers the whole dump, fraction shares included: equal means
    identical predictions, unequal does not by itself mean the hard classes
    differ. Reads only amendment 1's dump metadata, and refuses one that is
    missing or is not amendment 1's dump of the same checkpoint for that cell.
    """
    records, problems = {}, []
    for cell in sorted(AMENDMENT_1_CELLS):
        path = directory / (dump_name(cell) + ".meta.json")
        if not path.is_file():
            problems.append(f"missing: {path}")
            continue
        meta = json.loads(path.read_text())
        if (meta.get("cell") != cell or meta.get("amendment_protocol_id") != AMENDMENT_1_PROTOCOL_ID
                or meta.get("holdout_manifest_sha256") != amendment["amendment_1"]["manifest_sha256"]
                or meta.get("checkpoint_sha256") != amendment["cells"][cell]["checkpoint"]["sha256"]
                or not _matches(_HEX64, meta.get("prediction_sha256"))):
            problems.append(f"not amendment 1's dump of this {cell} checkpoint: {path}")
            continue
        records[cell] = {"amendment_1_prediction_sha256": meta["prediction_sha256"],
                         "prediction_sha256": hashes[cell],
                         "prediction_sha256_equal": meta["prediction_sha256"] == hashes[cell]}
    if problems:
        raise ValueError("amendment 1's dump metadata refused:\n" + "\n".join(problems))
    return records


def paired_condition(report: dict, treated: str, control: str) -> dict:
    """Reading 6, condition 3: ``treated`` is not significantly worse than
    ``control`` by the paired report's own test (Holm-adjusted block
    sign-flip p < 0.05 and a 95 % block-bootstrap interval excluding 0, in
    the control's favour)."""
    a, b = sorted((treated, control))
    pair = report["pairs"][f"{a} vs {b}"]
    lower, upper = pair["diff_ci95"]          # OA(a) - OA(b)
    worse = bool(pair["difference_supported"] and (lower > 0 if a == control else upper < 0))
    return {"pair": f"{a} vs {b}", "treated": treated, "control": control,
            "oa_diff": pair["oa_diff"], "diff_ci95": pair["diff_ci95"],
            "block_signflip_holm": pair["block_signflip_holm"],
            "difference_supported": pair["difference_supported"],
            "significantly_worse": worse, "holds": not worse}


def prithvi_condition_3(holdout: pd.DataFrame, cells: dict[str, pd.DataFrame],
                        baselines: dict, protocol: dict) -> dict:
    """Condition 3 from the frozen paired report on all six cells, 28 folded."""
    report = paired_report(holdout, amendment1.primary_predictions(cells), baselines, protocol)
    return paired_condition(report, *PRITHVI_PAIR)


# ── moment 3 ─────────────────────────────────────────────────────────────────

def primary_report(holdout: pd.DataFrame, cells: dict[str, pd.DataFrame],
                   baselines: dict, protocol: dict, amendment_protocol: dict) -> dict:
    report = amendment1.primary_report(holdout, cells, baselines, protocol, amendment_protocol)
    return dict(report, schema="nfi-amendment-f5-primary-v1",
                reading_6_condition_3=paired_condition(report["primary"], *PRITHVI_PAIR))


# ── moment 5 ─────────────────────────────────────────────────────────────────

def predictor_labels(cells: dict[str, pd.DataFrame], protocol: dict) -> dict[str, np.ndarray]:
    return {name: (cells[cell]["model_pred"].to_numpy(dtype=np.int64) if head == "hard"
                   else amendment1.share_rule(cells[cell], protocol))
            for name, (cell, head) in PREDICTORS.items()}


def wholly_above_zero(interval: list) -> bool | None:
    lower, _ = interval
    return None if lower is None else bool(lower > 0)


def wholly_below_zero(interval: list) -> bool | None:
    _, upper = interval
    return None if upper is None else bool(upper < 0)


def evaluate(truth: dict[str, np.ndarray], labels: dict[str, np.ndarray], blocks: np.ndarray,
             populations: dict[str, np.ndarray], protocol: dict) -> dict:
    """Metrics, readings 2, 3 and 6 (conditions 1-2) on one population pair.

    The bootstrap draws are amendment 1's: one seeded resample of whole
    blocks per population, shared by every predictor and comparison.
    """
    samples = {}
    for name, mask in populations.items():
        n_blocks = len(np.unique(blocks[mask]))
        rng = np.random.default_rng(protocol["bootstrap_seed"])
        samples[name] = rng.integers(0, n_blocks, size=(protocol["bootstrap_samples"], n_blocks))
    metrics, draws = {}, {}
    for cls, (population, names) in EVALUATED.items():
        mask = populations[population]
        t = truth[cls][mask]
        predicted = {n: labels[n][mask] == CLASS_IDS[cls] for n in names}
        metrics[cls] = {n: amendment1.class_metrics(t, p) for n, p in predicted.items()}
        draws[cls] = amendment1.block_f1_draws(t, predicted, blocks[mask], samples[population])

    def bounded(cls, x, y, bound):
        return amendment1.compare(draws[cls], metrics[cls], x, y,
                                  protocol["condition_bound_quantiles"],
                                  bound=bound, sesoi=protocol["sesoi"])

    def interval(cls, x, y):
        return amendment1.compare(draws[cls], metrics[cls], x, y,
                                  protocol["pairwise_interval_quantiles"])

    pure_cost = {cls: bounded(cls, "e", "b", "upper") for cls in PURE}
    reading_2 = {"condition_1": bounded("barrblandskog", "c", "e", "lower"),
                 "condition_2": dict(pure_cost, holds=amendment1._kleene_any(
                     [pure_cost[cls]["holds"] for cls in PURE]))}
    reading_3 = {"barrblandskog": interval("barrblandskog", "e", "a")}
    reading_3["barrblandskog"]["better"] = wholly_above_zero(reading_3["barrblandskog"]["interval"])
    reading_3["barrblandskog"]["worse"] = wholly_below_zero(reading_3["barrblandskog"]["interval"])
    for cls in PURE:
        reading_3[cls] = interval(cls, "e", "a")
        reading_3[cls]["cost"] = wholly_below_zero(reading_3[cls]["interval"])
    condition_1 = interval("barrblandskog", "pe", "pc")
    condition_1["holds"] = wholly_above_zero(condition_1["interval"])
    condition_2 = {}
    for cls in PURE:
        condition_2[cls] = interval(cls, "pe", "pb")
        below = wholly_below_zero(condition_2[cls]["interval"])
        condition_2[cls]["holds"] = None if below is None else not below
    condition_2["holds"] = amendment1._kleene_all([condition_2[cls]["holds"] for cls in PURE])
    descriptive = {cls: amendment1.compare(draws[cls], metrics[cls], "d", "a",
                                           protocol["condition_bound_quantiles"])
                   for cls in ("barrblandskog", "blandskog")}
    return {"observations": {name: int(mask.sum()) for name, mask in populations.items()},
            "metrics": metrics, "reading_2": reading_2, "reading_3": reading_3,
            "reading_6": {"condition_1": condition_1, "condition_2": condition_2},
            "descriptive_d_minus_a": descriptive}


def verdicts(evaluation: dict, condition_3: dict) -> dict:
    """Readings 2, 3 and 6. Reading 2 keeps amendment 1's rule: an undefined
    bound is a condition not met. Readings 3 and 6 draw no conclusion from an
    undefined interval unless another interval already decides them. Reading
    3's barrblandskog interval that spans 0 shows no difference, which is not
    the same as f5 being worse (wholly below 0)."""
    r2 = evaluation["reading_2"]
    derive = amendment1._kleene_all([r2["condition_1"]["holds"], r2["condition_2"]["holds"]])
    r3 = evaluation["reading_3"]
    barr = r3["barrblandskog"]
    cost = amendment1._kleene_any([r3[cls]["cost"] for cls in PURE])
    r6 = evaluation["reading_6"]
    good = amendment1._kleene_all([r6["condition_1"]["holds"], r6["condition_2"]["holds"],
                                   condition_3["holds"]])
    return {
        "reading_2_barrblandskog": "derive_from_shares" if derive is True else "keep_class",
        "reading_3": {
            "barrblandskog": ("no_conclusion" if barr["better"] is None else "better" if barr["better"]
                              else "worse" if barr["worse"] else "no_difference_shown"),
            "pure_classes": {True: "cost", False: "no_cost_shown", None: "no_conclusion"}[cost]},
        "reading_6_prithvi_f5": {True: "good_results", False: "not_good_results",
                                 None: "no_conclusion"}[good],
    }


def mixed_report(holdout: pd.DataFrame, cells: dict[str, pd.DataFrame], covered: np.ndarray,
                 protocol: dict, condition_3: dict) -> dict:
    """Moment 5 on the primary scoring's support: every covered frozen plot-year with volume."""
    recomputed = np.array([derive_nfi_forest_class(row, dominant_frac=protocol["truth_dominant_fraction"])
                           or 0 for _, row in holdout.iterrows()])
    if not np.array_equal(recomputed, holdout["nfi_forest"].to_numpy(dtype=int)):
        raise ValueError("species volumes do not reproduce the frozen truth v1")
    blocks = block_ids(tract_block_frame(holdout), protocol["block_km"])[covered]
    selected = holdout.loc[covered].reset_index(drop=True)
    labels = {name: values[covered] for name, values in predictor_labels(cells, protocol).items()}
    volume = total_volume(selected) > 0
    barr = derive_barrblandskog(selected, species_fraction=protocol["barrblandskog_species_fraction"])
    pure = volume & ~barr
    kept = contorta_share(selected) < protocol["contorta_sensitivity_fraction"]
    v1 = selected["nfi_forest"].to_numpy(dtype=int)
    truth = {"blandskog": v1 == BLANDSKOG, "barrblandskog": barr,
             "tallskog": v1 == TALLSKOG, "granskog": v1 == GRANSKOG}
    primary = evaluate(truth, labels, blocks, {"volume": volume, "pure": pure}, protocol)
    sensitivity = evaluate(truth, labels, blocks,
                           {"volume": volume & kept, "pure": pure & kept}, protocol)
    return {
        "schema": "nfi-amendment-f5-mixed-forest-v1",
        "support": {"covered_frozen_observations": int(covered.sum()),
                    "excluded_without_volume": int((~volume).sum()),
                    "derived_barrblandskog": int(barr.sum()),
                    "excluded_in_sensitivity_contorta": int((volume & ~kept).sum())},
        "predictors": {name: {"cell": cell, "head": head} for name, (cell, head) in PREDICTORS.items()},
        "primary": primary,
        "sensitivity_without_contorta_plots": sensitivity,
        "reading_6_condition_3": condition_3,
        "verdict": verdicts(primary, condition_3),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="analysis", required=True)
    for name in ("primary", "mixed"):
        p = sub.add_parser(name)
        p.add_argument("--amendment-manifest", type=Path, required=True)
        p.add_argument("--expected-amendment-sha256", required=True,
                       help="amendment digest approved at go/no-go")
        p.add_argument("--dump-dir", type=Path, required=True)
        p.add_argument("--amendment1-inference-dir", type=Path,
                       help="amendment 1's published dumps: report whether main, control and r4 "
                            "predict as there (descriptive)")
        p.add_argument("--nmd2023", type=Path, required=True)
        p.add_argument("--nmd2018", type=Path)
        p.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    holdout, amendment, base, runtime_identity, cells, hashes = load_scored_cells(args)
    # Before any sampling or bootstrap, so a refused input costs nothing.
    as_in_amendment_1 = (None if args.amendment1_inference_dir is None
                         else amendment_1_predictions(args.amendment1_inference_dir, amendment, hashes))
    baselines = amendment1.sample_baselines(holdout, base, args)
    if args.analysis == "primary":
        report = primary_report(holdout, cells, baselines, base["protocol"], amendment["protocol"])
    else:
        report = mixed_report(holdout, cells, amendment1.common_coverage(baselines),
                              amendment["protocol"],
                              prithvi_condition_3(holdout, cells, baselines, base["protocol"]))
    report.update(amendment1.provenance(amendment, runtime_identity, hashes),
                  amendment_1_predictions=as_in_amendment_1)
    amendment1.write_report(args.out, report)


if __name__ == "__main__":
    main()
