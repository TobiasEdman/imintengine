"""IM-023 amendment 2 to the 2026-10-27 NFI freeze: TESSERA f5 and the Prithvi pair.

Tobias 2026-12-05 (docs/experiments/class-separability/retrain_five_forest.md,
"Tillägg 2, förregistrerat"): a second amendment to the same freeze, with
its own protocol id, manifest, cells and code pin, built as amendment 1
(``imint.eval.nfi_amendment``), which is left untouched. Six cells, all
re-inferred here with one code pin and one sealed image: TESSERA f5 (the
pre-registered checkpoint, its sha256 pinned here), main, control and R4
(amendment 1's checkpoints, read from amendment 1's manifest by its approved
digest; R4 must still be the frozen ``tessera_r4`` checkpoint), and
Prithvi-600M f5 with its 28-class control.

Amendment 1's binding, rules and runtime checks are imported, not copied:
``bind_base`` (frozen holdout and the R4 identity), ``verify_amendment_dump``
and ``sealed_runtime`` read everything they check from the manifest they
are given. What is locked to amendment 1's constants (identity, roster,
protocol) is rewritten here for amendment 2; its protocol repeats amendment
1's constants literally, and a test holds them equal, so readings 1, 2 and 4
run under amendment 1's bounds, SESOI, bootstrap and undefined-bound rule.
Readings 3 and 6 add two-sided 95 % intervals of the same paired block
bootstrap, without Holm correction, frozen here as protocol keys that the
prepare step copies into the manifest and every consumer requires verbatim.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from imint.eval.fieldtruth import NFI_KEY, evaluation_runtime_identity, sha256_file
from imint.eval.nfi_amendment import (
    AMENDMENT_CELLS as AMENDMENT_1_CELLS, AMENDMENT_SCHEMA,
    AMENDMENT_SOURCE_FILES as AMENDMENT_1_SOURCE_FILES, BASE_MANIFEST_SHA256, BASE_R4_CELL,
    CELL_HEAD, _HEX40, _HEX64, _IMAGE_REF, _matches, bind_base, sealed_runtime,
    validate_amendment_structure as validate_amendment_1_structure,
)

AMENDMENT_PROTOCOL_ID = "nfi-freeze-2026-10-27-amendment-im023-f5-v1"

#: The approved digest of amendment 1's manifest (k8s/im023/eval/nfi-amendment-inference-job.yaml),
#: whose main, control and r4 checkpoints amendment 2's must be.
AMENDMENT_1_MANIFEST_SHA256 = "40318a71e8c01edd302e4fafbac8ea660a530a22a7e6eb124b86395c3208ce97"
#: TESSERA f5's checkpoint, pre-registered in "Tillägg 2, förregistrerat".
TESSERA_F5_CHECKPOINT_SHA256 = "b5f8b3b8a9a2fb6edc174cba05ecca600eaa29fe750967225683705fb2a185ee"

#: Cell -> number of classes of its hard head.
AMENDMENT_CELLS = {"im023_f5": 29, "im023_main": 29, "im023_control": 28, "r4": 28,
                   "im023_prithvi_f5": 29, "im023_prithvi_control": 28}
#: Cell -> the frozen cell whose backbone and crop prepare copies into it. Both
#: Prithvi cells copy prithvi600m_r4's, so the pair shares backbone and crop by
#: construction; of the pair's recipe, prepare compares only what it reads from
#: the two checkpoints: input contract and temporal frames.
BACKBONE_CELL = {"im023_f5": BASE_R4_CELL, "im023_main": BASE_R4_CELL,
                 "im023_control": BASE_R4_CELL, "r4": BASE_R4_CELL,
                 "im023_prithvi_f5": "prithvi600m_r4", "im023_prithvi_control": "prithvi600m_r4"}
#: Reading 6: Prithvi f5 against the control trained beside it with the same recipe.
PRITHVI_PAIR = ("im023_prithvi_f5", "im023_prithvi_control")

#: Fixed before any amendment-2 result exists; the prepare step copies it into
#: the manifest and every consumer requires it verbatim. The keys down to
#: "undefined_bound" are amendment 1's, value for value (readings 1, 2, 4).
AMENDMENT_PROTOCOL = {
    "truth": "frozen_nfi_forest_v1",
    "truth_dominant_fraction": 0.7,
    "head": CELL_HEAD,
    "fraction_order": ["tall", "gran", "trivial", "adel"],
    "primary_rule": "class_head_then_28_to_tallskog_if_tall_ge_gran_else_granskog",
    "share_rule_dominant_fraction": 0.7,
    "share_rule_species_fraction": 0.7,
    "forest_floor": 0.1,
    "barrblandskog_truth": "v1_conifer_then_species_split",
    "barrblandskog_species_fraction": 0.7,
    "contorta_sensitivity_fraction": 0.3,
    "bootstrap_seed": 20260818,
    "bootstrap_samples": 10000,
    "block_km": 50,
    "block_assignment": "50km_grid_at_frozen_tract_year_centroid",
    "sesoi": 0.02,
    "condition_bound_quantiles": [0.05, 0.95],
    "undefined_bound": "condition_not_met",
    # Readings 3 and 6 (Tobias 2026-11-29 and 2026-12-02): the 2.5 % and
    # 97.5 % quantiles of the same paired block bootstrap, no Holm correction.
    "pairwise_interval_quantiles": [0.025, 0.975],
    "pairwise_multiplicity": "none",
    "pairwise_rule": "better_if_interval_wholly_above_0_cost_if_wholly_below_0",
    # An interval left undefined by an undefined-F1 draw: no conclusion, reported.
    "undefined_interval": "no_conclusion",
    # Reading 6, condition 3: read in the frozen paired report (reading 1).
    "prithvi_condition_3": "f5_not_significantly_worse_than_control_by_the_paired_report_test",
}

AMENDMENT_SOURCE_FILES = AMENDMENT_1_SOURCE_FILES | {
    "imint/eval/nfi_amendment_f5.py", "scripts/prepare_nfi_amendment_f5.py",
    "scripts/nfi_amendment_f5_checkpoints.py",
    "scripts/infer_nfi_amendment_f5.py", "scripts/score_nfi_amendment_f5.py",
}


# ── manifest ─────────────────────────────────────────────────────────────────

def validate_amendment_structure(amendment: dict) -> None:
    """Reject an incomplete amendment even when its digest was approved."""
    base = amendment.get("base", {})
    cells = amendment.get("cells", {})
    if (amendment.get("schema") != AMENDMENT_SCHEMA
            or amendment.get("protocol_id") != AMENDMENT_PROTOCOL_ID
            or amendment.get("identity") != NFI_KEY
            or amendment.get("protocol") != AMENDMENT_PROTOCOL
            or base.get("manifest_sha256") != BASE_MANIFEST_SHA256
            or not isinstance(base.get("manifest_path"), str)
            or not _matches(_HEX64, base.get("holdout_sha256"))
            or type(base.get("holdout_observations")) is not int
            or amendment.get("amendment_1", {}).get("manifest_sha256") != AMENDMENT_1_MANIFEST_SHA256
            or set(cells) != set(AMENDMENT_CELLS)
            or not AMENDMENT_SOURCE_FILES <= set(amendment.get("source_sha256", {}))):
        raise ValueError("incomplete amendment identity, base, roster, source or protocol")
    for name, cell in cells.items():
        checkpoint = cell.get("checkpoint", {})
        if (cell.get("num_classes") != AMENDMENT_CELLS[name] or cell.get("head") != CELL_HEAD
                or not isinstance(cell.get("backbone"), str) or type(cell.get("img_size")) is not int
                or type(cell.get("num_temporal_frames")) is not int
                or not _matches(_HEX64, checkpoint.get("sha256"))
                or type(checkpoint.get("bytes")) is not int
                or not isinstance(cell.get("input_contract"), dict)):
            raise ValueError(f"incomplete amendment cell: {name}")
    if len({cell["checkpoint"]["sha256"] for cell in cells.values()}) != len(cells):
        raise ValueError("amendment cells must pin distinct checkpoints")
    # Every consumer re-checks the f5 pin, as bind_base re-checks r4 against the freeze.
    if cells["im023_f5"]["checkpoint"]["sha256"] != TESSERA_F5_CHECKPOINT_SHA256:
        raise ValueError("im023_f5 is not the pinned TESSERA f5 checkpoint")
    if any(not _matches(_HEX64, h) for h in amendment["source_sha256"].values()):
        raise ValueError("invalid amendment source digest")
    runtime = amendment.get("preparation_runtime", {})
    if (not _matches(_HEX40, amendment.get("git_sha"))
            or runtime.get("source", {}).get("git_sha") != amendment["git_sha"]
            or not _matches(_HEX64, runtime.get("source", {}).get("payload_sha256"))
            or not _matches(_IMAGE_REF, amendment.get("runtime_image"))
            or runtime.get("image", {}).get("ref") != amendment["runtime_image"]
            or not _matches(_HEX64, runtime.get("runtime_manifest", {}).get("sha256"))
            or not isinstance(runtime.get("runtime_manifest", {}).get("path"), str)):
        raise ValueError("incomplete amendment runtime identity")


def load_amendment_1(manifest_path: str | Path) -> dict:
    """Amendment 1's manifest by its approved digest and amendment 1's own
    structure check; never its runtime, holdout or tiles: amendment 2 reads
    only the checkpoints amendment 1 pinned."""
    payload = Path(manifest_path).read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != AMENDMENT_1_MANIFEST_SHA256:
        raise ValueError("amendment 1's manifest differs from its approved SHA256")
    amendment_1 = json.loads(payload)
    validate_amendment_1_structure(amendment_1)
    amendment_1["_manifest_sha256"] = digest
    return amendment_1


def load_amended_holdout(
    manifest_path: str | Path, expected_manifest_sha256: str,
) -> tuple[pd.DataFrame, dict, dict]:
    """(frozen holdout, amendment, base manifest), or an error."""
    payload = Path(manifest_path).read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if not _matches(_HEX64, expected_manifest_sha256) or digest != expected_manifest_sha256:
        raise ValueError("amendment manifest differs from the approved SHA256")
    amendment = json.loads(payload)
    amendment["_manifest_sha256"] = digest
    validate_amendment_structure(amendment)
    holdout, base = bind_base(amendment)
    return holdout, amendment, base


# ── runtime ──────────────────────────────────────────────────────────────────

def verify_amendment_source(amendment: dict, *, environment: str) -> dict:
    """Reauthenticate the amendment's code and sealed runtime in this process."""
    validate_amendment_structure(amendment)
    root = Path(__file__).resolve().parents[2]
    for relative, expected in amendment["source_sha256"].items():
        if sha256_file(root / relative) != expected:
            raise ValueError(f"evaluation code differs from the amendment's source: {relative}")
    prepared = amendment["preparation_runtime"]
    runtime = sealed_runtime(root, Path(prepared["runtime_manifest"]["path"]),
                             source_git_sha=amendment["git_sha"],
                             image_ref=amendment["runtime_image"], environment=environment)
    if runtime != prepared:
        raise ValueError("execution runtime differs from the amendment's runtime")
    return evaluation_runtime_identity(amendment)
