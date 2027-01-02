"""The held-out LUCAS Jobs on ice: one sealed image, pinned inputs, no overwrite.

Parses k8s/im023/lucas_heldout/ and runs each Job's own preflight and publish
code against a temporary directory. Nothing here contacts a cluster.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import pandas as pd
import pytest

yaml = pytest.importorskip("yaml")

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts")]

from imint.eval.nfi_amendment import BASE_MANIFEST_SHA256  # noqa: E402
from build_lucas_heldout_index import TILE_SIZE_PX  # noqa: E402
from score_lucas_heldout import CELLS, PROTOCOL  # noqa: E402
from tests.test_im023_eval2_jobs import (  # noqa: E402
    APPROVED_MANIFEST_SHA256, EVAL2, IMAGE, JOBS as EVAL2_JOBS, PROTECTED, QUOTA, SOURCE_SHA,
    assoc, container, env, heredoc, invocations, pod, run_code, script,
)

DIRECTORY = REPO / "k8s" / "im023" / "lucas_heldout"
JOBS = {"index": "lucas-heldout-index-job.yaml", "validation": "lucas-heldout-validation-job.yaml",
        "scoring": "lucas-heldout-scoring-job.yaml"}
BASE = "/cephfs/ladder_eval/im023/lucas_heldout_2026-12-07"
INDEX = f"{BASE}/index/lucas_heldout_index.parquet"
FREEZE = "/cephfs/nfi/nfi_holdout_freeze_2026-10-27/manifest.json"
#: Never written: the freeze, both amendments and their LUCAS runs.
NEVER_WRITTEN = (*PROTECTED, "nfi/im023_amendment2_2026-12-05",
                 "ladder_eval/im023/lucas_amendment2_2026-12-05")
#: ice's CPU workers (a CPU pod once landed on an H100 node, 2026-12-01).
CPU_NODES = ["kube-ice-worker-1-610622a7", "kube-ice-worker-2-a90491cb",
             "kube-ice-worker-3-fd8e9aa4"]


def load(name: str) -> dict:
    return yaml.safe_load((DIRECTORY / JOBS[name]).read_text())


def eval2(name: str) -> dict:
    return yaml.safe_load((EVAL2 / EVAL2_JOBS[name]).read_text())


def call(name: str) -> tuple[str, str, list[str]]:
    (found,) = invocations(script(load(name)))
    return found


def flag(argv: list[str], name: str) -> str:
    return argv[argv.index(name) + 1]


def test_every_job_runs_on_ice_in_one_sealed_image_and_installs_nothing():
    images = {container(load(name))["image"] for name in JOBS}
    assert len(images) == 1 and IMAGE.fullmatch(images.pop())
    sources = {env(load(name))["SOURCE_GIT_SHA"] for name in JOBS}
    assert len(sources) == 1 and SOURCE_SHA.fullmatch(sources.pop())
    for name in JOBS:
        doc = load(name)
        spec = pod(doc)
        assert doc["metadata"]["namespace"] == "mmm-nlp-group", name
        assert doc["metadata"]["labels"]["task"] == "0188", name
        assert doc["spec"]["template"]["metadata"]["labels"] == doc["metadata"]["labels"], name
        assert "imagePullSecrets" not in spec, name
        assert doc["spec"]["backoffLimit"] == 0 and doc["spec"]["ttlSecondsAfterFinished"] > 0
        assert "activeDeadlineSeconds" not in doc["spec"] and spec["activeDeadlineSeconds"] > 0, name
        resources = container(doc)["resources"]
        assert resources["requests"] == resources["limits"], name   # ice admission
        assert int(resources["requests"]["cpu"]) <= QUOTA["cpu"]
        assert int(resources["requests"]["memory"].removesuffix("Gi")) <= QUOTA["memory_gi"]
        assert container(doc)["securityContext"] == {
            "allowPrivilegeEscalation": False, "readOnlyRootFilesystem": True,
            "capabilities": {"drop": ["ALL"]}}, name
        assert env(doc)["IMAGE_REF"] == container(doc)["image"], name
        text = script(doc)
        assert text.startswith("set -euo pipefail\n"), name
        for forbidden in ("pip install", "apt-get", "git ", "python3 ", "kubectl", ":latest"):
            assert forbidden not in text, (name, forbidden)


def test_image_and_source_are_pinned_together_never_half():
    image, source = container(load("index"))["image"], env(load("index"))["SOURCE_GIT_SHA"]
    assert ("REPLACE_WITH" in image) == ("REPLACE_WITH" in source)


def test_gpu_step_runs_on_a_2080ti_and_cpu_steps_on_ice_workers_without_a_gpu():
    for name in JOBS:
        doc = load(name)
        spec = pod(doc)
        gpus = container(doc)["resources"]["requests"].get("nvidia.com/gpu")
        if name == "validation":
            assert gpus == "1" and spec["nodeSelector"] == {"accelerator": "nvidia-gtx-2080ti"}
            assert "affinity" not in spec
        else:
            assert gpus is None and env(doc)["CUDA_VISIBLE_DEVICES"] == ""
            assert "nodeSelector" not in spec
            (term,) = spec["affinity"]["nodeAffinity"][
                "requiredDuringSchedulingIgnoredDuringExecution"]["nodeSelectorTerms"]
            assert term == {"matchExpressions": [{"key": "kubernetes.io/hostname",
                                                  "operator": "In", "values": CPU_NODES}]}


def test_data_is_read_only_except_one_new_subpath_per_step():
    writable = {}
    for name in JOBS:
        doc = load(name)
        assert pod(doc)["securityContext"]["runAsUser"] == 0
        assert pod(doc)["volumes"][0] == {"name": "data",
                                          "persistentVolumeClaim": {"claimName": "imint-data"}}
        mounts = container(doc)["volumeMounts"]
        data = [m for m in mounts if m["name"] == "data"]
        assert data[0] == {"name": "data", "mountPath": "/cephfs", "readOnly": True}
        (out,) = data[1:]
        assert not out.get("readOnly") and out["mountPath"] == "/cephfs/" + out["subPath"]
        assert not any(out["subPath"].startswith(p) for p in NEVER_WRITTEN), name
        assert {m["name"] for m in mounts} == {"data", "scratch"}
        assert re.search(rf"^OUT={re.escape(out['mountPath'])}$", script(doc), re.M), name
        writable[name] = out["mountPath"]
    assert writable == {name: f"{BASE}/{name}" for name in JOBS}


def test_each_step_runs_the_model_interpreter_after_the_runtime_preflight():
    for name in JOBS:
        text = script(load(name))
        environment, _, _ = call(name)
        assert environment == "model", name
        runtime = text.index("/opt/imintengine/scripts/crop_distill_provenance.py verify-runtime")
        assert runtime < text.index("<<'INPUTS'") < text.index("/opt/venvs/model/bin/python -u"), name
        joined = re.sub(r"\\\n\s*", " ", text[runtime:])
        assert joined.splitlines()[0].split("verify-runtime", 1)[1].split() == [
            "--source-git-sha", '"$SOURCE_GIT_SHA"', "--image-ref", '"$IMAGE_REF"',
            "--runtime-manifest", "/opt/provenance/runtime.json"], name


def test_the_image_smoke_covers_every_script_the_jobs_run():
    smoke = (REPO / "docker" / "ladder-crop-distill" / "runtime_smoke.py").read_text()
    model = smoke[smoke.index("def smoke_model"):smoke.index("def smoke_scoring")]
    for name in JOBS:
        _, rel, _ = call(name)
        assert f'"{rel}"' in model, rel


def test_invoked_scripts_declare_every_flag():
    for name in JOBS:
        _, rel, argv = call(name)
        source = (REPO / rel).read_text()
        for option in (a for a in argv if a.startswith("--")):
            assert f'"{option}"' in source, (name, rel, option)


def test_the_index_job_pins_the_preregistered_inputs_and_count():
    doc = load("index")
    _, rel, argv = call("index")
    assert rel == "scripts/build_lucas_heldout_index.py"
    assert flag(argv, "--out") == "$OUT/lucas_heldout_index.parquet"
    assert f"{BASE}/index/lucas_heldout_index.parquet" == INDEX
    assert flag(argv, "--freeze-manifest") == "$FREEZE" and f"FREEZE={FREEZE}" in script(doc)
    (_, _, prepared), = invocations(script(eval2("prepare")))
    assert flag(prepared, "--base-manifest") == FREEZE
    assert env(doc)["FREEZE_SHA256"] == BASE_MANIFEST_SHA256
    prereg = (REPO / "docs" / "experiments" / "class-separability"
              / "retrain_five_forest.md").read_text()
    for variable in ("TRUTH_SHA256", "TRAINING_SHA256"):
        digest = env(doc)[variable]
        assert re.fullmatch(r"[0-9a-f]{64}", digest) and f"`{digest[:8]}…`" in prereg, variable
    for option, variable in (("--truth-sha256", "TRUTH_SHA256"),
                             ("--training-manifest-sha256", "TRAINING_SHA256"),
                             ("--freeze-manifest-sha256", "FREEZE_SHA256")):
        assert flag(argv, option) == f'${variable}'
    counts = flag(argv, "--expected-counts")
    assert counts == "/opt/imintengine/config/lucas_heldout_expected_counts.json"
    assert (REPO / counts.removeprefix("/opt/imintengine/")).is_file()


def test_validation_runs_amendment_2s_cells_flags_and_checkpoints_on_the_heldout_index():
    text = script(load("validation"))
    lucas2 = script(eval2("lucas"))
    assert assoc(text, "CKPT") == assoc(lucas2, "CKPT")
    assert assoc(text, "BACKBONE") == assoc(lucas2, "BACKBONE")
    loop = re.search(r"^for CELL in (.+); do$", text, re.M)[1].split()
    assert loop == re.search(r"^for CELL in (.+); do$", lucas2, re.M)[1].split()
    assert sorted(loop) == sorted(CELLS)
    _, rel, argv = call("validation")
    (_, rel2, argv2), = invocations(lucas2)
    assert rel == rel2 == "scripts/validate_against_lucas.py"
    # The same validator call, but the index names its tiles: no --data-dir.
    without = [a for a in argv2 if a not in ("--data-dir", "$DATA_DIR")]
    assert argv == without and "--data-dir" not in argv
    assert flag(argv, "--lucas-index") == "$LUCAS_INDEX" and f"LUCAS_INDEX={INDEX}" in text
    assert env(load("validation"))["MANIFEST_SHA256"] == APPROVED_MANIFEST_SHA256
    assert env(load("validation"))["MANIFEST"] == \
        "/cephfs/nfi/im023_amendment2_2026-12-05/freeze/manifest.json"


def test_the_scorers_crop_window_is_the_validation_jobs_crop():
    """The scorer accepts as unscored only the points this crop drops."""
    _, _, argv = call("validation")
    assert int(flag(argv, "--img-size")) == PROTOCOL["img_size"]
    assert PROTOCOL["tile_size_px"] == TILE_SIZE_PX == 512


def test_scoring_reads_the_index_and_every_cells_published_per_point_file():
    text = script(load("scoring"))
    _, rel, argv = call("scoring")
    assert rel == "scripts/score_lucas_heldout.py"
    assert f"LUCAS_INDEX={INDEX}" in text and f"POINTS={BASE}/validation" in text
    assert flag(argv, "--index") == "$LUCAS_INDEX"
    assert flag(argv, "--index-meta") == "$LUCAS_INDEX.meta.json"
    cells = [argv[i + 1] for i, a in enumerate(argv) if a == "--cell"]
    published = re.search(r'POINTS="(lucas-per-point-\$CELL\.parquet)"', script(load("validation")))[1]
    assert cells == [f"{cell}=$POINTS/{published.replace('$CELL', cell)}" for cell in CELLS]
    assert flag(argv, "--out") == "$OUT/lucas-heldout-scores.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def validation_inputs(tmp_path):
    """A manifest pinning two checkpoints, and a certified index over two tiles."""
    checkpoints = {}
    cells = {}
    for cell in ("im023_f5", "r4"):
        path = tmp_path / f"{cell}.pt"
        path.write_bytes(cell.encode())
        checkpoints[cell] = path
        cells[cell] = {"checkpoint": {"path": str(path), "bytes": path.stat().st_size,
                                      "sha256": sha256(path)}}
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"cells": cells}))
    tiles = [tmp_path / "root1" / "a.npz", tmp_path / "root2" / "b.npz"]
    for tile in tiles:
        tile.parent.mkdir()
        tile.write_bytes(b"tile")
    index = tmp_path / "index.parquet"
    pd.DataFrame({"tile_name": ["a", "b"], "tile_path": [str(t) for t in tiles]}).to_parquet(index)
    meta = tmp_path / "index.parquet.meta.json"
    meta.write_text(json.dumps({"index": {"sha256": sha256(index)},
                                "counts": {"matches_preregistered": True}}))
    pairs = [f"{cell}={path}" for cell, path in checkpoints.items()]
    return {"manifest": manifest, "index": index, "meta": meta, "pairs": pairs,
            "checkpoints": checkpoints, "tiles": tiles}


def run_validation_preflight(inputs, manifest_sha=None, pairs=None):
    return run_code(heredoc(load("validation"), "INPUTS"), inputs["manifest"],
                    manifest_sha or sha256(inputs["manifest"]), inputs["index"],
                    *(pairs or inputs["pairs"]))


def test_validation_preflight_passes_verified_inputs(validation_inputs):
    done = run_validation_preflight(validation_inputs)
    assert done.returncode == 0, done.stderr
    assert "2 checkpoints verified, index certified, 2 tiles present" in done.stdout
    assert "im023_f5: checkpoint sha256" in done.stdout


@pytest.mark.parametrize("breakage,message", [
    (lambda i: i["checkpoints"]["r4"].write_bytes(b"other"), "r4: "),
    (lambda i: i["checkpoints"]["r4"].unlink(), "missing checkpoint"),
    (lambda i: i["tiles"][1].unlink(), "1 of 2 indexed tiles missing"),
    (lambda i: i["meta"].write_text(json.dumps({"index": {"sha256": "0" * 64},
                                                "counts": {"matches_preregistered": True}})),
     "is not the index its sidecar certifies"),
    (lambda i: i["meta"].write_text(json.dumps({"index": {"sha256": sha256(i["index"])},
                                                "counts": {"matches_preregistered": False}})),
     "is not the index its sidecar certifies"),
    (lambda i: i["meta"].unlink(), "missing held-out index or its sidecar"),
])
def test_validation_preflight_refuses_every_cell_on_any_broken_input(validation_inputs, breakage,
                                                                     message):
    breakage(validation_inputs)
    done = run_validation_preflight(validation_inputs)
    assert done.returncode != 0 and "refusing every cell" in done.stderr and message in done.stderr


def test_validation_preflight_refuses_another_manifest_or_checkpoint_path(validation_inputs, tmp_path):
    done = run_validation_preflight(validation_inputs, manifest_sha="0" * 64)
    assert done.returncode != 0 and "amendment-2 manifest is not" in done.stderr
    elsewhere = tmp_path / "elsewhere.pt"
    elsewhere.write_bytes(b"r4")
    done = run_validation_preflight(validation_inputs,
                                    pairs=[validation_inputs["pairs"][0], f"r4={elsewhere}"])
    assert done.returncode != 0 and "is not the one amendment 2 pins" in done.stderr


def test_index_preflight_refuses_missing_inputs_or_roots(tmp_path):
    code = heredoc(load("index"), "INPUTS")
    truth, training = tmp_path / "truth.parquet", tmp_path / "training.parquet"
    truth.write_bytes(b"t"), training.write_bytes(b"m")
    root = tmp_path / "root"
    root.mkdir()
    freeze = tmp_path / "freeze.json"
    freeze.write_text(json.dumps({"evaluation_roots": [{"root": str(root)}]}))
    done = run_code(code, truth, training, freeze)
    assert done.returncode == 0 and "1 evaluation roots present" in done.stdout
    root.rmdir()
    training.unlink()
    done = run_code(code, truth, training, freeze)
    assert done.returncode != 0
    assert f"missing input: {training}" in done.stderr and f"missing evaluation root: {root}" in done.stderr


def test_scoring_preflight_names_every_missing_input(tmp_path):
    code = heredoc(load("scoring"), "INPUTS")
    index = tmp_path / "index.parquet"
    for path in (index, tmp_path / "index.parquet.meta.json",
                 *(tmp_path / f"lucas-per-point-{cell}.parquet" for cell in CELLS)):
        path.write_bytes(b"x")
    done = run_code(code, index, tmp_path)
    assert done.returncode == 0 and "inputs: 8 files present" in done.stdout
    gone = tmp_path / "lucas-per-point-im023_prithvi_control.parquet"
    gone.unlink()
    done = run_code(code, index, tmp_path)
    assert done.returncode != 0 and "1 of 8 inputs missing" in done.stderr and str(gone) in done.stderr


def test_validation_publish_refuses_an_existing_report(tmp_path):
    code = heredoc(load("validation"), "PY")
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir(), out.mkdir()
    (src / "r.json").write_text("{}")
    (src / "p.parquet").write_bytes(b"points")
    assert run_code(code, src, out, "r.json", "p.parquet").returncode == 0
    (src / "r.json").write_text('{"new": 1}')
    assert run_code(code, src, out, "r.json", "p.parquet").returncode != 0
    assert (out / "r.json").read_text() == "{}"


def test_validation_log_shows_progress_lines_only_as_amendment_2():
    pattern = re.compile(r"^\s*grep -E '(\^\(LUCAS index:[^']+)'.*\n\s*\| sed -E '([^']+)'", re.M)
    assert pattern.search(script(load("validation"))).groups() == \
        pattern.search(script(eval2("lucas"))).groups()
