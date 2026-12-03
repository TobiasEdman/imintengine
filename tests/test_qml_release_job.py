"""The QML development release Job (task 0182, step 3): parsed, held to the
records, and its shell run on fake interpreters.

k8s/qml/qml-development-release-job.yaml runs, in the sealed
ladder-crop-distill image, scripts/nfi_checkpoint_inputs.py,
prepare_qml_development.py and export_qml_release.py on PVC imint-data of the
cluster ice. Nothing here contacts a cluster or reads NFI data: the values
are compared with the repository's records, the flags with the scripts at
the pinned commit, and the script runs under bash on a temporary tree whose
interpreters only record their arguments.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import crop_distill_protocol as protocol  # noqa: E402

from imint.eval.qml_export import ARMS, INVENTORY_PARTITION, PURPOSE  # noqa: E402

JOB = ROOT / "k8s" / "qml" / "qml-development-release-job.yaml"
SUPPORT_RECORD = ROOT / "docs" / "experiments" / "nfi_multiyear_support_20261026.json"
FREEZE_RECORD = ROOT / "docs" / "experiments" / "nfi_multiyear_freeze_20261027.json"
#: main after #179, the first commit carrying steps 1 and 2.
PINNED_SHA = "d52a2f233c1b3cbd8c84052104b54b4d21ad3977"
#: The ladder-crop-distill image build-pipeline-images published for PINNED_SHA
#: (run 47114014253, tag sha-d52a2f2).
IMAGE_DIGEST = "6b671de6d4aab235b2fe8d475b90a939fe801b7715b0ad3b60813c91f94fe4fa"
IMAGE = re.compile(rf"ghcr\.io/tobiasedman/imint-ladder-crop-distill@sha256:{IMAGE_DIGEST}")
SCRIPTS = ("nfi_checkpoint_inputs.py", "prepare_qml_development.py", "export_qml_release.py")
#: Each arm's environment prefix and its R2 checkpoint in the crop-distill protocol.
CHECKPOINTS = {"prithvi600m_r2": ("PRITHVI_R2", "prithvi600m"), "tessera_r2": ("TESSERA_R2", "tessera")}
MODEL_PYTHON, BASE_PYTHON = "/opt/venvs/model/bin/python", "/usr/local/bin/python"

DOC = yaml.safe_load(JOB.read_text())
POD = DOC["spec"]["template"]["spec"]
(CONTAINER,) = POD["containers"]
BODY = CONTAINER["command"][-1]
ENV = {e["name"]: e["value"] for e in CONTAINER["env"]}


def joined() -> str:
    return re.sub(r"\\\n\s*", " ", BODY)


def calls(script: str) -> list[list[str]]:
    """The words after each call of ``script`` in the Job's shell."""
    marker = f"/opt/imintengine/scripts/{script}"
    return [shlex.split(line.split(marker, 1)[1]) for line in joined().splitlines() if marker in line]


def passed_flags(words: list[str]) -> set[str]:
    flags = {w for w in words if w.startswith("--")}
    return flags | ({"--root"} if "${ROOT_ARGS[@]}" in words else set())


def roots_literal() -> list[str]:
    return re.search(r"^\s*ROOTS=\((.*)\)$", BODY, re.M).group(1).split()


def pinned_source(path: str) -> str:
    shown = subprocess.run(["git", "-C", str(ROOT), "show", f"{PINNED_SHA}:{path}"],
                           capture_output=True, text=True)
    if shown.returncode:
        pytest.skip(f"{PINNED_SHA} is not in this clone")
    return shown.stdout


def declared_flags(source: str) -> dict[str, bool]:
    """Each ``--flag`` an argparse parser in ``source`` declares -> whether it is required."""
    flags = {}
    for node in ast.walk(ast.parse(source)):
        if (isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "add_argument"
                and node.args and isinstance(node.args[0], ast.Constant)
                and str(node.args[0].value).startswith("--")):
            flags[node.args[0].value] = any(k.arg == "required" and getattr(k.value, "value", None) is True
                                            for k in node.keywords)
    return flags


# ── placement ───────────────────────────────────────────────────────────────

def test_job_runs_once_on_one_h100_of_ice():
    assert (DOC["kind"], DOC["metadata"]["name"], DOC["metadata"]["namespace"]) == (
        "Job", "qml-development-release-20261203a", "mmm-nlp-group")
    assert DOC["spec"]["backoffLimit"] == 0
    assert DOC["spec"]["ttlSecondsAfterFinished"] > 0
    assert 0 < POD["activeDeadlineSeconds"] <= 86400 and POD["restartPolicy"] == "Never"
    assert POD["nodeSelector"] == {"accelerator": "nvidia-h100"} and "affinity" not in POD
    assert POD["automountServiceAccountToken"] is False
    resources = CONTAINER["resources"]
    assert resources["requests"] == resources["limits"] and resources["limits"]["nvidia.com/gpu"] == "1"
    header = JOB.read_text().split("apiVersion:")[0]
    assert "needs Tobias's go" in header
    assert "kubectl --context ice create --dry-run=server -f k8s/qml/qml-development-release-job.yaml" in header


def test_imint_data_is_read_only_at_cephfs_and_data_but_for_qml():
    claims = [v for v in POD["volumes"] if "persistentVolumeClaim" in v]
    assert claims == [{"name": "data", "persistentVolumeClaim": {"claimName": "imint-data"}}]
    data = [m for m in CONTAINER["volumeMounts"] if m["name"] == "data"]
    assert data == [{"name": "data", "mountPath": "/cephfs", "readOnly": True},
                    {"name": "data", "mountPath": "/data", "readOnly": True},
                    {"name": "data", "mountPath": "/data/qml", "subPath": "qml"}]
    assert {m["mountPath"] for m in CONTAINER["volumeMounts"]} >= {"/scratch", "/dev/shm"}
    assert CONTAINER["securityContext"]["readOnlyRootFilesystem"] is True


# ── pins ────────────────────────────────────────────────────────────────────

def test_image_and_source_are_pinned():
    assert IMAGE.fullmatch(CONTAINER["image"]) and CONTAINER["image"] == ENV["IMAGE_REF"]
    assert ":latest" not in JOB.read_text()
    assert ENV["SHA"] == PINNED_SHA
    git = ["git", "-C", str(ROOT)]
    if subprocess.run([*git, "cat-file", "-e", PINNED_SHA], capture_output=True).returncode:
        pytest.skip(f"{PINNED_SHA} is not in this clone")
    for script in (*SCRIPTS, "crop_distill_provenance.py"):
        assert subprocess.run([*git, "cat-file", "-e", f"{PINNED_SHA}:scripts/{script}"]).returncode == 0
    assert subprocess.run([*git, "merge-base", "--is-ancestor", PINNED_SHA, "HEAD"]).returncode == 0


REPOSITORY = "ghcr.io/tobiasedman/imint-ladder-crop-distill"
GOOD = {"SHA": PINNED_SHA, "IMAGE_REF": f"{REPOSITORY}@sha256:{'0' * 64}", "RUN_ID": "20261203a"}


@pytest.mark.parametrize("name, bad", [
    ("SHA", "REPLACE_WITH_PUSHED_SHA"), ("SHA", PINNED_SHA[:12]),
    ("IMAGE_REF", f"{REPOSITORY}@sha256:REPLACE_WITH_D52A2F2_BUILD_DIGEST"),
    ("IMAGE_REF", f"{REPOSITORY}:latest"), ("IMAGE_REF", f"python:3.11-slim@sha256:{'0' * 64}"),
    ("RUN_ID", "latest")])
def test_unpinned_values_are_refused_before_any_work(name, bad):
    guards = "\n".join(ln.strip() for ln in BODY.splitlines() if "=~" in ln)
    result = subprocess.run(["bash", "-c", f"set -euo pipefail\n{guards}"], capture_output=True, text=True,
                            env={"PATH": os.environ["PATH"], **GOOD, name: bad})
    assert result.returncode == 1 and "FATAL" in result.stdout
    assert subprocess.run(["bash", "-c", f"set -euo pipefail\n{guards}"],
                          env={"PATH": os.environ["PATH"], **GOOD}).returncode == 0
    assert BODY.index("=~") < BODY.index('[[ ! -e "$RUN" ]]') < BODY.index("verify-runtime")


# ── values from the records ─────────────────────────────────────────────────

def test_index_freeze_and_roots_are_the_recorded_ones():
    index = json.loads(SUPPORT_RECORD.read_text())["index_v5"]
    assert (ENV["INDEX"], ENV["INDEX_SHA256"]) == (index["parquet"]["path"], index["parquet"]["sha256"])
    assert roots_literal() == [f"{r['role']}:{r['root']}" for r in index["roots"]]
    assert roots_literal() == [
        "cohort:/data/unified_v2_512", "campaign:/data/unified_v2_512_nfi2024_staging",
        "holdout_copy:/data/holdout_eval_512", "topup2018:/data/unified_v2_512_nfi2018_staging",
        "topup2019:/data/unified_v2_512_nfi2019_staging", "topup2021:/data/unified_v2_512_nfi2021_staging",
        "topup2022:/data/unified_v2_512_nfi2022_staging"]
    freeze = json.loads(FREEZE_RECORD.read_text())["freeze"]
    assert (ENV["FREEZE_DIR"], ENV["FREEZE_SHA256"]) == (freeze["directory"], freeze["manifest"]["sha256"])
    assert ENV["FREEZE_SHA256"] == "daaa428754aa4acfd832d9cc0fe5a0acb60e86ade2b511699f1181732697ff2c"


def test_checkpoints_are_the_r2_cells_at_their_frozen_paths():
    assert set(CHECKPOINTS) == set(ARMS)
    for arm, (prefix, key) in CHECKPOINTS.items():
        model = protocol.CROP_MODELS[key]
        assert ENV[f"{prefix}_PATH"] == str(model.checkpoint_path) == f"/cephfs/checkpoints/ladder/{arm}/best_model.pt"
        assert (int(ENV[f"{prefix}_BYTES"]), ENV[f"{prefix}_SHA256"]) == (model.checkpoint_size,
                                                                          model.checkpoint_sha256)


# ── the scripts and their flags ─────────────────────────────────────────────

def test_each_script_runs_once_under_the_model_interpreter():
    for script in SCRIPTS:
        lines = [ln for ln in joined().splitlines() if f"/opt/imintengine/scripts/{script}" in ln]
        assert len(lines) == 1 and lines[0].strip().startswith(f"{MODEL_PYTHON} -u "), script
    (verify,) = [ln for ln in joined().splitlines() if "crop_distill_provenance.py" in ln]
    assert verify.strip().startswith(f"{BASE_PYTHON} /opt/imintengine/scripts/crop_distill_provenance.py verify-runtime")


def test_flags_are_the_pinned_scripts_own_and_cover_their_required_ones():
    for script in SCRIPTS:
        declared = declared_flags(pinned_source(f"scripts/{script}"))
        for words in calls(script):
            assert passed_flags(words) <= set(declared), script
            assert {f for f, required in declared.items() if required} <= passed_flags(words), script
    declared = declared_flags(pinned_source("scripts/crop_distill_provenance.py"))
    (words,) = calls("crop_distill_provenance.py")
    assert passed_flags(words) == {"--source-git-sha", "--image-ref", "--runtime-manifest"} <= set(declared)


def test_partition_is_the_scripts_fixed_qml_development_never_distill():
    assert (PURPOSE, INVENTORY_PARTITION) == ("development", "qml-development")
    assert 'INVENTORY_PARTITION = "qml-development"' in pinned_source("imint/eval/qml_export.py")
    shell = BODY + "\n".join(str(v) for v in ENV.values())
    for flag in ("--partition", "--inventory", "--purpose", "--enable-markfukt"):
        assert flag not in shell
    assert "--enable-markfukt" not in JOB.read_text()
    allowed = shell.replace("crop_distill_provenance", "").replace("imint-ladder-crop-distill", "")
    assert "distill" not in allowed


# ── shell discipline ────────────────────────────────────────────────────────

def test_every_step_fails_the_pod():
    lines = [ln.strip() for ln in BODY.splitlines()]
    assert lines[:2] == ["set -euo pipefail", "set -o noclobber"]
    assert "|| true" not in BODY and "|| :" not in BODY and "set +e" not in BODY
    assert not re.search(r"(?<!\|)\|(?!\|)", BODY), "a pipe can mask an exit code"
    assert "<(" not in BODY and "PIPESTATUS" not in BODY


def test_outputs_are_created_only_in_the_new_run_directory():
    assert re.search(r"^\s*RUN=/data/qml/development_release_\$\{RUN_ID\}$", BODY, re.M)
    assert re.fullmatch(r"\d{8}[a-z]", ENV["RUN_ID"]) and ENV["RUN_ID"] in DOC["metadata"]["name"]
    assert "mkdir -p" not in BODY
    assert BODY.index('[[ ! -e "$RUN" ]]') < BODY.index('mkdir "$RUN"') < BODY.index("nfi_checkpoint_inputs.py")
    for script in SCRIPTS[1:]:
        (words,) = calls(script)
        for flag in ("--out-dir", "--audit-cache", "--feature-cache"):
            if flag in words:
                assert words[words.index(flag) + 1].startswith("$RUN/"), (script, flag)
    assert re.findall(r'^\s*(CELLS|REPORT)="([^"]+)"$', BODY, re.M) == [
        ("CELLS", "$RUN/checkpoint_cells.json"), ("REPORT", "$RUN/checkpoint_inputs_r2.json")]
    assert set(re.findall(r'> "([^"]+)"', BODY)) == {"$CELLS", "$REPORT"}


# ── the shell, run on fakes ─────────────────────────────────────────────────

FAKE_PYTHON = """\
import json, os, pathlib, sys
args = sys.argv[1:]
record = {"args": args}
if args[0] == "-u":
    args = args[1:]
if args[0] != "-c":
    script = pathlib.Path(args[0]).name
    record["script"] = script
    if script == "nfi_checkpoint_inputs.py":
        record["stdin"] = json.load(sys.stdin)
with open(os.environ["FAKE_LOG"], "a") as log:
    log.write(json.dumps(record) + "\\n")
if args[0] == "-c":
    sys.exit(0)
if script == os.environ.get("FAKE_FAIL"):
    sys.exit(3)
if script == "nfi_checkpoint_inputs.py":
    print(json.dumps({"cells": {arm: {} for arm in record["stdin"]}}))
elif script != "crop_distill_provenance.py":
    out = pathlib.Path(args[args.index("--out-dir") + 1])
    out.mkdir()
    (out / ("plan.json" if script == "prepare_qml_development.py" else "manifest.json")).write_text(script)
"""


@pytest.fixture
def tree(tmp_path):
    """The Job's inputs as empty files on a temporary /data and /cephfs."""
    data, cephfs = tmp_path / "data", tmp_path / "cephfs"
    (data / "qml").mkdir(parents=True)
    for root in roots_literal():
        (data / root.split(":", 1)[1].removeprefix("/data/")).mkdir(parents=True)
    for name in ("INDEX", "FREEZE_DIR", "PRITHVI_R2_PATH", "TESSERA_R2_PATH"):
        path = Path(rebase(ENV[name], tmp_path)) / ("manifest.json" if name == "FREEZE_DIR" else "")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")
    fake = tmp_path / "fake-python"
    fake.write_text(f"#!{sys.executable}\n{FAKE_PYTHON}")
    fake.chmod(0o755)
    return tmp_path


def rebase(text: str, tmp_path: Path) -> str:
    return text.replace("/data/", f"{tmp_path}/data/").replace("/cephfs/", f"{tmp_path}/cephfs/")


def run(tmp_path: Path, **extra: str) -> tuple[subprocess.CompletedProcess, list[dict]]:
    fake = str(tmp_path / "fake-python")
    body = rebase(BODY, tmp_path).replace(MODEL_PYTHON, fake).replace(BASE_PYTHON, fake)
    env = {name: rebase(value, tmp_path) for name, value in ENV.items()}
    env.update(PATH=os.environ["PATH"], FAKE_LOG=str(tmp_path / "calls.jsonl"),
               IMAGE_REF=GOOD["IMAGE_REF"], **extra)
    result = subprocess.run(["bash", "-c", body], capture_output=True, text=True, env=env)
    log = tmp_path / "calls.jsonl"
    return result, [json.loads(ln) for ln in log.read_text().splitlines()] if log.exists() else []


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_steps_run_in_order_on_one_digest_chain(tree):
    result, log = run(tree)
    assert result.returncode == 0, result.stdout + result.stderr
    assert [c.get("script", "-c") for c in log] == ["crop_distill_provenance.py", "-c", *SCRIPTS]
    out = tree / "data" / "qml" / f"development_release_{ENV['RUN_ID']}"
    cells = {arm: {"checkpoint": {"path": rebase(ENV[f"{p}_PATH"], tree), "bytes": int(ENV[f"{p}_BYTES"]),
                                  "sha256": ENV[f"{p}_SHA256"]}} for arm, (p, _) in CHECKPOINTS.items()}
    assert log[2]["stdin"] == cells == json.loads((out / "checkpoint_cells.json").read_text())
    plan, export = log[3]["args"], log[4]["args"]
    assert plan[plan.index("--checkpoint-inputs-sha256") + 1] == sha256(out / "checkpoint_inputs_r2.json")
    assert [plan[i + 1] for i, w in enumerate(plan) if w == "--root"] == [rebase(r, tree) for r in roots_literal()]
    assert export[export.index("--plan-sha256") + 1] == sha256(out / "plan" / "plan.json")
    assert [export[i + 1:i + 5] for i, w in enumerate(export) if w == "--checkpoint"] == [
        [arm, c["checkpoint"]["path"], str(c["checkpoint"]["bytes"]), c["checkpoint"]["sha256"]]
        for arm, c in cells.items()]
    assert (export[export.index("--runtime-image") + 1], export[export.index("--source-git-sha") + 1]) == (
        GOOD["IMAGE_REF"], PINNED_SHA)
    assert sha256(out / "release" / "manifest.json") in result.stdout
    assert f"HEAD: {PINNED_SHA}" in result.stdout and "=== done" in result.stdout


def test_an_existing_run_directory_is_refused_before_any_work(tree):
    assert run(tree)[0].returncode == 0
    (tree / "calls.jsonl").unlink()
    result, log = run(tree)
    assert result.returncode == 1 and "exists; set a new RUN_ID" in result.stdout and log == []


@pytest.mark.parametrize("failing", ["crop_distill_provenance.py", *SCRIPTS])
def test_a_failing_step_fails_the_pod_and_stops(tree, failing):
    result, log = run(tree, FAKE_FAIL=failing)
    assert result.returncode == 3 and "=== done" not in result.stdout
    assert log[-1].get("script") == failing
    created = (tree / "data" / "qml" / f"development_release_{ENV['RUN_ID']}").exists()
    assert created is (failing != "crop_distill_provenance.py")


def test_a_missing_input_is_refused_before_the_run_directory_exists(tree):
    (tree / "cephfs" / "checkpoints" / "ladder" / "tessera_r2" / "best_model.pt").unlink()
    result, log = run(tree)
    assert result.returncode == 1 and "FATAL: missing" in result.stdout
    assert not (tree / "data" / "qml" / f"development_release_{ENV['RUN_ID']}").exists()
    assert [c.get("script", "-c") for c in log] == ["crop_distill_provenance.py", "-c"]
