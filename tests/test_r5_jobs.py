"""The R5 pilot Jobs on ice: one sealed image, bound inputs, one writable step directory.

Parses k8s/r5/ and runs the Jobs' own input preflight against a temporary
directory. Nothing here contacts a cluster.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts")]

import im023_retrain as retrain  # noqa: E402
from scripts import r5_tessera_pilot as pilot  # noqa: E402
from tests.test_im023_eval2_jobs import (  # noqa: E402
    IMAGE, QUOTA, SOURCE_SHA, container, env, heredoc, invocations, pod, run_code, script,
)
from tests.test_im023_lucas_heldout_jobs import CPU_NODES  # noqa: E402

DIRECTORY = REPO / "k8s" / "r5"
STEPS = ("prepare", "produce", "probe", "train", "evaluate-control", "evaluate-r5", "compare")
BASE = "/cephfs/r5/2026-12-10b"
#: Where each step runs: an accelerator label, or the ice CPU workers.
NODE = {"prepare": None, "produce": "nvidia-gtx-2080ti", "probe": "nvidia-h100",
        "train": "nvidia-h100", "evaluate-control": "nvidia-gtx-2080ti",
        "evaluate-r5": "nvidia-gtx-2080ti", "compare": None}
#: What each later step reads from an earlier one: path variable → (sha variable, producing step).
BOUND = {
    "produce": {"BUNDLE": ("BUNDLE_SHA256", "prepare")},
    "probe": {"BUNDLE": ("BUNDLE_SHA256", "prepare"), "PRODUCED": ("PRODUCE_SHA256", "produce")},
    "train": {"BUNDLE": ("BUNDLE_SHA256", "prepare"), "PRODUCED": ("PRODUCE_SHA256", "produce"),
              "PROBE": ("PROBE_SHA256", "probe")},
    "evaluate-control": {"BUNDLE": ("BUNDLE_SHA256", "prepare")},
    "evaluate-r5": {"BUNDLE": ("BUNDLE_SHA256", "prepare"), "TRAINED": ("TRAIN_SHA256", "train")},
    "compare": {"CONTROL_RECORD": ("CONTROL_RECORD_SHA256", "evaluate-control"),
                "R5_RECORD": ("R5_RECORD_SHA256", "evaluate-r5")},
}
#: The reviewed inputs prepare binds (coordinator, 2026-12-10) and the pins they must equal.
REVIEWED = {
    "CROP_FREEZE": ("/cephfs/distill/crop_split/lucas_crop_split.MANIFEST.json",
                    "0d4e21d01a87de203eaa04408a11210e193dabbfa12bd440cdf0659bfc6179ed"),
    "SOURCE_INDEX": ("/cephfs/lucas/lucas_tile_index.parquet",
                     "e3bb505c4de469d0436e0e91de27327f063083199c8ddc781ec6eaf7d42e9a41"),
    "NFI_FREEZE": ("/cephfs/nfi/nfi_holdout_freeze_2026-10-27/manifest.json",
                   "daaa428754aa4acfd832d9cc0fe5a0acb60e86ade2b511699f1181732697ff2c"),
    "BASELINE_CHECKPOINT": ("/cephfs/checkpoints/im023/tessera_control/best_model.pt",
                            pilot.CONTROL_CHECKPOINT_SHA256),
    "BASELINE_TRAINING_LOG": ("/cephfs/checkpoints/im023/tessera_control/training_log.json",
                              pilot.CONTROL_TRAINING_LOG_SHA256),
}
STEP_SHA = re.compile(r"REPLACE_WITH_\w+_SHA256|[0-9a-f]{64}")


def load(step: str) -> dict:
    return yaml.safe_load((DIRECTORY / f"r5-{step}-job.yaml").read_text())


def call(step: str) -> tuple[str, str, list[str]]:
    (found,) = invocations(script(load(step)))
    return found


def flag(argv: list[str], name: str) -> str:
    return argv[argv.index(name) + 1]


def output(step: str) -> str:
    """The file a step's log reports, from its own invocation."""
    _, _, argv = call(step)
    out = flag(argv, "--out").replace("$OUT", f"{BASE}/{step}")
    return out if step == "compare" else out + ("/record.json" if step.startswith("evaluate") else "/manifest.json")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_every_job_runs_on_ice_in_one_sealed_image_and_installs_nothing():
    images = {container(load(step))["image"] for step in STEPS}
    assert len(images) == 1 and IMAGE.fullmatch(images.pop())
    sources = {env(load(step))["SOURCE_GIT_SHA"] for step in STEPS}
    assert len(sources) == 1 and SOURCE_SHA.fullmatch(sources.pop())
    assert {p.name for p in DIRECTORY.glob("*.yaml")} == {f"r5-{step}-job.yaml" for step in STEPS}
    for step in STEPS:
        doc = load(step)
        spec = pod(doc)
        assert doc["metadata"]["name"] == f"r5-{step}"
        assert doc["metadata"]["namespace"] == "mmm-nlp-group", step
        assert doc["spec"]["template"]["metadata"]["labels"] == doc["metadata"]["labels"], step
        assert "imagePullSecrets" not in spec, step
        assert doc["spec"]["backoffLimit"] == 0 and doc["spec"]["ttlSecondsAfterFinished"] > 0
        assert "activeDeadlineSeconds" not in doc["spec"] and spec["activeDeadlineSeconds"] > 0, step
        resources = container(doc)["resources"]
        assert resources["requests"] == resources["limits"], step   # ice admission
        assert int(resources["requests"]["cpu"]) <= QUOTA["cpu"]
        assert int(resources["requests"]["memory"].removesuffix("Gi")) <= QUOTA["memory_gi"]
        assert container(doc)["securityContext"] == {
            "allowPrivilegeEscalation": False, "readOnlyRootFilesystem": True,
            "capabilities": {"drop": ["ALL"]}}, step
        assert env(doc)["IMAGE_REF"] == container(doc)["image"], step
        names = [e["name"] for e in container(doc)["env"]]
        assert len(names) == len(set(names)), step
        text = script(doc)
        assert text.startswith("set -euo pipefail\n"), step
        for forbidden in ("pip install", "apt-get", "git ", "python3 ", "kubectl", ":latest"):
            assert forbidden not in text, (step, forbidden)
        assert ":latest" not in (DIRECTORY / f"r5-{step}-job.yaml").read_text()


def test_image_and_source_are_pinned_together_never_half():
    for step in STEPS:
        image, source = container(load(step))["image"], env(load(step))["SOURCE_GIT_SHA"]
        assert ("REPLACE_WITH" in image) == ("REPLACE_WITH" in source), step


def test_probe_and_train_run_on_an_h100_with_the_controls_profile():
    hardware = json.loads((REPO / "config/r5_tessera_pilot.json").read_text())["student"]["hardware"]
    for step in ("probe", "train"):
        doc = load(step)
        spec = pod(doc)
        assert spec["nodeSelector"] == {"accelerator": "nvidia-h100"} and "affinity" not in spec
        requests = container(doc)["resources"]["requests"]
        assert (requests["cpu"], requests["memory"], requests["nvidia.com/gpu"]) == (
            hardware["cpu"], hardware["memory"], str(hardware["gpus"]))
        (shm,) = [v for v in spec["volumes"] if v["name"] == "dshm"]
        assert shm["emptyDir"] == {"medium": "Memory", "sizeLimit": hardware["shm"]}
        assert {"name": "dshm", "mountPath": "/dev/shm"} in container(doc)["volumeMounts"]
    assert pod(load("train"))["activeDeadlineSeconds"] == hardware["pod_deadline_seconds"]
    assert pod(load("probe"))["activeDeadlineSeconds"] < hardware["pod_deadline_seconds"]


def test_gpu_steps_choose_their_class_and_cpu_steps_see_no_gpu():
    for step in STEPS:
        doc = load(step)
        spec = pod(doc)
        gpus = container(doc)["resources"]["requests"].get("nvidia.com/gpu")
        if NODE[step]:
            assert gpus == "1" and spec["nodeSelector"] == {"accelerator": NODE[step]}, step
            assert "affinity" not in spec and "CUDA_VISIBLE_DEVICES" not in env(doc), step
        else:
            assert gpus is None and env(doc)["CUDA_VISIBLE_DEVICES"] == "" and "nodeSelector" not in spec
            (term,) = spec["affinity"]["nodeAffinity"][
                "requiredDuringSchedulingIgnoredDuringExecution"]["nodeSelectorTerms"]
            assert term == {"matchExpressions": [{"key": "kubernetes.io/hostname",
                                                  "operator": "In", "values": CPU_NODES}]}, step
    # Both arms are evaluated alike.
    control, r5 = load("evaluate-control"), load("evaluate-r5")
    assert pod(control)["nodeSelector"] == pod(r5)["nodeSelector"]
    assert container(control)["resources"] == container(r5)["resources"]


def test_data_is_read_only_except_one_new_step_directory():
    for step in STEPS:
        doc = load(step)
        assert pod(doc)["securityContext"]["runAsUser"] == 0
        assert pod(doc)["volumes"][0] == {"name": "data",
                                          "persistentVolumeClaim": {"claimName": "imint-data"}}
        mounts = container(doc)["volumeMounts"]
        data = [m for m in mounts if m["name"] == "data"]
        assert data[0] == {"name": "data", "mountPath": "/cephfs", "readOnly": True}
        (out,) = data[1:]
        assert not out.get("readOnly") and out == {
            "name": "data", "mountPath": f"{BASE}/{step}", "subPath": f"r5/2026-12-10b/{step}"}, step
        assert {m["name"] for m in mounts} <= {"data", "scratch", "dshm"}
        assert re.search(rf"^OUT={re.escape(out['mountPath'])}$", script(doc), re.M), step


def test_each_step_verifies_the_runtime_and_its_inputs_before_the_model_interpreter():
    preflights = set()
    for step in STEPS:
        text = script(load(step))
        environment, rel, argv = call(step)
        assert environment == "model" and rel in ("scripts/r5_tessera_pilot.py", "scripts/run_r5_tessera.py")
        runtime = text.index("/opt/imintengine/scripts/crop_distill_provenance.py verify-runtime")
        assert runtime < text.index("<<'INPUTS'") < text.index("/opt/venvs/model/bin/python -u"), step
        joined = re.sub(r"\\\n\s*", " ", text[runtime:])
        assert joined.splitlines()[0].split("verify-runtime", 1)[1].split() == [
            "--source-git-sha", '"$SOURCE_GIT_SHA"', "--image-ref", '"$IMAGE_REF"',
            "--runtime-manifest", "/opt/provenance/runtime.json"], step
        if rel == "scripts/run_r5_tessera.py" or argv[0] == "produce":
            assert (flag(argv, "--runtime-manifest"), flag(argv, "--source-git-sha"), flag(argv, "--image")) == (
                "/opt/provenance/runtime.json", "$SOURCE_GIT_SHA", "$IMAGE_REF"), step
        preflights.add(heredoc(load(step), "INPUTS"))
    assert len(preflights) == 1   # one input check, byte for byte, in every step


def test_every_gpu_step_runs_on_cuda_and_names_its_stage():
    stages = {"prepare": "prepare", "produce": "produce", "probe": "probe", "train": "train",
              "evaluate-control": "evaluate-control", "evaluate-r5": "evaluate", "compare": "compare"}
    for step in STEPS:
        _, _, argv = call(step)
        assert argv[0] == stages[step], step
        assert ("--device" in argv) == bool(NODE[step]), step
        if NODE[step]:
            assert flag(argv, "--device") == "cuda", step


def test_invoked_scripts_declare_every_flag():
    for step in STEPS:
        _, rel, argv = call(step)
        source = (REPO / rel).read_text()
        for option in (a for a in argv if a.startswith("--")):
            assert f'"{option}"' in source, (step, rel, option)


def test_the_image_smoke_covers_every_script_the_jobs_run():
    smoke = (REPO / "docker" / "ladder-crop-distill" / "runtime_smoke.py").read_text()
    model = smoke[smoke.index("def smoke_model"):smoke.index("def smoke_scoring")]
    for step in STEPS:
        _, rel, _ = call(step)
        assert f'"{rel}"' in model, rel


def test_each_later_step_binds_the_previous_steps_printed_output():
    for step, bound in BOUND.items():
        doc = load(step)
        _, _, argv = call(step)
        pairs = re.search(r"/usr/local/bin/python - (.*) <<'INPUTS'", re.sub(r"\\\n\s*", " ", script(doc)))[1]
        assert pairs.split() == [f'"${path}=${sha}"' for path, (sha, _) in bound.items()], step
        for path, (sha, producer) in bound.items():
            assert env(doc)[path] == output(producer), (step, path)
            assert STEP_SHA.fullmatch(env(doc)[sha]), (step, sha)
            assert env(doc)[sha] in (f"REPLACE_WITH_{sha}",) or re.fullmatch(r"[0-9a-f]{64}", env(doc)[sha])
            uses = [a for a in argv if a in (f"${path}", f"${sha}")]
            assert uses == [f"${path}", f"${sha}"] or step == "compare" and uses == [f"${path}"], (step, uses)
    # Every step reports the file the next one binds.
    for step in STEPS:
        text = re.sub(r"\\\n\s*", " ", script(load(step))).replace("$OUT", f"{BASE}/{step}")
        assert f'echo "{step} output {output(step)} sha256 $(sha256sum "{output(step)}"' in text, step


def test_a_placeholder_or_wrong_digest_refuses_the_step(tmp_path):
    code = heredoc(load("train"), "INPUTS")
    files = {name: tmp_path / name for name in ("bundle.json", "produced.json")}
    for path in files.values():
        path.write_text(path.name)
    good = [f"{path}={sha256(path)}" for path in files.values()]
    assert run_code(code, *good).returncode == 0
    for broken in (f"{files['bundle.json']}=REPLACE_WITH_BUNDLE_SHA256",
                   f"{files['bundle.json']}={'0' * 64}",
                   f"{tmp_path / 'absent.json'}={sha256(files['bundle.json'])}"):
        result = run_code(code, broken, good[1])
        assert result.returncode != 0 and "refusing the step" in result.stderr, broken


def test_prepare_binds_the_reviewed_inputs_and_the_controls_roots():
    doc = load("prepare")
    for name, (path, digest) in REVIEWED.items():
        assert (env(doc)[name], env(doc)[f"{name}_SHA256"]) == (path, digest), name
    pairs = re.search(r"/usr/local/bin/python - (.*) <<'INPUTS'", re.sub(r"\\\n\s*", " ", script(doc)))[1]
    assert pairs.split() == [f'"${name}=${name}_SHA256"' for name in REVIEWED]
    cohort = heredoc(doc, "COHORT")
    # The cohort and the roots come from the code prepare checks them against, not from the Job.
    assert "from im023_retrain import PATHS" in cohort and "control_cohort(" in cohort
    for key in ("data_dir", "r2_label_dir", "frac_dir"):
        assert f'PATHS["{key}"]' in cohort
    for name in REVIEWED:
        assert name.lower() in cohort
    _, _, argv = call("prepare")
    assert (flag(argv, "--inputs"), flag(argv, "--out")) == ("$OUT/inputs.json", "$OUT/bundle")
    assert retrain.PATHS["r2_label_dir"] == "/cephfs/distill/tessera_r2"


def test_compare_keeps_the_decision_private():
    text = script(load("compare"))
    joined = re.sub(r"\\\n\s*", " ", text)
    assert re.search(r"r5_tessera_pilot\.py compare .* > /scratch/compare\.log 2>&1$", joined, re.M)
    assert 'if [ "$STATUS" -ne 0 ] && [ "$STATUS" -ne 2 ]; then' in text
    assert "cat /scratch/compare.log" not in text and "passed" not in text
