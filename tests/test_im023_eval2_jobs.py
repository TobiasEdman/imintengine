"""The IM-023 amendment-2 Jobs on ice: one sealed image, sealed data, no overwrite.

Parses k8s/im023/eval2/ and runs each Job's own preflight and publish code
against a temporary directory. Nothing here contacts a cluster.
"""
from __future__ import annotations

import hashlib
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts")]

from imint.eval.nfi_amendment import dump_name  # noqa: E402
from imint.eval.nfi_amendment_f5 import (  # noqa: E402
    AMENDMENT_1_CELLS, AMENDMENT_1_MANIFEST_SHA256, AMENDMENT_CELLS, BACKBONE_CELL,
)
from crop_distill_protocol import CROP_MODELS  # noqa: E402
import prepare_nfi_amendment_f5 as prepare  # noqa: E402

EVAL2 = REPO / "k8s" / "im023" / "eval2"
EVAL1 = REPO / "k8s" / "im023" / "eval"
JOBS = {"prepare": "nfi-amendment2-prepare-job.yaml", "inference": "nfi-amendment2-inference-job.yaml",
        "scoring": "nfi-amendment2-scoring-job.yaml", "lucas": "eval-lucas-amendment2-job.yaml"}
AMEND = "/cephfs/nfi/im023_amendment2_2026-12-05"
LUCAS_OUT = "/cephfs/ladder_eval/im023/lucas_amendment2_2026-12-05"
#: Never written: the freeze's results and amendment 1's.
PROTECTED = ("nfi/nfi_holdout_freeze_2026-10-27", "nfi/nfi_inference_2026-10-27",
             "nfi/nfi_scoring_2026-10-28", "nfi/im023_amendment_2026-11-06",
             "ladder_eval/im023/lucas_2026-11-06")
REPOSITORY = "ghcr.io/tobiasedman/imint-ladder-crop-distill"
#: Amendment 1's placeholder names, until the pin commit after the merge.
IMAGE = re.compile(rf"{re.escape(REPOSITORY)}@sha256:(REPLACE_WITH_SEALED_IMAGE_DIGEST|[0-9a-f]{{64}})")
SOURCE_SHA = re.compile(r"REPLACE_WITH_MERGED_SHA|[0-9a-f]{40}")
AMENDMENT_SHA = re.compile(r"REPLACE_WITH_APPROVED_AMENDMENT_SHA256|[0-9a-f]{64}")
#: The amendment-2 manifest prepare wrote on 2026-12-05, approved by Tobias that day.
APPROVED_MANIFEST_SHA256 = "c8d15427e81183551c60b61d22927a1f87a75831b4ca4041ce2990e33367b9ed"
INTERPRETER = {"prepare": "scoring", "inference": "model", "scoring": "model", "lucas": "model"}
CALL = re.compile(r"/opt/venvs/(model|scoring)/bin/python -u /opt/imintengine/(scripts/\w+\.py)(.*)")
#: The ice namespace's ResourceQuota (Tobias 2026-12-05).
QUOTA = {"cpu": 32, "memory_gi": 250}


def load(name: str, directory: Path = EVAL2, jobs: dict = JOBS) -> dict:
    return yaml.safe_load((directory / jobs[name]).read_text())


def pod(doc: dict) -> dict:
    return doc["spec"]["template"]["spec"]


def container(doc: dict) -> dict:
    return pod(doc)["containers"][0]


def script(doc: dict) -> str:
    return container(doc)["args"][0]


def env(doc: dict) -> dict:
    return {e["name"]: e["value"] for e in container(doc)["env"]}


def invocations(text: str) -> list[tuple[str, str, list[str]]]:
    """(environment, script, argv) of every sealed-interpreter call."""
    joined = re.sub(r"\\\n\s*", " ", text)
    calls = []
    for line in joined.splitlines():
        match = CALL.search(line)
        if match:
            tail = re.split(r"[;>]|\|\||\bthen\b", match[3])[0]
            calls.append((match[1], match[2], shlex.split(tail)))
    return calls


def assoc(text: str, name: str) -> dict[str, str]:
    """A bash ``declare -A NAME=( [key]=value ... )`` table."""
    body = re.search(rf"^declare -A {name}=\(\n(.*?)^\)$", text, re.S | re.M)[1]
    return dict(re.findall(r"^\s*\[(\w+)\]=(\S+)$", body, re.M))


def heredoc(doc: dict, marker: str) -> str:
    text = script(doc)
    start = text.index(f"<<'{marker}'\n") + len(marker) + 5
    return text[start:text.index(f"\n{marker}\n", start)]


def prepare_checkpoints() -> dict[str, str]:
    (_, _, argv), = invocations(script(load("prepare")))
    return {cell: argv[argv.index(flag) + 1] for flag, cell in prepare.CHECKPOINT_FLAGS.items()}


def test_every_job_runs_on_ice_in_one_sealed_image_and_installs_nothing():
    images = {container(load(name))["image"] for name in JOBS}
    assert len(images) == 1 and IMAGE.fullmatch(images.pop())
    sources = {env(load(name))["SOURCE_GIT_SHA"] for name in JOBS if "SOURCE_GIT_SHA" in env(load(name))}
    assert len(sources) == 1 and SOURCE_SHA.fullmatch(sources.pop())
    for name in JOBS:
        doc = load(name)
        spec = pod(doc)
        assert doc["metadata"]["namespace"] == "mmm-nlp-group", name
        assert doc["metadata"]["labels"]["task"] == "0184", name
        # The package is public and mmm-nlp-group has no ghcr secret.
        assert "imagePullSecrets" not in spec, name
        # icekube node names do not exist on ice.
        assert "affinity" not in spec, name
        assert doc["spec"]["backoffLimit"] == 0
        # The run cap is the pod's: queue time in the shared namespace does not count.
        assert "activeDeadlineSeconds" not in doc["spec"] and spec["activeDeadlineSeconds"] > 0, name
        names = [e["name"] for e in container(doc)["env"]]
        assert len(names) == len(set(names)), name
        resources = container(doc)["resources"]
        assert resources["requests"] == resources["limits"], name   # ice admission
        assert int(resources["requests"]["cpu"]) <= QUOTA["cpu"]
        assert int(resources["requests"]["memory"].removesuffix("Gi")) <= QUOTA["memory_gi"]
        assert container(doc)["securityContext"] == {
            "allowPrivilegeEscalation": False, "readOnlyRootFilesystem": True,
            "capabilities": {"drop": ["ALL"]}}, name
        text = script(doc)
        for forbidden in ("pip install", "apt-get", "git ", "python3 ", "kubectl"):
            assert forbidden not in text, (name, forbidden)
        if "IMAGE_REF" in env(doc):
            assert env(doc)["IMAGE_REF"] == container(doc)["image"]
            assert "SOURCE_GIT_SHA" in env(doc)


def test_gpu_steps_run_on_a_2080ti_and_cpu_steps_see_no_gpu():
    for name in JOBS:
        doc = load(name)
        gpus = container(doc)["resources"]["requests"].get("nvidia.com/gpu")
        if name in ("inference", "lucas"):
            assert gpus == "1" and pod(doc)["nodeSelector"] == {"accelerator": "nvidia-gtx-2080ti"}
        else:
            assert gpus is None and env(doc)["CUDA_VISIBLE_DEVICES"] == ""
            assert "nodeSelector" not in pod(doc)


def test_pins_are_filled_in_order_never_half():
    """The image digest and its commit are pinned together after the merge; the
    amendment digest only after prepare, so never before them."""
    image = container(load("prepare"))["image"]
    source = env(load("prepare"))["SOURCE_GIT_SHA"]
    amendment = env(load("inference"))["MANIFEST_SHA256"]
    image_pinned = "REPLACE_WITH" not in image
    assert image_pinned == ("REPLACE_WITH" not in source)
    assert image_pinned or "REPLACE_WITH" in amendment


def test_inference_and_scoring_run_only_the_approved_manifest():
    """Tobias approved the prepare Job's manifest on 2026-12-05 (task 0186); no other digest runs."""
    for name in ("inference", "scoring"):
        assert env(load(name))["MANIFEST_SHA256"] == APPROVED_MANIFEST_SHA256, name


def test_data_is_read_only_at_the_frozen_paths_except_one_new_subpath():
    writable = {}
    for name in JOBS:
        doc = load(name)
        spec = pod(doc)
        assert spec["securityContext"]["runAsUser"] == 0
        assert spec["volumes"][0] == {"name": "data", "persistentVolumeClaim": {"claimName": "imint-data"}}
        mounts = container(doc)["volumeMounts"]
        data = [m for m in mounts if m["name"] == "data"]
        # Amendment 1's mounts: the freeze records /cephfs paths.
        assert data[0] == {"name": "data", "mountPath": "/cephfs", "readOnly": True}
        (out,) = data[1:]
        assert not out.get("readOnly") and out["mountPath"] == "/cephfs/" + out["subPath"]
        assert not any(out["subPath"].startswith(p) for p in PROTECTED), name
        assert {m["name"] for m in mounts} == {"data", "scratch"}
        writable[name] = out["mountPath"]
        assert re.search(rf"^OUT={re.escape(out['mountPath'])}(/\w+)?$", script(doc), re.M), name
    assert writable == {"prepare": AMEND, "inference": f"{AMEND}/inference",
                        "scoring": f"{AMEND}/scoring", "lucas": LUCAS_OUT}
    first = {m["mountPath"] for m in container(load("prepare", EVAL1, {"prepare":
             "nfi-amendment-prepare-job.yaml"}))["volumeMounts"] if m.get("readOnly")}
    assert first == {"/cephfs"}


def test_each_step_runs_the_interpreter_its_script_verifies():
    for name in JOBS:
        calls = invocations(script(load(name)))
        assert calls, name
        assert {environment for environment, _, _ in calls} == {INTERPRETER[name]}, name
    sources = {rel: (REPO / rel).read_text() for rel in
               ("scripts/prepare_nfi_amendment_f5.py", "scripts/infer_nfi_amendment_f5.py",
                "scripts/score_nfi_amendment_f5.py")}
    assert 'environment="scoring"' in sources["scripts/prepare_nfi_amendment_f5.py"]
    for rel in ("scripts/infer_nfi_amendment_f5.py", "scripts/score_nfi_amendment_f5.py"):
        assert 'verify_amendment_source(amendment, environment="model")' in sources[rel]


def test_the_image_smoke_covers_every_script_the_jobs_run():
    smoke = (REPO / "docker" / "ladder-crop-distill" / "runtime_smoke.py").read_text()
    scripts = {rel for name in JOBS for _, rel, _ in invocations(script(load(name)))}
    for rel in scripts | {"scripts/nfi_amendment_f5_checkpoints.py"}:
        assert f'"{rel}"' in smoke, rel
    assert "smoke_amendment2_checkpoints()" in smoke


def test_invoked_scripts_declare_every_flag_and_chain_the_steps():
    paths = {}
    for name in JOBS:
        for _, rel, argv in invocations(script(load(name))):
            source = (REPO / rel).read_text()
            for flag in (a for a in argv if a.startswith("--")):
                assert f'"{flag}"' in source, (name, rel, flag)
            paths.setdefault(name, []).append((rel, argv))
    (_, prepared), = paths["prepare"]
    assert prepared[prepared.index("--out-dir") + 1] == "$OUT"
    assert prepared[prepared.index("--runtime-image") + 1] == "$IMAGE_REF"
    assert prepared[prepared.index("--runtime-manifest") + 1] == "/opt/provenance/runtime.json"
    assert prepared[prepared.index("--source-git-sha") + 1] == "$SOURCE_GIT_SHA"
    assert prepared[prepared.index("--base-manifest") + 1] == \
        "/cephfs/nfi/nfi_holdout_freeze_2026-10-27/manifest.json"
    assert f"OUT={AMEND}/freeze" in script(load("prepare"))
    digests = {env(load(name))["MANIFEST_SHA256"] for name in ("inference", "scoring")}
    assert len(digests) == 1 and AMENDMENT_SHA.fullmatch(digests.pop())
    for name in ("inference", "scoring"):
        assert env(load(name))["MANIFEST"] == f"{AMEND}/freeze/manifest.json"
    (_, scoring), = paths["scoring"]
    assert scoring[scoring.index("--dump-dir") + 1] == "$DUMPS"
    assert f"DUMPS={AMEND}/inference" in script(load("scoring"))


def eval1_out(name: str) -> str:
    """Amendment 1's output directory in its own Job."""
    first = yaml.safe_load((EVAL1 / name).read_text())
    return re.search(r"^OUT=(\S+)$", script(first), re.M)[1]


def test_amendment_1_is_read_where_its_jobs_wrote_it_and_by_its_approved_digest():
    """Prepare binds main, control and r4 to amendment 1's manifest; scoring
    compares its predictions with amendment 1's published dump metadata."""
    (_, _, prepared), = invocations(script(load("prepare")))
    manifest = prepared[prepared.index("--amendment1-manifest") + 1]
    assert manifest == f"{eval1_out('nfi-amendment-prepare-job.yaml')}/manifest.json" == \
        "/cephfs/nfi/im023_amendment_2026-11-06/freeze/manifest.json"
    inference = yaml.safe_load((EVAL1 / "nfi-amendment-inference-job.yaml").read_text())
    assert env(inference)["MANIFEST"] == manifest
    assert env(inference)["MANIFEST_SHA256"] == AMENDMENT_1_MANIFEST_SHA256
    text = script(load("scoring"))
    (_, _, scoring), = invocations(text)
    assert scoring[scoring.index("--amendment1-inference-dir") + 1] == "$AMENDMENT1_DUMPS"
    assert f"AMENDMENT1_DUMPS={eval1_out('nfi-amendment-inference-job.yaml')}\n" in text
    assert "AMENDMENT1_DUMPS=/cephfs/nfi/im023_amendment_2026-11-06/inference\n" in text


def test_scoring_verifies_its_inputs_before_either_analysis():
    text = script(load("scoring"))
    assert text.index("<<'INPUTS'") < text.index("for ANALYSIS in")
    assert '/usr/local/bin/python - "$DUMPS" "$AMENDMENT1_DUMPS" <<\'INPUTS\'' in text
    assert "set -euo pipefail" in text            # a failed preflight stops the Job


def test_scoring_input_preflight_refuses_any_missing_dump_or_amendment_1_metadata(tmp_path):
    code = heredoc(load("scoring"), "INPUTS")
    dumps, first = tmp_path / "dumps", tmp_path / "amendment1"
    dumps.mkdir(), first.mkdir()
    for cell in AMENDMENT_CELLS:
        (dumps / dump_name(cell)).write_bytes(b"dump")
        (dumps / (dump_name(cell) + ".meta.json")).write_text("{}")
    for cell in AMENDMENT_1_CELLS:
        (first / (dump_name(cell) + ".meta.json")).write_text("{}")
    done = run_code(code, dumps, first)
    expected = 2 * len(AMENDMENT_CELLS) + len(AMENDMENT_1_CELLS)
    assert done.returncode == 0 and f"inputs: {expected} dump files present" in done.stdout
    gone = [dumps / (dump_name("im023_prithvi_f5") + ".meta.json"),
            first / (dump_name("r4") + ".meta.json")]
    for path in gone:
        path.unlink()
    done = run_code(code, dumps, first)
    assert done.returncode != 0 and f"2 of {expected} inputs missing" in done.stderr
    assert all(str(path) in done.stderr for path in gone)


def test_checkpoints_are_the_preregistered_paths_in_every_job():
    checkpoints = prepare_checkpoints()
    assert set(checkpoints) == set(AMENDMENT_CELLS)
    assert checkpoints["im023_f5"] == "/cephfs/checkpoints/im023/tessera_f5/best_model.pt"
    assert checkpoints["im023_prithvi_f5"] == "/cephfs/checkpoints/im023/prithvi600m_f5/best_model.pt"
    assert checkpoints["im023_prithvi_control"] == \
        "/cephfs/checkpoints/im023/prithvi600m_control_ice/best_model.pt"
    # main, control and r4: amendment 1's checkpoints, at amendment 1's paths.
    first = yaml.safe_load((EVAL1 / "nfi-amendment-prepare-job.yaml").read_text())
    (_, _, argv), = invocations(script(first))
    for flag, cell in (("--checkpoint-main", "im023_main"), ("--checkpoint-control", "im023_control"),
                       ("--checkpoint-r4", "r4")):
        assert checkpoints[cell] == argv[argv.index(flag) + 1]
    for name in ("inference", "lucas"):
        assert assoc(script(load(name)), "CKPT") == checkpoints, name


def test_inference_preflights_every_cell_before_inferring_any():
    text = script(load("inference"))
    calls = invocations(text)
    preflight, per_cell = calls[0], calls[1]
    assert preflight[2][-1] == "--preflight" and "--cell" not in preflight[2]
    assert text.index("--preflight") < text.index("for CELL in")
    loop = re.search(r"^for CELL in (.+); do$", text, re.M)[1].split()
    assert sorted(loop) == sorted(AMENDMENT_CELLS) and len(loop) == len(AMENDMENT_CELLS)
    argv = per_cell[2]
    assert argv[argv.index("--cell") + 1] == "$CELL"
    assert argv[argv.index("--checkpoint") + 1] == "${CKPT[$CELL]}"
    assert "set -euo pipefail" in text            # a failed preflight stops the Job


def test_lucas_verifies_runtime_and_inputs_before_any_cell():
    text = script(load("lucas"))
    runtime = text.index("/opt/imintengine/scripts/crop_distill_provenance.py verify-runtime")
    inputs = text.index("<<'INPUTS'")
    assert runtime < inputs < text.index("for CELL in") < text.index("validate_against_lucas.py")
    joined = re.sub(r"\\\n\s*", " ", text[runtime:])
    argv = shlex.split(joined.splitlines()[0].split("verify-runtime", 1)[1])
    assert argv == ["--source-git-sha", "$SOURCE_GIT_SHA", "--image-ref", "$IMAGE_REF",
                    "--runtime-manifest", "/opt/provenance/runtime.json"]
    assert '/opt/venvs/model/bin/python - "$LUCAS_INDEX" "$DATA_DIR" "${CKPT[@]}" <<\'INPUTS\'' in text


def test_lucas_runs_each_cell_with_its_frozen_backbone_and_crop():
    text = script(load("lucas"))
    family = {"tessera_r4": "tessera", "prithvi600m_r4": "prithvi600m"}
    expected = {cell: CROP_MODELS[family[BACKBONE_CELL[cell]]] for cell in AMENDMENT_CELLS}
    assert assoc(text, "BACKBONE") == {cell: model.backbone for cell, model in expected.items()}
    (_, _, argv), = invocations(text)
    assert argv[argv.index("--backbone-name") + 1] == "${BACKBONE[$CELL]}"
    assert {model.img_size for model in expected.values()} == {int(argv[argv.index("--img-size") + 1])}
    assert {"--fraction", "--fold-28"} <= set(argv)
    assert argv[argv.index("--num-classes") + 1] == "28"
    assert argv[argv.index("--data-dir") + 1] == "$DATA_DIR"
    assert "DATA_DIR=/cephfs/unified_v2_512" in text
    assert "LUCAS_INDEX=/cephfs/lucas/lucas_tile_index.parquet" in text
    loop = re.search(r"^for CELL in (.+); do$", text, re.M)[1].split()
    assert sorted(loop) == sorted(AMENDMENT_CELLS)


def test_lucas_log_filter_drops_the_checkpoint_miou():
    text = script(load("lucas"))
    expression = re.search(r"sed -E '([^']+)'", text)[1]
    lines = "  [load_model] epoch=27 ckpt_mIoU=0.5 native_img=504 x\n  [load_model] ckpt_mIoU=None\n"
    out = subprocess.run(["sed", "-E", expression], input=lines, text=True, capture_output=True,
                         check=True).stdout
    assert "mIoU" not in out and "epoch=27 native_img=504 x" in out


def run_code(code: str, *args) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-", *map(str, args)], input=code, text=True,
                          capture_output=True)


def test_lucas_input_preflight_refuses_any_missing_input(tmp_path):
    import pandas as pd

    code = heredoc(load("lucas"), "INPUTS")
    data = tmp_path / "tiles"
    data.mkdir()
    for name in ("a", "b"):
        (data / f"{name}.npz").write_bytes(b"tile")
    index = tmp_path / "index.parquet"
    pd.DataFrame({"tile_name": ["a", "a", "b"], "row": [1, 2, 3]}).to_parquet(index)
    checkpoints = [tmp_path / "c1.pt", tmp_path / "c2.pt"]
    for path in checkpoints:
        path.write_bytes(b"ckpt")
    done = run_code(code, index, data, *checkpoints)
    assert done.returncode == 0 and "2 checkpoints and 2 LUCAS tiles present" in done.stdout
    (data / "b.npz").unlink()
    checkpoints[1].unlink()
    done = run_code(code, index, data, *checkpoints)
    assert done.returncode != 0
    assert "1 of 2 LUCAS tiles missing" in done.stderr and f"missing checkpoint: {checkpoints[1]}" in done.stderr
    done = run_code(code, tmp_path / "absent.parquet", data, checkpoints[0])
    assert done.returncode != 0 and "missing LUCAS index" in done.stderr


def test_inference_publish_is_exclusive_and_hash_checked(tmp_path):
    code = heredoc(load("inference"), "PY")
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir(), out.mkdir()
    name = "nfi-amendment-per-plot-im023_prithvi_f5.parquet"
    (src / name).write_bytes(b"predictions")
    meta = {"status": "success", "prediction_sha256": hashlib.sha256(b"predictions").hexdigest()}
    (src / (name + ".meta.json")).write_text(json.dumps(meta))
    assert run_code(code, src, out, name).returncode == 0
    assert (out / name).read_bytes() == b"predictions" and (out / (name + ".meta.json")).exists()
    (src / name).write_bytes(b"other bytes")
    assert run_code(code, src, out, name).returncode != 0
    assert (out / name).read_bytes() == b"predictions"
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    (src / (name + ".meta.json")).write_text(json.dumps(dict(meta, prediction_sha256="0" * 64)))
    assert run_code(code, src, fresh, name).returncode != 0
    assert not (fresh / (name + ".meta.json")).exists()


def test_lucas_publish_refuses_an_existing_report(tmp_path):
    code = heredoc(load("lucas"), "PY")
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir(), out.mkdir()
    (src / "r.json").write_text("{}")
    (src / "p.parquet").write_bytes(b"points")
    assert run_code(code, src, out, "r.json", "p.parquet").returncode == 0
    (src / "r.json").write_text('{"new": 1}')
    assert run_code(code, src, out, "r.json", "p.parquet").returncode != 0
    assert (out / "r.json").read_text() == "{}"
