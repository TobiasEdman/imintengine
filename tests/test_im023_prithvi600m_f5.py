"""IM-023 Prithvi-600M f5: the recipe, its preflight, a CPU smoke and the ice jobs.

The recipe is Prithvi main's with the f5 labels and its preflight
im023_retrain_f5's without the TESSERA key check; both run on the Prithvi
fixture of test_im023_retrain_prithvi600m with an f5 label directory beside
it. The jobs in k8s/im023/prithvi600m_f5/ are parsed only and held to R4's
Prithvi-600M distillation, the TESSERA f5 distillation and the Prithvi b28
chain; their shell guards run locally on temporary files. Nothing here
contacts a cluster.
"""
from pathlib import Path
import hashlib
import json
import re
import shlex
import shutil
import subprocess
import sys

import numpy as np
import pytest

yaml = pytest.importorskip("yaml")
torch = pytest.importorskip("torch")
pytest.importorskip("sklearn")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import crop_distill_protocol as crop_protocol
import distill_forest_labels as distill
import era5_smoke_provenance as provenance
import im023_retrain as tessera
import im023_retrain_f5 as tessera_f5
import im023_retrain_prithvi600m as prithvi_recipe
import im023_retrain_prithvi600m_f5 as recipe
import nfi_truth_f5 as truth
import relabel_barrblandskog as relabel
import imint.fm.loaders.prithvi as prithvi_loader
from imint.fm.registry import MODEL_CONFIGS
from tests.test_im023_f5 import CHAIN, PINNED_SCRIPTS as TESSERA_F5_SCRIPTS, step
from tests.test_im023_retrain import body, cohort, flags, invocations, load  # noqa: F401  (cohort is a fixture)
from tests.test_im023_retrain_prithvi600m import (SMOKE_BACKBONE, prithvi,  # noqa: F401  (prithvi is a fixture)
                                                  weights_cached)

JOBS = ROOT / "k8s" / "im023" / "prithvi600m_f5"
B28_JOBS = ROOT / "k8s" / "im023" / "prithvi600m"
LADDER_DISTILL = ROOT / "k8s" / "ladder" / "distill-prithvi600m-job.yaml"
TESSERA_F5_DISTILL = ROOT / "k8s" / "im023" / "f5" / "distill-f5-job.yaml"


def differing(ours: dict, theirs: dict) -> set[str]:
    return {k for k in ours.keys() | theirs.keys() if (k in ours, ours.get(k)) != (k in theirs, theirs.get(k))}


# ── recipe ───────────────────────────────────────────────────────────────────

def test_recipe_is_prithvi_mains_with_the_f5_labels():
    ours = flags(recipe.train_args(30, "c", recipe.PATHS))
    main = flags(prithvi_recipe.train_args("main", 30, "c", prithvi_recipe.PATHS, fraction_head=True))
    assert differing(ours, main) == {"--label-dir"}
    assert ours["--label-dir"] == recipe.PATHS["f5_label_dir"] == "/cephfs/distill/prithvi600m_r2_f5"
    # What the 2026-12-02 decision names, held through main's recipe.
    assert (ours["--backbone-name"], ours["--batch-size"], ours["--unfreeze-layers"], ours["--backbone-lr-factor"],
            ours["--num-temporal-frames"], ours["--num-classes"]) == ("prithvi_600m", "2", "6", "0.1", "4", "29")
    assert "--enable-tradslag-head" in ours and "--disable-bf16" not in ours


def test_f5_differs_from_the_control_in_its_labels_and_class_28():
    ours = flags(recipe.train_args(30, "c", recipe.PATHS))
    control = flags(prithvi_recipe.train_args("control", 30, "c", prithvi_recipe.PATHS, fraction_head=True))
    assert differing(ours, control) == {"--label-dir", "--num-classes", "--class-stats"}
    assert (control["--label-dir"], control["--num-classes"]) == ("/cephfs/distill/prithvi600m_r2", "28")


def test_recipe_reads_prithvis_inputs_and_writes_only_new_paths():
    assert {k: recipe.PATHS[k] for k in prithvi_recipe.PATHS} == prithvi_recipe.PATHS
    written = {recipe.PATHS[k] for k in ("f5_label_dir", "f5_head")}
    read_only = {*prithvi_recipe.PATHS.values(), *tessera_f5.PATHS.values(),
                 "/cephfs/distill/heads/prithvi600m_r2_head.npz"}
    assert not written & read_only


@pytest.fixture
def f5(prithvi, tmp_path):
    """``prithvi`` plus a five-type head and its labels beside R4's Prithvi labels."""
    rng = np.random.default_rng(5)
    head_path = tmp_path / "head_f5.npz"
    classes = np.array([0, *recipe.F5_FOREST_CLASSES])
    np.savez(head_path, mean_=np.zeros(4, np.float32), scale_=np.ones(4, np.float32),
             W1=np.zeros((4, 2), np.float32), b1=np.zeros(2, np.float32),
             W2=np.zeros((2, classes.size), np.float32), b2=np.zeros(classes.size, np.float32), classes_=classes)
    stamp = distill.load_head(str(head_path))["head_sha"]
    out = tmp_path / "p_f5"
    out.mkdir()
    for path in sorted(prithvi["p_b28"].glob("*.npz")):
        sidecar = relabel.load(path)
        forest = np.isin(sidecar["label"], recipe.F5_FOREST_CLASSES)
        sidecar["label"] = np.where(forest, rng.choice(recipe.F5_FOREST_CLASSES, forest.shape),
                                    sidecar["label"]).astype(np.uint8)
        np.savez_compressed(out / path.name, **(sidecar | {"head_sha": np.str_(stamp)}))
    (out / "_GATE_OK").touch()
    return prithvi | {"p_f5": out, "f5_head": head_path}


def f5_paths(dirs) -> dict[str, str]:
    return {"data_dir": str(dirs["tiles"]), "frac_dir": str(dirs["fracs"]), "r2_label_dir": str(dirs["p_r2"]),
            "b28_label_dir": str(dirs["p_b28"]), "f5_label_dir": str(dirs["p_f5"]), "f5_head": str(dirs["f5_head"])}


def f5_args(dirs) -> list[str]:
    return [arg for key, value in f5_paths(dirs).items() for arg in (f"--{key.replace('_', '-')}", value)]


def test_preflight_accepts_the_f5_labels(f5):
    assert recipe.preflight(f5_paths(f5)) == []


def _rewrite(path: Path, **changes) -> None:
    np.savez_compressed(path, **(relabel.load(path) | changes))


def _first(directory: Path) -> Path:
    return sorted(directory.glob("*.npz"))[0]


def _no_tiles(d):
    for path in d["tiles"].glob("*.npz"):
        path.unlink()


def _no_fractions(d):
    for path in d["fracs"].glob("*.npz"):
        path.unlink()


def _no_r2_gate(d):
    (d["p_r2"] / "_GATE_OK").unlink()


def _no_f5_gate(d):
    (d["p_f5"] / "_GATE_OK").unlink()


def _missing_tile(d):
    _first(d["p_f5"]).unlink()


def _unexpected_tile(d):
    shutil.copy(_first(d["p_f5"]), d["p_f5"] / "extra.npz")


def _no_head(d):
    d["f5_head"].unlink()


def _r4_head(d):
    z = dict(np.load(d["f5_head"]))
    np.savez(d["f5_head"], **(z | {"W2": z["W2"][:, :5], "b2": z["b2"][:5], "classes_": np.arange(5)}))


def _other_head(d):
    np.savez(d["f5_head"], **(dict(np.load(d["f5_head"])) | {"b2": np.ones(6, np.float32)}))


def _unstamped_sidecar(d):
    path = _first(d["p_f5"])
    np.savez_compressed(path, **{k: v for k, v in relabel.load(path).items() if k != "head_sha"})


def _class_29(d):
    path = _first(d["p_f5"])
    label = relabel.load(path)["label"].copy()
    label[0, 0] = 29
    _rewrite(path, label=label)


def _manifest(d, **changes) -> None:
    path = d["p_b28"] / relabel.MANIFEST
    path.write_text(json.dumps(json.loads(path.read_text()) | changes))


def _no_manifest(d):
    (d["p_b28"] / relabel.MANIFEST).unlink()


def _other_rule(d):
    _manifest(d, rule="other")


def _no_class_28(d):
    _manifest(d, class_28_pixels=0)


def _no_pixel_counts(d):
    (d["tiles"] / "class_stats.json").write_text(json.dumps({"class_counts": {"tallskog": 1}}))


@pytest.mark.parametrize("damage, message", [
    (_no_tiles, "no tiles in"),
    (_no_fractions, "no fraction sidecars in"),
    (_no_r2_gate, "has no _GATE_OK: the R4 distillation is not complete"),
    (_no_f5_gate, f"has no _GATE_OK: run {recipe.DISTILL_JOB} first"),
    (_missing_tile, "cohort differs"),
    (_unexpected_tile, "unexpected ['extra.npz']"),
    (_no_head, "missing: the labels' head cannot be checked"),
    (_r4_head, "expected [0, 1, 2, 3, 4, 28]"),
    (_other_head, "were not written by"),
    (_unstamped_sidecar, "1 sidecars in"),
    (_class_29, "label 29 with 29 classes"),
    (_no_manifest, "missing: main's class weights cannot be derived"),
    (_other_rule, f"expected {relabel.RULE}"),
    (_no_class_28, "relabelled NMD labels hold no class 28"),
    (_no_pixel_counts, "has no pixel_counts"),
])
def test_preflight_refuses_wrong_or_partial_inputs_as_tessera_f5_does(f5, damage, message):
    damage(f5)
    ours = recipe.preflight(f5_paths(f5))
    assert any(message in p for p in ours), ours
    theirs = tessera_f5.preflight(f5_paths(f5))
    assert ours == [p.replace(tessera_f5.DISTILL_JOB, recipe.DISTILL_JOB) for p in theirs]


def test_preflight_does_not_need_tessera_embeddings(f5):
    """Prithvi reads spectral: tiles without the TESSERA key are no refusal here, as in the b28 chain."""
    for path in sorted(f5["tiles"].glob("*.npz")):
        np.savez_compressed(path, **{k: v for k, v in relabel.load(path).items() if k != "tessera"})
    assert any("tessera key" in p for p in tessera_f5.preflight(f5_paths(f5)))
    assert recipe.preflight(f5_paths(f5)) == []


class Recorded:
    """Stands in for subprocess.run: records the trainer command instead of running it."""

    def __init__(self):
        self.commands = []
        self.returncode = 0

    def __call__(self, command):
        self.commands.append(command)
        return self


def test_main_trains_the_f5_labels_with_mains_class_weights(f5, tmp_path, capfd, monkeypatch):
    run = Recorded()
    monkeypatch.setattr(recipe.subprocess, "run", run)
    checkpoints = tmp_path / "ckpt"
    assert recipe.main(["--epochs", "30", "--checkpoint-dir", str(checkpoints), *f5_args(f5)]) == 0
    (command,) = run.commands
    assert command[1:] == [str(ROOT / "scripts" / "train_unified.py"),
                           *recipe.train_args(30, str(checkpoints), f5_paths(f5))]
    written = json.loads((checkpoints / tessera.B28_STATS).read_text())
    # main's: the share is taken in the shared NMD labels, so Prithvi main's and TESSERA main's alike.
    assert written == tessera.b28_class_stats(str(f5["tiles"]), str(f5["p_b28"])) == \
        tessera.b28_class_stats(str(f5["tiles"]), str(f5["b28"]))
    assert json.loads((checkpoints / recipe.RUN_RECORD).read_text()) == {
        "label_dir": str(f5["p_f5"]), "head_sha": str(distill.load_head(str(f5["f5_head"]))["head_sha"])}
    assert "fraction head: on" in capfd.readouterr().out


def test_a_refused_preflight_trains_nothing(f5, tmp_path, capsys, monkeypatch):
    run = Recorded()
    monkeypatch.setattr(recipe.subprocess, "run", run)
    _no_f5_gate(f5)
    assert recipe.main(["--epochs", "30", "--checkpoint-dir", str(tmp_path / "c"), *f5_args(f5)]) == 1
    assert "REFUSED" in capsys.readouterr().out and run.commands == []
    assert not (tmp_path / "c").exists()


def interrupted(directory: Path, *, classes: int, head: bool, status: str = "running") -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "last_checkpoint.pt").write_bytes(b"state")
    (directory / "training_log.json").write_text(json.dumps(
        {"status": status, "config": {"num_classes": classes, "enable_tradslag_head": head}}))


def started(dirs, directory: Path, **state) -> None:
    """``directory`` as a run of this recipe on ``dirs`` leaves it when interrupted (subprocess.run patched)."""
    assert recipe.main(["--epochs", "30", "--checkpoint-dir", str(directory), *f5_args(dirs)]) == 0
    interrupted(directory, **(dict(classes=recipe.CLASSES, head=True) | state))


@pytest.mark.parametrize("held", recipe.CHECKPOINT_STATE)
def test_existing_state_is_refused_without_resume(tmp_path, capsys, held):
    (tmp_path / held).write_bytes(b"x")
    assert recipe.main(["--epochs", "1", "--checkpoint-dir", str(tmp_path)]) == 1
    assert "pass --resume" in capsys.readouterr().out


@pytest.mark.parametrize("state, accepted", [
    (dict(classes=29, head=True), True),
    (dict(classes=28, head=True), False),                      # the control's run
    (dict(classes=29, head=False), False),
    (dict(classes=29, head=True, status="completed"), False),
])
def test_resume_continues_only_this_recipes_interrupted_run(f5, tmp_path, capfd, monkeypatch, state, accepted):
    run = Recorded()
    monkeypatch.setattr(recipe.subprocess, "run", run)
    checkpoints = tmp_path / "ckpt"
    started(f5, checkpoints, **state)
    run.commands.clear()
    capfd.readouterr()
    code = recipe.main(["--epochs", "30", "--checkpoint-dir", str(checkpoints), *f5_args(f5), "--resume"])
    out = capfd.readouterr().out
    assert (code, len(run.commands)) == ((0, 1) if accepted else (1, 0)), out
    assert ("resuming from" in out) == accepted and ("REFUSED --resume" in out) != accepted


def _counted_again(d, checkpoints):
    """The tiles' class_stats.json changed since the start: main's class weights derive otherwise now."""
    path = d["tiles"] / "class_stats.json"
    stats = json.loads(path.read_text())
    path.write_text(json.dumps(stats | {"pixel_counts": {k: v + 1 for k, v in stats["pixel_counts"].items()}}))


def _started_on_other_labels(d, checkpoints):
    shutil.rmtree(checkpoints)
    started(d | {"p_f5": shutil.copytree(d["p_f5"], d["p_f5"].with_name("p_f5_other"))}, checkpoints)


def _distilled_again(d, checkpoints):
    """The distillation ran again in place: a new head, every label restamped, so the preflight passes."""
    with np.load(d["f5_head"]) as z:
        head = dict(z)
    np.savez(d["f5_head"], **(head | {"b2": head["b2"] + 1}))
    stamp = distill.load_head(str(d["f5_head"]))["head_sha"]
    for path in sorted(d["p_f5"].glob("*.npz")):
        np.savez_compressed(path, **(relabel.load(path) | {"head_sha": np.str_(stamp)}))


@pytest.mark.parametrize("change, message", [
    (None, None),
    (_counted_again, "differs from the class weights derived now"),
    (_started_on_other_labels, "p_f5_other, not"),
    (_distilled_again, "started with head_sha"),
    (lambda d, c: (c / recipe.RUN_RECORD).unlink(), "cannot tell which labels"),
    (lambda d, c: (c / tessera.B28_STATS).unlink(), "cannot tell which class weights"),
])
def test_resume_continues_only_on_the_labels_and_class_weights_it_started_with(f5, tmp_path, capfd, monkeypatch,
                                                                                change, message):
    run = Recorded()
    monkeypatch.setattr(recipe.subprocess, "run", run)
    checkpoints = tmp_path / "ckpt"
    started(f5, checkpoints)
    if change:
        change(f5, checkpoints)
    run.commands.clear()
    capfd.readouterr()
    held = {p.name: p.read_bytes() for p in checkpoints.iterdir()}
    code = recipe.main(["--epochs", "30", "--checkpoint-dir", str(checkpoints), *f5_args(f5), "--resume"])
    out = capfd.readouterr().out
    assert (code, len(run.commands)) == ((0, 1) if message is None else (1, 0)), out
    assert message is None or message in out
    assert {p.name: p.read_bytes() for p in checkpoints.iterdir()} == held     # nothing rewritten


def test_resume_without_state_is_refused(tmp_path, capsys):
    assert recipe.main(["--epochs", "30", "--checkpoint-dir", str(tmp_path), "--resume"]) == 1
    assert "nothing to resume" in capsys.readouterr().out


@pytest.mark.parametrize("extra", [
    ["--label-dir", "/x"], ["--checkpoint-d", "/x"], ["--num-classes=28"],
    ["--class-stats", "/x.json"], ["--warm-start-from", "/x/best_model.pt"], ["--device", "cpu", "--epochs", "99"],
])
def test_only_the_smoke_overrides_may_follow_the_separator(tmp_path, capsys, extra):
    assert recipe.main(["--epochs", "1", "--checkpoint-dir", str(tmp_path / "c"), "--", *extra]) == 1
    assert "only --backbone-name" in capsys.readouterr().out


CPU = ["--", "--backbone-name", SMOKE_BACKBONE, "--patch-size", "64", "--img-size", "64",
       "--batch-size", "2", "--num-workers", "0", "--device", "cpu"]


def test_cpu_smoke_trains_29_classes_with_the_head(f5, tmp_path, capfd, monkeypatch):
    """The recipe's flags but the backbone and the CPU overrides; capfd, as the trainer is a subprocess."""
    if not weights_cached(SMOKE_BACKBONE):
        pytest.skip(f"{SMOKE_BACKBONE} weights not in the Hugging Face cache")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    checkpoints = tmp_path / "ckpt_f5"
    argv = ["--epochs", "1", "--checkpoint-dir", str(checkpoints), *f5_args(f5), *CPU]
    code = recipe.main(argv)
    out = capfd.readouterr().out
    assert code == 0, out
    state = torch.load(checkpoints / "best_model.pt", map_location="cpu", weights_only=False)
    config = state["config"]
    assert (config["backbone_name"], config["num_classes"], config["num_temporal_frames"]) == \
           (SMOKE_BACKBONE, recipe.CLASSES, 4)
    assert config["enable_tradslag_head"] and config["enable_multitemporal"]
    (classifier,) = [v for k, v in state["state_dict"].items() if k.endswith("head.head.2.weight")]
    assert classifier.shape[0] == recipe.CLASSES
    assert f"--label-dir {f5['p_f5']}" in out and "L_frac=" in out
    weights = json.loads(re.search(r"Class weights: (\[.*\])", out)[1])
    assert len(weights) == recipe.CLASSES and weights[28] < 5.0     # its frequency, not the cap
    assert recipe.main(argv) == 1
    assert "pass --resume" in capfd.readouterr().out
    assert any("completed" in p for p in recipe.resume_problems(checkpoints, recipe.CLASSES, True))


# ── jobs ─────────────────────────────────────────────────────────────────────

NAMES = {
    "distill-f5-job.yaml": "im023-prithvi600m-f5-distill",
    "train-smoke-job.yaml": "im023-prithvi600m-ice-smoke",
    "train-f5-job.yaml": "im023-prithvi600m-f5",
    "train-control-job.yaml": "im023-prithvi600m-control-ice",
}
TRAINING = ("train-smoke-job.yaml", "train-f5-job.yaml", "train-control-job.yaml")
#: Placeholder until the pin commit after the push, then the commit itself.
SOURCE_SHA = re.compile(r"REPLACE_WITH_PUSHED_SHA|[0-9a-f]{40}")
SHA_LINE = re.compile(r"^\s*SHA=(\S+)$", re.M)
#: The TESSERA f5 jobs' pin; the source pinned here must contain it.
TESSERA_F5_PIN = "845542c15e42503109d4e2df92a2a484d3355b75"
#: What these jobs run or import; the pinned commit must carry them as at HEAD.
PINNED_SCRIPTS = (*TESSERA_F5_SCRIPTS, "scripts/im023_retrain_prithvi600m_f5.py", "imint/fm/loaders/prithvi.py")
#: ice's mmm-nlp-group quota: requests.cpu and requests.memory.
QUOTA_CPU, QUOTA_MEMORY_GI = 32, 250


def pod(doc: dict) -> dict:
    return doc["spec"]["template"]["spec"]


def container(doc: dict) -> dict:
    return pod(doc)["containers"][0]


def pinned_sha() -> str:
    (sha,) = {m for p in sorted(JOBS.glob("*.yaml")) for m in SHA_LINE.findall(body(load(p)))}
    return sha


def test_jobs_run_on_ice_and_pin_one_source():
    assert sorted(p.name for p in JOBS.glob("*.yaml")) == sorted(NAMES)
    assert SOURCE_SHA.fullmatch(pinned_sha())
    image = container(load(B28_JOBS / "train-b28-job.yaml"))["image"]
    assert "@sha256:" in image
    for name, job in NAMES.items():
        doc, text = load(JOBS / name), body(load(JOBS / name))
        assert (doc["metadata"]["name"], doc["metadata"]["namespace"]) == (job, "mmm-nlp-group")
        assert doc["spec"]["backoffLimit"] == 0
        assert 'test "$(git rev-parse HEAD)" = "$SHA"' in text
        assert text.index('[[ "$SHA" =~ ^[0-9a-f]{40}$ ]]') < text.index("apt-get")
        assert container(doc)["image"] == image
        resources = container(doc)["resources"]
        assert resources["requests"] == resources["limits"]     # ICE admission webhook
        claims = [v for v in pod(doc)["volumes"] if "persistentVolumeClaim" in v]
        assert claims == [{"name": "cephfs", "persistentVolumeClaim": {"claimName": "imint-data"}}]
        assert {m["mountPath"] for m in container(doc)["volumeMounts"]} >= {"/cephfs"}
        assert "affinity" not in pod(doc)                       # its srv02 exclusion is icekube's
        env = [e["name"] for e in container(doc)["env"]]
        assert len(env) == len(set(env))
        assert {"name": "HF_HUB_OFFLINE", "value": "1"} in container(doc)["env"]
        assert "HUGGING_FACE_HUB_TOKEN" not in env
        header = (JOBS / name).read_text().split("apiVersion:")[0]
        assert f"kubectl --context ice create --dry-run=server -f k8s/im023/prithvi600m_f5/{name}" in header


def test_an_unpinned_source_refuses_before_any_work():
    guard = next(ln.strip() for ln in body(load(JOBS / "train-f5-job.yaml")).splitlines() if "=~" in ln)
    for sha, code in (("REPLACE_WITH_PUSHED_SHA", 1), ("abc", 1), ("0" * 40, 0)):
        result = subprocess.run(["bash", "-c", f"set -euo pipefail; SHA={sha}; {guard}"],
                                capture_output=True, text=True)
        assert result.returncode == code, (sha, result.stdout)


def test_pinned_source_carries_the_scripts():
    sha = pinned_sha()
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        pytest.skip("source is pinned after the push")
    git = ["git", "-C", str(ROOT)]
    if subprocess.run([*git, "cat-file", "-e", sha], capture_output=True).returncode:
        pytest.skip(f"{sha} not in this clone")
    assert subprocess.run([*git, "merge-base", "--is-ancestor", TESSERA_F5_PIN, sha]).returncode == 0
    assert subprocess.run([*git, "merge-base", "--is-ancestor", sha, "HEAD"]).returncode == 0
    changed = subprocess.run([*git, "diff", "--name-only", sha, "HEAD", "--", *PINNED_SCRIPTS],
                             capture_output=True, text=True, check=True).stdout.split()
    assert changed == [], f"pinned SHA predates changes to {changed}: bump SHA in k8s/im023/prithvi600m_f5/"


def test_the_two_full_runs_fit_the_namespace_quota_together():
    requests = [container(load(JOBS / n))["resources"]["requests"] for n in ("train-f5-job.yaml",
                                                                              "train-control-job.yaml")]
    assert sum(int(r["cpu"]) for r in requests) == QUOTA_CPU
    assert sum(int(r["memory"].removesuffix("Gi")) for r in requests) <= QUOTA_MEMORY_GI


# ── training jobs ────────────────────────────────────────────────────────────

RECIPES = {"$F5": "/workspace/imintengine/scripts/im023_retrain_prithvi600m_f5.py",
           "$RETRAIN": "/workspace/imintengine/scripts/im023_retrain_prithvi600m.py"}
#: job → (recipe, its variant flags, epochs, checkpoint dir under /cephfs/checkpoints/im023)
RUNS = {
    "train-smoke-job.yaml": [("$F5", [], "1", "prithvi600m_ice_smoke_f5_${SHA:0:12}"),
                             ("$RETRAIN", ["--variant", "control"], "1", "prithvi600m_ice_smoke_control_${SHA:0:12}")],
    "train-f5-job.yaml": [("$F5", [], "30", "prithvi600m_f5")],
    "train-control-job.yaml": [("$RETRAIN", ["--variant", "control"], "30", "prithvi600m_control_ice")],
}


def weights_block(text: str) -> str:
    """The lines that check the foundation weights and link them where the loader looks first."""
    start = text.index("# Foundation weights")
    return text[start:text.index("\n", text.index("ln -s ", start)) + 1]


def normalised_setup(doc: dict, *, drop: str = "") -> str:
    """The setup half without ``drop`` and the recipe paths, the job name and pin normalised."""
    setup = body(doc).split("# --- run ---")[0].replace(drop, "").replace(doc["metadata"]["name"], "NAME")
    setup = "".join(ln for ln in setup.splitlines(keepends=True) if not re.match(r"(F5|RETRAIN)=", ln))
    return SHA_LINE.sub("SHA=PINNED", setup)


def test_training_jobs_call_the_recipes_on_the_b28_chains_hardware():
    b28 = load(B28_JOBS / "train-b28-job.yaml")
    for name, expected in RUNS.items():
        doc = load(JOBS / name)
        setup, run = body(doc).split("# --- run ---")
        full = name != "train-smoke-job.yaml"
        calls, directory = [], None
        for ln in run.splitlines():                             # the smoke names each variant's directory D
            if assigned := re.fullmatch(r"\s*D=(\S+)", ln):
                directory = assigned[1]
            elif re.search(r'"\$(F5|RETRAIN)"', ln):
                calls.append([directory if arg == "$D" else arg for arg in shlex.split(ln)])
        assert calls == [["python3", script, *variant, "--epochs", epochs,
                          "--checkpoint-dir", f"/cephfs/checkpoints/im023/{directory}",
                          *(["${RESUME_FLAG[@]}"] if full else [])] for script, variant, epochs, directory in expected]
        for script in {script for script, *_ in expected}:
            assert f"\n{script[1:]}={RECIPES[script]}\n" in setup
        assert ("prithvi600m_ice_smoke_${v}_${SHA:0:12}/_SMOKE_OK" in run) == full
        spec = pod(doc)
        assert spec["nodeSelector"] == {"accelerator": "nvidia-h100"}
        for key in ("resources", "volumeMounts"):
            assert container(doc)[key] == container(b28)[key], (name, key)
        assert container(doc)["resources"]["requests"] == {"cpu": "16", "memory": "80Gi", "nvidia.com/gpu": "1"}
        assert spec["volumes"][1] == pod(b28)["volumes"][1] == \
               {"name": "dshm", "emptyDir": {"medium": "Memory", "sizeLimit": "32Gi"}}
        assert spec["activeDeadlineSeconds"] == (pod(b28)["activeDeadlineSeconds"] if full else
                                                 pod(load(B28_JOBS / "train-smoke-job.yaml"))["activeDeadlineSeconds"])
        assert "activeDeadlineSeconds" not in doc["spec"]       # queue time is free
        assert ({"name": "RESUME", "value": "0"} in container(doc)["env"]) == full   # resuming is an explicit edit


def test_training_setup_is_the_b28_chains_plus_the_checked_weights():
    b28 = normalised_setup(load(B28_JOBS / "train-b28-job.yaml"))
    blocks = set()
    for name in TRAINING:
        doc = load(JOBS / name)
        setup = body(doc).split("# --- run ---")[0]
        block = weights_block(setup)
        blocks.add(block)
        assert normalised_setup(doc, drop=block) == b28
        assert setup.index("pip install --no-cache-dir -e") < setup.index(block) < setup.index("cd /cephfs")
    assert len(blocks) == 1


def test_weights_are_the_published_checkpoint_where_the_loader_looks_first():
    block = weights_block(body(load(JOBS / "train-f5-job.yaml")))
    spec = MODEL_CONFIGS["prithvi_600m"].loader_kwargs
    assert spec["weights_filename"] == provenance.FOUNDATION_CHECKPOINT_NAME
    blobs = f"/cephfs/model_cache/hf/models--{spec['hf_repo'].replace('/', '--')}/blobs"
    assert f"\nPRITHVI_SHA256={provenance.FOUNDATION_CHECKPOINT_SHA256}\n" in block
    assert f"\nPRITHVI_WEIGHTS={blobs}/$PRITHVI_SHA256\n" in block
    assert f" -eq {provenance.FOUNDATION_CHECKPOINT_SIZE_BYTES} " in block
    # load_prithvi's prithvi_dir: imint/fm/prithvi_mae, beside its loaders package.
    loader_dir = Path(prithvi_loader.__file__).resolve().parents[1] / "prithvi_mae"
    link = f"{loader_dir.relative_to(ROOT)}/{spec['weights_filename']}"
    assert block.rstrip().splitlines()[-1] == f'ln -s "$PRITHVI_WEIGHTS" {link}'


def run_guard(script: str, cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", "-c", f"set -euo pipefail\n{script}"], cwd=cwd, capture_output=True, text=True)


@pytest.fixture
def blob(tmp_path):
    """A stand-in for the weights, named by its sha256 as in the Hugging Face cache."""
    content = b"prithvi weights"
    path = tmp_path / "blobs" / hashlib.sha256(content).hexdigest()
    path.parent.mkdir()
    path.write_bytes(content)
    return path


def weights_guard(blob: Path, size: int) -> str:
    block = weights_block(body(load(JOBS / "train-f5-job.yaml")))
    return (block.replace(provenance.FOUNDATION_CHECKPOINT_SHA256, blob.name)
                 .replace(str(provenance.FOUNDATION_CHECKPOINT_SIZE_BYTES), str(size))
                 .replace("/cephfs/model_cache/hf/models--ibm-nasa-geospatial--Prithvi-EO-2.0-600M-TL/blobs",
                          str(blob.parent)))


@pytest.mark.parametrize("damage, message", [
    (None, None),
    (lambda b: b.write_bytes(b.read_bytes() + b"!"), "bytes"),
    (lambda b: b.write_bytes(b"x" * b.stat().st_size), "sha256 is not"),   # same size, other bytes
    (lambda b: b.unlink(), "bytes"),
])
def test_weights_guard_links_only_the_checked_file(blob, tmp_path, damage, message):
    checkout = tmp_path / "imintengine"
    (checkout / "imint" / "fm" / "prithvi_mae").mkdir(parents=True)
    script = weights_guard(blob, blob.stat().st_size)
    if damage:
        damage(blob)
    result = run_guard(script, checkout)
    link = checkout / "imint" / "fm" / "prithvi_mae" / provenance.FOUNDATION_CHECKPOINT_NAME
    if message is None:
        assert result.returncode == 0, result.stdout + result.stderr
        assert link.is_symlink() and link.resolve() == blob.resolve()
    else:
        assert result.returncode == 1 and message in result.stdout, result.stdout + result.stderr
        assert not link.is_symlink()


#: The smoke's recipes: each refuses a directory holding a model, as they do, and the control
#: fails while CONTROL_FAILS is set. The checkpoint directory is the last argument.
RECIPES_STUB = """\
python3() {
  local d=${!#}
  echo "$1" >> "$CALLS"
  if [ -e "$d/best_model.pt" ]; then echo "REFUSED: $d already holds best_model.pt"; return 1; fi
  if [ "$1" = "$RETRAIN" ] && [ -n "$CONTROL_FAILS" ]; then return 1; fi
  mkdir -p "$d"
  touch "$d/best_model.pt"
}
"""


def smoke(root: Path, cwd: Path, sha: str, *, control_fails: bool = False) -> tuple[subprocess.CompletedProcess,
                                                                                      list[str]]:
    """The smoke job's run block at ``sha`` with its checkpoints under ``root``, and the recipes it called."""
    run = body(load(JOBS / "train-smoke-job.yaml")).split("# --- run ---")[1]
    calls = cwd / "calls"
    calls.write_text("")
    result = run_guard(f"SHA={sha}\nF5=f5.py\nRETRAIN=retrain.py\nCALLS={calls}\n"
                       f"CONTROL_FAILS={'1' if control_fails else ''}\n{RECIPES_STUB}"
                       f"{run.replace('/cephfs/checkpoints/im023', str(root))}", cwd)
    return result, calls.read_text().split()


def test_full_runs_need_a_smoke_that_passed_at_their_commit(tmp_path):
    """Re-pinning to a new commit invalidates the old smoke; f5 and the control need both."""
    guards = set()
    for name in ("train-f5-job.yaml", "train-control-job.yaml"):
        run = body(load(JOBS / name)).split("# --- run ---")[1]
        guards.add(run[run.index("for v in f5 control; do"):run.index("RESUME_FLAG=")])
    (guard,) = guards
    root = tmp_path / "im023"

    def gate(sha: str) -> int:
        return run_guard(f"SHA={sha}\n{guard.replace('/cephfs/checkpoints/im023', str(root))}", tmp_path).returncode

    first, second = "a" * 40, "b" * 40
    assert gate(first) == 1                                      # no smoke yet
    assert smoke(root, tmp_path, first, control_fails=True)[0].returncode == 1
    assert gate(first) == 1                                      # f5's alone is not enough
    assert smoke(root, tmp_path, first)[0].returncode == 0 and gate(first) == 0
    assert gate(second) == 1                                     # re-pinned: first's smoke does not count


def test_a_smoke_rerun_repeats_only_the_variant_that_has_not_passed(tmp_path):
    root, first = tmp_path / "im023", "a" * 40
    result, called = smoke(root, tmp_path, first, control_fails=True)
    assert result.returncode == 1 and called == ["f5.py", "retrain.py"]
    result, called = smoke(root, tmp_path, first)
    assert result.returncode == 0 and called == ["retrain.py"], result.stdout + result.stderr
    assert f"f5: smoke passed at {first} already, skipped" in result.stdout
    assert smoke(root, tmp_path, first)[1] == []                 # both passed: nothing reruns
    assert smoke(root, tmp_path, "b" * 40)[1] == ["f5.py", "retrain.py"]   # a new commit smokes both


# ── distillation job ─────────────────────────────────────────────────────────

DISTILL = JOBS / "distill-f5-job.yaml"
R4_FEATURES = "/cephfs/distill/heads/prithvi600m_r2_plot_features.parquet"


@pytest.mark.parametrize("script", sorted(CHAIN))
def test_distill_steps_are_r4_prithvis_but_for_the_tessera_f5_changes(script):
    ours, r4 = step(DISTILL, script), step(LADDER_DISTILL, script)
    changed, added = CHAIN[script]
    assert {k for k in r4 if ours.get(k) != r4[k]} == changed
    assert set(ours) - set(r4) == added
    if "--truth-col" in added:
        assert ours["--truth-col"] == truth.TRUTH_COL


def test_truth_steps_are_tessera_f5s_against_prithvis_features():
    (derive, same), (tessera_derive, tessera_same) = (invocations(body(load(p)), "scripts/nfi_truth_f5.py")
                                                      for p in (DISTILL, TESSERA_F5_DISTILL))
    assert derive == tessera_derive
    assert differing(same, tessera_same) == {"--reference"}
    assert same["--reference"] == R4_FEATURES == step(LADDER_DISTILL, "scripts/extract_plot_features.py")["--out"]


def test_distill_job_writes_new_paths_and_signals_last():
    text = body(load(DISTILL))
    dense = step(DISTILL, "scripts/distill_forest_labels.py")
    relabelled = step(B28_JOBS / "relabel-b28-job.yaml", "scripts/relabel_distilled_b28.py")
    # The NMD labels main's class weights are taken in (its manifest's outputs.nmd).
    assert dense["--label-dir"] == relabelled["--nmd-b28"] == "/cephfs/nmd2023_labels_b28"
    assert relabelled["--distill-out"] == recipe.PATHS["b28_label_dir"]
    assert dense["--out-dir"] == recipe.PATHS["f5_label_dir"]
    assert dense["--forest-classes"] == ",".join(map(str, recipe.F5_FOREST_CLASSES))
    assert dense["--expect-cohort"] == recipe.PATHS["r2_label_dir"]
    assert f"HEAD={recipe.PATHS['f5_head']}" in text
    assert "--require-npz-key" not in text                     # R4's Prithvi cohort is every tile
    run = text.split("# --- run ---")[1]
    assert run.index('rm -f "$OUT/_GATE_OK"') < run.index("scripts/nfi_truth_f5.py derive")
    assert run.rstrip().splitlines()[-2].strip() == 'touch "$OUT/_GATE_OK"'
    assert run.index("same-plots") < run.index("scripts/train_distill_head.py")
    assert "&&" not in run                     # set -e does not stop on a failed non-final && member
    assert "\nW=/cephfs/im023/prithvi600m_f5_distill/" in text
    # R4's distillation outputs are only read.
    for r4_output in ("/cephfs/distill/prithvi600m_r2\n", "heads/prithvi600m_r2_head.npz",
                      "heads/prithvi600m_r2_split.json"):
        assert r4_output not in run


def test_distill_job_installs_as_tessera_f5s_and_runs_where_r4s_did():
    ours, theirs, ladder = (load(p) for p in (DISTILL, TESSERA_F5_DISTILL, LADDER_DISTILL))

    def setup(doc: dict) -> str:
        head = body(doc).split("\nCKPT=")[0].replace(doc["metadata"]["name"], "NAME")
        return SHA_LINE.sub("SHA=PINNED", head)

    assert setup(ours) == setup(theirs)                         # torch 2.10.0+cu126, pinned checkout
    assert pod(ours)["nodeSelector"] == pod(ladder)["nodeSelector"] == {"accelerator": "nvidia-gtx-2080ti"}
    assert container(ours)["resources"] == container(ladder)["resources"]
    assert ours["spec"]["activeDeadlineSeconds"] == ladder["spec"]["activeDeadlineSeconds"]
    assert [(m["name"], m["mountPath"]) for m in container(ours)["volumeMounts"]] == \
           [("cephfs", "/cephfs"), ("cephfs", "/data")]        # the plot index's absolute /data paths


#: Everything the steps read, R4's gate included; the job checks each is there before any step.
DISTILL_INPUTS = ("$CKPT", "$PIN", "$INDEX", "$R4_FEATURES", "$FREEZE", "$LABELS/relabel_manifest.json",
                  "/cephfs/distill/prithvi600m_r2/_GATE_OK")


def input_check(text: str) -> str:
    """The input paths and the loop that refuses a missing one."""
    start = text.index("\nCKPT=") + 1
    return text[start:text.index("\ndone\n", start) + len("\ndone\n")]


def test_distill_job_checks_its_inputs_before_any_step():
    text = body(load(DISTILL))
    check = input_check(text)
    listed = check[check.index("for f in ") + len("for f in "):check.index("; do")]
    assert set(shlex.split(listed.replace("\\\n", " "))) >= set(DISTILL_INPUTS)
    assert text.index(check) + len(check) < text.index("# --- run ---")


@pytest.mark.parametrize("missing", [None, *DISTILL_INPUTS])
def test_input_check_refuses_a_missing_input(tmp_path, missing):
    check = input_check(body(load(DISTILL))).replace("/cephfs/", f"{tmp_path}/")
    assigned = dict(re.findall(r"^(\w+)=(\S+)$", check, re.M))
    for listed in DISTILL_INPUTS:
        path = Path(re.sub(r"\$(\w+)", lambda m: assigned[m[1]], listed.replace("/cephfs/", f"{tmp_path}/")))
        path.parent.mkdir(parents=True, exist_ok=True)
        if listed != missing:
            path.touch()
    result = run_guard(check, tmp_path)
    assert result.returncode == (0 if missing is None else 1), result.stdout + result.stderr
    assert missing is None or "FATAL: missing" in result.stdout


#: R4's rung-2 checkpoint as the crop distillation records it; the job's copy must be its bytes.
R2_CHECKPOINT = crop_protocol.model_protocol("prithvi600m")


def checkpoint_guard(text: str) -> str:
    start = text.index("R2_SHA256=")
    return text[start:text.index("\n", text.index("sha256sum", start)) + 1]


def test_distill_job_checks_the_copied_checkpoint_before_any_step():
    text = body(load(DISTILL))
    guard = checkpoint_guard(text)
    assert f"\nCKPT={R2_CHECKPOINT.checkpoint_path}\n" in text
    assert f"R2_SHA256={R2_CHECKPOINT.checkpoint_sha256}\n" in guard
    assert f" -eq {R2_CHECKPOINT.checkpoint_size} " in guard
    assert text.index("$LABELS/relabel_manifest.json") < text.index(guard) < text.index("# --- run ---")


@pytest.mark.parametrize("damage, message", [
    (None, None),
    (lambda b: b.write_bytes(b.read_bytes() + b"!"), "bytes"),
    (lambda b: b.write_bytes(b"x" * b.stat().st_size), "sha256 is not"),
])
def test_checkpoint_guard_refuses_another_file(blob, tmp_path, damage, message):
    guard = (checkpoint_guard(body(load(DISTILL))).replace(R2_CHECKPOINT.checkpoint_sha256, blob.name)
             .replace(str(R2_CHECKPOINT.checkpoint_size), str(blob.stat().st_size)))
    if damage:
        damage(blob)
    result = run_guard(f"CKPT={blob}\n{guard}", tmp_path)
    assert result.returncode == (0 if message is None else 1), result.stdout + result.stderr
    assert message is None or message in result.stdout
