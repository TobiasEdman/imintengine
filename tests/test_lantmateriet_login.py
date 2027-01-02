"""Lantmäteriet höjddata login: optional secrets and the setup script."""
import os
from pathlib import Path
import shutil
import stat
import subprocess

import pytest

from imint.config import secrets

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "set_lantmateriet_login.sh"
REQUIRED = {"DES_USER": "u", "DES_PASSWORD": "p", "CDSE_CLIENT_ID": "i", "CDSE_CLIENT_SECRET": "s"}


def test_the_login_is_an_optional_secret_and_never_printed():
    loaded = secrets._collect({**REQUIRED, "LANTMATERIET_USER": "geo-user",
                               "LANTMATERIET_PASSWORD": "geo-password-value"})
    assert (loaded.LANTMATERIET_USER, loaded.LANTMATERIET_PASSWORD) == ("geo-user", "geo-password-value")
    assert "geo-password-value" not in repr(loaded) and "geo-user" not in repr(loaded)
    assert secrets._collect(dict(REQUIRED)).LANTMATERIET_PASSWORD is None
    optional = dict(secrets.OPTIONAL_SECRETS)
    assert {"LANTMATERIET_USER", "LANTMATERIET_PASSWORD"} <= set(optional)


@pytest.fixture
def checkout(tmp_path):
    """A throwaway git checkout with a gitignored dev.env and a fake curl on PATH."""
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    (repo / "config" / "environments").mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / ".gitignore").write_text("config/environments/dev.env\n")
    env_file = repo / "config" / "environments" / "dev.env"
    env_file.write_text("DES_USER=keep-me\nLANTMATERIET_USER='old'\n")
    shutil.copy(SCRIPT, repo / "scripts" / SCRIPT.name)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "curl"   # reads the -K config from stdin, prints $FAKE_STATUS, records argv
    fake.write_text('#!/bin/bash\ncat > "$FAKE_CONFIG"\necho "$@" > "$FAKE_ARGV"\n'
                    'printf "%s" "$FAKE_STATUS"\nexit "${FAKE_EXIT:-0}"\n')
    fake.chmod(0o755)
    return repo, env_file, bin_dir, tmp_path


def run(checkout, status: str, answers: str, curl_exit: int = 0):
    repo, _, bin_dir, tmp_path = checkout
    temp_dir = tmp_path / "mktemp"   # where the script's temp file goes, so a test can see it removed
    temp_dir.mkdir(exist_ok=True)
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "FAKE_STATUS": status,
           "FAKE_EXIT": str(curl_exit), "TMPDIR": str(temp_dir),
           "FAKE_CONFIG": str(tmp_path / "curl-config"), "FAKE_ARGV": str(tmp_path / "curl-argv")}
    env.pop("IMINT_ENV", None)
    return subprocess.run(["bash", str(repo / "scripts" / SCRIPT.name)], input=answers, text=True,
                          capture_output=True, env=env)


def test_script_stores_an_accepted_login_once_and_keeps_other_keys(checkout):
    repo, env_file, _, tmp_path = checkout
    for status in ("206", "200"):   # a ranged GET answers 206; running twice never duplicates
        result = run(checkout, status, "geo-user\ngeo-password-value\n")
        assert result.returncode == 0, result.stdout + result.stderr
    text = env_file.read_text()
    assert text.count("LANTMATERIET_USER=") == 1 and text.count("LANTMATERIET_PASSWORD=") == 1
    assert "DES_USER=keep-me" in text and "'old'" not in text
    assert "LANTMATERIET_PASSWORD='geo-password-value'" in text
    assert stat.S_IMODE(env_file.stat().st_mode) == 0o600
    assert "geo-password-value" not in result.stdout + result.stderr
    assert "geo-password-value" not in (tmp_path / "curl-argv").read_text()   # never on argv
    assert "geo-user:geo-password-value" in (tmp_path / "curl-config").read_text()   # via stdin
    assert "-r 0-0" in (tmp_path / "curl-argv").read_text()   # one byte, not a download
    assert sorted(p.name for p in env_file.parent.iterdir()) == ["dev.env"]   # no temp file left


@pytest.mark.parametrize("status, curl_exit, message", [
    ("401", 0, "wrong username or password"),
    ("403", 0, "Order\n'Markhöjdmodell Nedladdning, grid 1+' in Geotorget"),
    ("500", 0, "unexpected HTTP 500"),
    ("000", 7, "unexpected HTTP 000"),   # host unreachable: curl fails, the script still explains
])
def test_script_refuses_a_rejected_login_and_leaves_the_file_unchanged(checkout, status, curl_exit, message):
    _, env_file, _, _ = checkout
    before = env_file.read_text()
    result = run(checkout, status, "geo-user\nwrong\n", curl_exit)
    assert result.returncode == 1 and f"HTTP {status}" in result.stdout and message in result.stdout
    assert env_file.read_text() == before


@pytest.mark.parametrize("answers", ["geo'user\ngeo-password-value\n", "geo-user\npa'ss\n"])
def test_script_refuses_a_single_quote_before_testing_the_login(checkout, answers):
    _, env_file, _, tmp_path = checkout
    before = env_file.read_text()
    result = run(checkout, "206", answers)
    assert result.returncode == 1 and "single quote" in result.stdout
    assert env_file.read_text() == before and not (tmp_path / "curl-config").exists()   # curl never ran


def test_script_keeps_the_env_file_when_it_cannot_be_read(checkout):
    _, env_file, bin_dir, tmp_path = checkout
    before = env_file.read_text()
    fake_grep = bin_dir / "grep"   # exit 2 = read error, unlike exit 1 = no other lines
    fake_grep.write_text("#!/bin/bash\nexit 2\n")
    fake_grep.chmod(0o755)
    result = run(checkout, "206", "geo-user\ngeo-password-value\n")
    assert result.returncode != 0 and "Stored" not in result.stdout
    assert env_file.read_text() == before and list((tmp_path / "mktemp").iterdir()) == []


def test_script_refuses_an_env_file_that_is_not_gitignored(checkout):
    repo, env_file, _, _ = checkout
    (repo / ".gitignore").write_text("")
    result = run(checkout, "200", "geo-user\ngeo-password-value\n")
    assert result.returncode == 1 and "not gitignored" in result.stdout
    assert "geo-password-value" not in env_file.read_text()


@pytest.mark.parametrize("password, quoted", [('pa"ss', 'pa\\"ss'), ("pa\\ss", "pa\\\\ss")])
def test_quotes_and_backslashes_reach_curl_intact(checkout, password, quoted):
    _, env_file, _, tmp_path = checkout
    result = run(checkout, "206", f"geo-user\n{password}\n")
    assert result.returncode == 0, result.stdout + result.stderr
    config = (tmp_path / "curl-config").read_text()
    assert config == f'user = "geo-user:{quoted}"\n'
    assert f"LANTMATERIET_PASSWORD='{password}'" in env_file.read_text()   # stored raw
    if shutil.which("curl"):   # the real curl parses the escaped line back to the raw login
        source = tmp_path / "libcurl.c"
        subprocess.run(["curl", "-sS", "-K", "-", "--libcurl", str(source), "--max-time", "2",
                        "http://127.0.0.1:9/"], input=config, text=True, capture_output=True)
        line = next(l for l in source.read_text().splitlines() if "CURLOPT_USERPWD" in l)
        c_literal = "geo-user:" + password.replace("\\", "\\\\").replace('"', '\\"')
        assert f'"{c_literal}"' in line
