"""Lantmäteriet DTM download against a local fake of the STAC API and dl1 file host."""
import base64
import hashlib
import http.server
import json
import subprocess
import threading

import pytest

from scripts import download_lantmateriet_dtm as dtm

LOGIN = ("geo-user", "geo-password-value")
GOOD = "Basic " + base64.b64encode(":".join(LOGIN).encode()).decode()
NO_ACCESS = "Basic " + base64.b64encode(b"personal:login").decode()
FILES = {f"m{i}.tif": bytes(range(256)) * (40 + i) for i in range(3)}


class Fake(http.server.BaseHTTPRequestHandler):
    seen: list = []          # (path, Authorization header) per GET
    corrupt: set = set()     # file names served with one flipped byte
    truncate: set = set()    # file names whose connection closes halfway
    empty = False            # the search finds nothing
    duplicate = False        # the second page repeats m0.tif's file name under another id

    def log_message(self, *args):
        pass

    def reply(self, status, body=b"", headers=(), length=None):
        self.send_response(status)
        for key, value in headers:
            self.send_header(key, value)
        self.send_header("Content-Length", str(len(body) if length is None else length))
        self.end_headers()
        self.wfile.write(body)

    def item(self, name):
        base = f"http://127.0.0.1:{self.server.server_port}"
        data = FILES[name]
        return {"id": name[:-4], "assets": {"data": {
            "href": f"{base}/hojd/data/{name}", "file:size": len(data),
            "file:checksum": "1220" + hashlib.sha256(data).hexdigest(), "proj:code": "EPSG:5845"}}}

    def do_POST(self):   # search; the second page comes from a POST "next" link with a body
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert body["collections"] == ["dtm-cog"] and len(body["bbox"]) == 4
        if Fake.empty:
            page = {"features": [], "links": []}
        elif body.get("page") == 2:
            last = {**self.item("m0.tif"), "id": "m0-again"} if Fake.duplicate else self.item("m2.tif")
            page = {"features": [last], "links": []}
        else:
            nxt = {"rel": "next", "href": f"http://127.0.0.1:{self.server.server_port}/search",
                   "method": "POST", "body": {**body, "page": 2}}
            page = {"features": [self.item("m1.tif"), self.item("m0.tif")], "links": [nxt]}
        self.reply(200, json.dumps(page).encode(), [("Content-Type", "application/json")])

    def do_GET(self):
        auth = self.headers.get("Authorization")
        Fake.seen.append((self.path, auth))
        name = self.path.rsplit("/", 1)[1]
        if self.path.startswith("/redirect/"):
            return self.reply(302, headers=[("Location", "/hojd/data/" + name)])
        if auth == NO_ACCESS:   # a valid login without the product's right
            return self.reply(403)
        if auth != GOOD:
            return self.reply(401)
        data = FILES[name]
        if name in Fake.corrupt:
            data = data[:-1] + bytes([data[-1] ^ 1])
        if self.headers.get("Range") == "bytes=0-0":
            return self.reply(206, data[:1])
        if name in Fake.truncate:   # promise the whole file, send half, drop the connection
            self.close_connection = True
            return self.reply(200, data[:len(data) // 2], length=len(data))
        self.reply(200, data)


@pytest.fixture
def server(monkeypatch):
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    Fake.seen, Fake.corrupt, Fake.truncate, Fake.empty, Fake.duplicate = [], set(), set(), False, False
    monkeypatch.setenv("LANTMATERIET_USER", LOGIN[0])
    monkeypatch.setenv("LANTMATERIET_PASSWORD", LOGIN[1])
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()


def run(url, *extra):
    return dtm.main(["--bbox", "15.3", "58.5", "15.5", "58.7", "--stac-url", url, "--auth-host", "127.0.0.1",
                     *extra])


def test_downloads_every_page_verifies_and_writes_a_manifest(server, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(dtm, "git_sha", lambda: "a" * 40)   # the suite also runs outside a git checkout
    assert run(server, "--out", str(tmp_path)) == 0
    assert {p.name for p in tmp_path.iterdir()} == {"m0.tif", "m1.tif", "m2.tif", "MANIFEST.json"}
    assert all((tmp_path / name).read_bytes() == data for name, data in FILES.items())
    manifest = json.loads((tmp_path / "MANIFEST.json").read_text())
    assert [f["item"] for f in manifest["files"]] == ["m0", "m1", "m2"]   # sorted by id
    assert manifest["files"][0]["sha256"] == hashlib.sha256(FILES["m0.tif"]).hexdigest()
    assert manifest["git_sha"] == "a" * 40 and "--out" in manifest["argv"]
    assert LOGIN[1] not in capsys.readouterr().out + (tmp_path / "MANIFEST.json").read_text()


def test_a_rerun_reverifies_without_a_login_and_refetches_only_a_bad_file(server, tmp_path, monkeypatch, capsys):
    assert run(server, "--out", str(tmp_path)) == 0
    monkeypatch.delenv("LANTMATERIET_PASSWORD")   # everything verified: no login is needed
    Fake.seen.clear()
    assert run(server, "--out", str(tmp_path)) == 0 and Fake.seen == []
    assert capsys.readouterr().out.count("present, verified") == 3
    bad = tmp_path / "m1.tif"   # same size, one byte flipped: must be fetched again
    bad.write_bytes(FILES["m1.tif"][:-1] + bytes([FILES["m1.tif"][-1] ^ 1]))
    monkeypatch.setenv("LANTMATERIET_PASSWORD", LOGIN[1])
    assert run(server, "--out", str(tmp_path)) == 0
    assert bad.read_bytes() == FILES["m1.tif"]
    assert [path for path, _ in Fake.seen] == ["/hojd/data/m1.tif"] * 2   # the probe, then the file


def test_list_needs_no_login_and_no_out(server, monkeypatch, capsys):
    monkeypatch.delenv("LANTMATERIET_PASSWORD")
    assert run(server, "--list") == 0
    assert "3 tiles" in capsys.readouterr().out and Fake.seen == []
    with pytest.raises(SystemExit):   # without --list, --out is required
        run(server)


def test_an_empty_search_fetches_nothing(server, tmp_path, capsys):
    Fake.empty = True
    assert run(server, "--out", str(tmp_path / "out")) == 1
    assert "No dtm-cog tiles" in capsys.readouterr().out
    assert not (tmp_path / "out").exists() and Fake.seen == []


def test_the_login_is_read_from_an_env_file(server, tmp_path, monkeypatch):
    monkeypatch.delenv("LANTMATERIET_USER")
    monkeypatch.delenv("LANTMATERIET_PASSWORD")
    monkeypatch.setattr("builtins.input", lambda prompt: pytest.fail("prompted despite --env-file"))
    env_file = tmp_path / "dev.env"   # as scripts/set_lantmateriet_login.sh writes it
    env_file.write_text(f"DES_USER=other\nLANTMATERIET_USER='{LOGIN[0]}'\nLANTMATERIET_PASSWORD='{LOGIN[1]}'\n")
    assert run(server, "--out", str(tmp_path / "out"), "--env-file", str(env_file)) == 0
    assert {auth for _, auth in Fake.seen} == {GOOD}


@pytest.mark.parametrize("environment, file_login", [
    (LOGIN, ("geo-user", "wrong")),   # a complete environment wins over the file
    ((LOGIN[0], None), LOGIN),        # a partial environment falls back to the file
])
def test_the_environment_comes_before_the_env_file(server, tmp_path, monkeypatch, environment, file_login):
    if environment[1] is None:
        monkeypatch.delenv("LANTMATERIET_PASSWORD")
    monkeypatch.setattr("builtins.input", lambda prompt: pytest.fail("prompted"))
    env_file = tmp_path / "dev.env"
    env_file.write_text(f"LANTMATERIET_USER='{file_login[0]}'\nLANTMATERIET_PASSWORD='{file_login[1]}'\n")
    assert run(server, "--out", str(tmp_path / "out"), "--env-file", str(env_file)) == 0
    assert {auth for _, auth in Fake.seen} == {GOOD}


def test_tiles_sharing_a_file_name_are_refused_before_any_download(server, tmp_path):
    Fake.duplicate = True
    with pytest.raises(ValueError, match=r"tiles share a file name: \['m0.tif'\]"):
        run(server, "--out", str(tmp_path / "out"))
    assert not (tmp_path / "out").exists() and Fake.seen == []


@pytest.mark.parametrize("error", [OSError("no git"), subprocess.CalledProcessError(128, "git")])
def test_git_sha_is_none_outside_a_git_checkout(monkeypatch, error):
    def fail(*args, **kwargs):
        raise error
    monkeypatch.setattr(dtm.subprocess, "run", fail)
    assert dtm.git_sha() is None


@pytest.mark.parametrize("login, status, reason", [
    (("geo-user", "wrong"), 401, "wrong username or password"),
    (("personal", "login"), 403, "lacks 'Markhöjdmodell Nedladdning'"),
])
def test_a_refused_login_downloads_nothing(server, tmp_path, monkeypatch, capsys, login, status, reason):
    monkeypatch.setenv("LANTMATERIET_USER", login[0])
    monkeypatch.setenv("LANTMATERIET_PASSWORD", login[1])
    assert run(server, "--out", str(tmp_path)) == 1
    out = capsys.readouterr().out
    assert f"HTTP {status}" in out and reason in out and list(tmp_path.iterdir()) == []
    assert len(Fake.seen) == 1   # only the one-byte probe


def test_an_empty_answer_aborts_before_any_request(server, tmp_path, monkeypatch):
    monkeypatch.delenv("LANTMATERIET_USER")
    monkeypatch.delenv("LANTMATERIET_PASSWORD")
    monkeypatch.setattr("builtins.input", lambda prompt: "")
    monkeypatch.setattr(dtm.getpass, "getpass", lambda prompt: "")
    with pytest.raises(SystemExit, match="empty username"):
        run(server, "--out", str(tmp_path))
    assert Fake.seen == []


@pytest.mark.parametrize("fault", ["corrupt", "truncate"])
def test_a_bad_file_leaves_no_file_and_no_part(server, tmp_path, fault):
    setattr(Fake, fault, {"m1.tif"})
    with pytest.raises(ValueError, match="catalogue lists"):
        run(server, "--out", str(tmp_path))
    assert {p.name for p in tmp_path.iterdir()} == {"m0.tif"}   # no m1.tif, no .part, no manifest


def test_a_reset_mid_stream_leaves_no_part(server, tmp_path, monkeypatch):
    real = dtm.urllib.request.urlopen

    def resetting(request, timeout):   # the file GET delivers one block, then the connection resets
        response = real(request, timeout=timeout)
        if request.get_method() == "GET" and request.get_header("Range") is None:
            blocks = iter([response.read(64)])

            def read(n):
                try:
                    return next(blocks)
                except StopIteration:
                    raise ConnectionResetError("reset mid-stream") from None
            response.read = read
        return response

    monkeypatch.setattr(dtm.urllib.request, "urlopen", resetting)
    with pytest.raises(ConnectionResetError):
        run(server, "--out", str(tmp_path))
    assert list(tmp_path.iterdir()) == []


def test_the_login_goes_only_over_https_to_the_auth_host_and_never_across_a_redirect(server):
    for url, host in [("https://elsewhere.example/hojd/data/m0.tif", "127.0.0.1"),
                      ("http://dl1.lantmateriet.se/hojd/data/m0.tif", "dl1.lantmateriet.se")]:
        with pytest.raises(ValueError, match="refusing to send the login"):
            dtm.authorized(url, host, GOOD)
    assert dtm.authorized("https://dl1.lantmateriet.se/hojd/data/m0.tif", "dl1.lantmateriet.se", GOOD)
    request = dtm.authorized(f"{server}/redirect/m0.tif", "127.0.0.1", GOOD)
    with pytest.raises(dtm.urllib.error.HTTPError) as err:   # the redirected GET arrives without the header
        dtm.urllib.request.urlopen(request, timeout=10)
    assert err.value.code == 401
    assert Fake.seen == [("/redirect/m0.tif", GOOD), ("/hojd/data/m0.tif", None)]


def test_a_checksum_that_is_not_sha256_is_refused():
    with pytest.raises(ValueError, match="not a sha2-256 multihash"):
        dtm.expected({"href": "x", "file:size": 1, "file:checksum": "1114" + "0" * 40})
