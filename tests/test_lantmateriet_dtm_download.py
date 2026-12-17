"""Lantmäteriet DTM download against a local fake of the STAC API and dl1 file host."""
import base64
import hashlib
import http.server
import json
import threading

import pytest

from scripts import download_lantmateriet_dtm as dtm

LOGIN = ("geo-user", "geo-password-value")
GOOD = "Basic " + base64.b64encode(":".join(LOGIN).encode()).decode()
NO_ACCESS = "Basic " + base64.b64encode(b"personal:login").decode()
FILES = {f"m{i}.tif": bytes(range(256)) * (40 + i) for i in range(3)}


class Fake(http.server.BaseHTTPRequestHandler):
    seen: list = []          # (path, Authorization header) per request
    corrupt: set = set()     # file names served with one flipped byte

    def log_message(self, *args):
        pass

    def reply(self, status, body=b"", headers=()):
        self.send_response(status)
        for key, value in headers:
            self.send_header(key, value)
        self.send_header("Content-Length", str(len(body)))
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
        if body.get("page") == 2:
            page = {"features": [self.item("m2.tif")], "links": []}
        else:
            nxt = {"rel": "next", "href": f"http://127.0.0.1:{self.server.server_port}/search",
                   "method": "POST", "body": {**body, "page": 2}}
            page = {"features": [self.item("m1.tif"), self.item("m0.tif")], "links": [nxt]}
        self.reply(200, json.dumps(page).encode(), [("Content-Type", "application/json")])

    def do_GET(self):
        auth = self.headers.get("Authorization")
        Fake.seen.append((self.path, auth))
        if self.path.startswith("/redirect/"):
            return self.reply(302, headers=[("Location", "/hojd/data/" + self.path.rsplit("/", 1)[1])])
        if auth == NO_ACCESS:   # a valid login without the product's right
            return self.reply(403)
        if auth != GOOD:
            return self.reply(401)
        data = FILES[self.path.rsplit("/", 1)[1]]
        if self.path.rsplit("/", 1)[1] in Fake.corrupt:
            data = data[:-1] + bytes([data[-1] ^ 1])
        if self.headers.get("Range") == "bytes=0-0":
            return self.reply(206, data[:1])
        self.reply(200, data)


@pytest.fixture
def server(monkeypatch):
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    Fake.seen, Fake.corrupt = [], set()
    monkeypatch.setenv("LANTMATERIET_USER", LOGIN[0])
    monkeypatch.setenv("LANTMATERIET_PASSWORD", LOGIN[1])
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()


def run(url, out, *extra):
    return dtm.main(["--bbox", "15.3", "58.5", "15.5", "58.7", "--out", str(out),
                     "--stac-url", url, "--auth-host", "127.0.0.1", *extra])


def test_downloads_every_page_verifies_and_writes_a_manifest(server, tmp_path, capsys):
    assert run(server, tmp_path) == 0
    assert {p.name for p in tmp_path.iterdir()} == {"m0.tif", "m1.tif", "m2.tif", "MANIFEST.json"}
    assert all((tmp_path / name).read_bytes() == data for name, data in FILES.items())
    manifest = json.loads((tmp_path / "MANIFEST.json").read_text())
    assert [f["item"] for f in manifest["files"]] == ["m0", "m1", "m2"]   # sorted by id
    assert manifest["files"][0]["sha256"] == hashlib.sha256(FILES["m0.tif"]).hexdigest()
    assert LOGIN[1] not in capsys.readouterr().out + (tmp_path / "MANIFEST.json").read_text()
    # a rerun reads nothing again: only the one-byte login probe reaches the file host
    Fake.seen.clear()
    assert run(server, tmp_path) == 0 and len(Fake.seen) == 1
    assert "present, verified" in capsys.readouterr().out


def test_list_needs_no_login_and_downloads_nothing(server, tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("LANTMATERIET_PASSWORD")
    assert run(server, tmp_path / "out", "--list") == 0
    assert "3 tiles" in capsys.readouterr().out and not (tmp_path / "out").exists() and Fake.seen == []


@pytest.mark.parametrize("login, status, reason", [
    (("geo-user", "wrong"), 401, "wrong username or password"),
    (("personal", "login"), 403, "lacks 'Markhöjdmodell Nedladdning'"),
])
def test_a_refused_login_downloads_nothing(server, tmp_path, monkeypatch, capsys, login, status, reason):
    monkeypatch.setenv("LANTMATERIET_USER", login[0])
    monkeypatch.setenv("LANTMATERIET_PASSWORD", login[1])
    assert run(server, tmp_path) == 1
    out = capsys.readouterr().out
    assert f"HTTP {status}" in out and reason in out and list(tmp_path.iterdir()) == []
    assert len(Fake.seen) == 1   # only the one-byte probe


def test_an_empty_answer_aborts_before_any_request(server, tmp_path, monkeypatch):
    monkeypatch.delenv("LANTMATERIET_USER")
    monkeypatch.delenv("LANTMATERIET_PASSWORD")
    monkeypatch.setattr("builtins.input", lambda prompt: "")
    monkeypatch.setattr(dtm.getpass, "getpass", lambda prompt: "")
    with pytest.raises(SystemExit, match="empty username"):
        run(server, tmp_path)
    assert Fake.seen == []


def test_a_checksum_mismatch_keeps_no_file(server, tmp_path):
    Fake.corrupt = {"m1.tif"}
    with pytest.raises(ValueError, match="catalogue lists"):
        run(server, tmp_path)
    assert {p.name for p in tmp_path.iterdir()} == {"m0.tif"}   # no m1.tif, no .part, no manifest


def test_the_login_goes_only_to_the_auth_host_and_never_across_a_redirect(server):
    with pytest.raises(ValueError, match="refusing to send the login"):
        dtm.authorized("https://elsewhere.example/hojd/data/m0.tif", "127.0.0.1", GOOD)
    request = dtm.authorized(f"{server}/redirect/m0.tif", "127.0.0.1", GOOD)
    with pytest.raises(dtm.urllib.error.HTTPError) as err:   # the redirected GET arrives without the header
        dtm.urllib.request.urlopen(request, timeout=10)
    assert err.value.code == 401
    assert Fake.seen == [("/redirect/m0.tif", GOOD), ("/hojd/data/m0.tif", None)]


def test_a_checksum_that_is_not_sha256_is_refused():
    with pytest.raises(ValueError, match="not a sha2-256 multihash"):
        dtm.expected({"href": "x", "file:size": 1, "file:checksum": "1114" + "0" * 40})
