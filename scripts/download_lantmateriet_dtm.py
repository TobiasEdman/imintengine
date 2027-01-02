#!/usr/bin/env python3
"""Download Lantmäteriet's Markhöjdmodell (1 m DTM, STAC collection dtm-cog) for a box.

Standard library only, so it runs on any machine with Python 3.9+. The STAC
search is open; the GeoTIFFs on dl1.lantmateriet.se need a Geotorget login
whose account holds "Markhöjdmodell Nedladdning" (an organisation's
systemkonto). Every file is verified against the size and sha256 the catalogue
lists, and MANIFEST.json in the output directory records what was fetched.

    python3 scripts/download_lantmateriet_dtm.py --bbox W S E N --out DIR [--env-file FILE]
    python3 scripts/download_lantmateriet_dtm.py --bbox W S E N --list

--bbox is WGS84 longitude/latitude. The login is read from LANTMATERIET_USER
and LANTMATERIET_PASSWORD in the environment, else from --env-file (the file
scripts/set_lantmateriet_login.sh writes), else asked for (the password
without echo). It is asked for only when a file must be fetched, is sent only
over https to --auth-host, and is never printed or written.

Status 2026-12-17: not usable for us yet. A personal Geotorget login gets
HTTP 403, and we have no systemkonto with the right. Until we do, order the
same DTM from SLU GET (maps.slu.se/get, dataset hojddata1m), the route used
on 2026-12-17. --list works without a login.
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import getpass
import hashlib
import json
import os
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

STAC_URL = "https://api.lantmateriet.se/stac-hojd/v1"
COLLECTION = "dtm-cog"
AUTH_HOST = "dl1.lantmateriet.se"
LOGIN_KEYS = ("LANTMATERIET_USER", "LANTMATERIET_PASSWORD")
LOOPBACK = {"127.0.0.1", "::1", "localhost"}   # plain http allowed only here (tests)
SHA256_MULTIHASH = "1220"   # multihash prefix: sha2-256, 32 bytes
CHUNK = 1 << 20


def search(stac_url: str, bbox: list[float]) -> list[dict]:
    """All dtm-cog items intersecting bbox, following the API's next links."""
    request = urllib.request.Request(
        f"{stac_url}/search", json.dumps({"collections": [COLLECTION], "bbox": bbox, "limit": 100}).encode(),
        {"Content-Type": "application/json"})
    items: list[dict] = []
    while request is not None:
        with urllib.request.urlopen(request, timeout=120) as response:
            page = json.load(response)
        items += page["features"]
        nxt = next((link for link in page.get("links", []) if link.get("rel") == "next"), None)
        request = None if nxt is None else urllib.request.Request(
            nxt["href"], json.dumps(nxt["body"]).encode() if "body" in nxt else None,
            {"Content-Type": "application/json"}, method=nxt.get("method", "GET"))
    return sorted(items, key=lambda item: item["id"])


def expected(asset: dict) -> tuple[int, str]:
    """(size in bytes, sha256 hex) that the catalogue lists for an asset."""
    checksum = asset["file:checksum"]
    if not checksum.startswith(SHA256_MULTIHASH):
        raise ValueError(f"{asset['href']}: checksum {checksum[:8]}… is not a sha2-256 multihash")
    return int(asset["file:size"]), checksum[len(SHA256_MULTIHASH):]


def authorized(url: str, auth_host: str, header: str, byte_range: str | None = None) -> urllib.request.Request:
    parts = urllib.parse.urlsplit(url)
    if parts.hostname != auth_host or (parts.scheme != "https" and auth_host not in LOOPBACK):
        raise ValueError(f"refusing to send the login to {url} (only https to {auth_host})")
    request = urllib.request.Request(url)
    request.add_unredirected_header("Authorization", header)   # never forwarded on a redirect
    if byte_range:
        request.add_header("Range", f"bytes={byte_range}")
    return request


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(CHUNK):
            digest.update(block)
    return digest.hexdigest()


def download(request: urllib.request.Request, target: Path, size: int, sha256: str) -> None:
    """Stream into target.part, verify size and sha256, then rename; no .part survives a failure."""
    part = target.with_name(target.name + ".part")
    try:
        digest, written = hashlib.sha256(), 0
        with urllib.request.urlopen(request, timeout=300) as response, part.open("wb") as f:
            while block := response.read(CHUNK):
                f.write(block)
                digest.update(block)
                written += len(block)
        if written != size or digest.hexdigest() != sha256:
            raise ValueError(f"{request.full_url}: got {written} B sha256 {digest.hexdigest()}, "
                             f"catalogue lists {size} B {sha256}")
        part.rename(target)
    except BaseException:
        part.unlink(missing_ok=True)
        raise


def read_env_file(path: Path) -> dict[str, str]:
    """The login keys from a KEY=VALUE file, read literally: one layer of matching quotes removed, no
    escapes, no `export` or inline comments (as scripts/set_lantmateriet_login.sh writes it)."""
    found = {}
    for line in path.read_text().splitlines():
        key, sep, value = line.strip().partition("=")
        value = value.strip()
        if sep and key.strip() in LOGIN_KEYS:
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
                value = value[1:-1]
            found[key.strip()] = value
    return found


def login_header(env_file: Path | None) -> str:
    login = {key: os.environ.get(key, "") for key in LOGIN_KEYS}
    if not all(login.values()) and env_file is not None:
        login = {key: read_env_file(env_file).get(key, "") for key in LOGIN_KEYS}
    user, password = login.values()
    if not (user and password):
        user = input("Lantmäteriet username: ").strip()
        password = getpass.getpass("Lantmäteriet password: ")
    if not (user and password):
        sys.exit("ABORT: empty username or password")
    return "Basic " + base64.b64encode(f"{user}:{password}".encode()).decode()


def git_sha() -> str | None:
    """HEAD of the checkout the script runs from, or None outside a git checkout."""
    try:
        out = subprocess.run(["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"],
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bbox", type=float, nargs=4, required=True, metavar=("W", "S", "E", "N"),
                        help="WGS84 longitude/latitude")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--list", action="store_true", help="list the tiles and total size; no login, no download")
    parser.add_argument("--env-file", type=Path, help="read the login from this KEY=VALUE file")
    parser.add_argument("--stac-url", default=STAC_URL)
    parser.add_argument("--auth-host", default=AUTH_HOST)
    args = parser.parse_args(argv)
    if args.out is None and not args.list:
        parser.error("--out is required unless --list")

    items = search(args.stac_url, args.bbox)
    if not items:
        print("No dtm-cog tiles intersect the box.")
        return 1
    files = []
    for item in items:
        asset = item["assets"]["data"]
        name = Path(urllib.parse.urlsplit(asset["href"]).path).name
        files.append((item, asset, name, *expected(asset)))
    shared = sorted(name for name, n in Counter(f[2] for f in files).items() if n > 1)
    if shared:
        raise ValueError(f"tiles share a file name: {shared}")
    print(f"{len(files)} tiles, {sum(f[3] for f in files) / 1e9:.2f} GB: {' '.join(item['id'] for item, *_ in files)}")
    if args.list:
        return 0

    args.out.mkdir(parents=True, exist_ok=True)
    present = {name for _, _, name, size, sha256 in files
               if (args.out / name).is_file() and (args.out / name).stat().st_size == size
               and sha256_of(args.out / name) == sha256}
    missing = [f for f in files if f[2] not in present]
    if missing:
        header = login_header(args.env_file)
        probe_url = missing[0][1]["href"]
        try:   # one byte first, so a refused login fails before gigabytes are attempted
            urllib.request.urlopen(authorized(probe_url, args.auth_host, header, "0-0"), timeout=60).close()
        except urllib.error.HTTPError as err:
            reason = {401: "wrong username or password",
                      403: "the account lacks 'Markhöjdmodell Nedladdning' (use the organisation's systemkonto)"}
            print(f"GET (1 byte) {probe_url} -> HTTP {err.code}: {reason.get(err.code, 'unexpected')}. "
                  "Nothing downloaded.")
            return 1
        for _, asset, name, size, sha256 in missing:
            print(f"{name}: downloading {size / 1e6:.0f} MB")
            download(authorized(asset["href"], args.auth_host, header), args.out / name, size, sha256)
    for name in sorted(present):
        print(f"{name}: present, verified")

    records = [{"item": item["id"], "file": name, "href": asset["href"], "size_bytes": size, "sha256": sha256,
                "proj:code": asset.get("proj:code"), "proj:bbox": asset.get("proj:bbox")}
               for item, asset, name, size, sha256 in files]
    manifest = {"source": f"{args.stac_url}/collections/{COLLECTION}", "licence": "CC-BY-4.0, © Lantmäteriet",
                "bbox_wgs84": args.bbox, "git_sha": git_sha(), "argv": sys.argv[1:] if argv is None else argv,
                "produced_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "files": records}
    (args.out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{len(records)} files verified in {args.out}; MANIFEST.json written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
