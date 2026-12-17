#!/usr/bin/env python3
"""Download Lantmäteriet's Markhöjdmodell (1 m DTM, STAC collection dtm-cog) for a box.

Standard library only, so it runs on any machine with Python 3.9+. The STAC
search is open; the GeoTIFFs on dl1.lantmateriet.se need a Geotorget login
whose account holds "Markhöjdmodell Nedladdning" (an organisation's
systemkonto). Every file is verified against the size and sha256 the catalogue
lists, and MANIFEST.json in the output directory records what was fetched.

    python3 scripts/download_lantmateriet_dtm.py --bbox W S E N --out DIR [--list]

--bbox is WGS84 longitude/latitude. The login is read from LANTMATERIET_USER
and LANTMATERIET_PASSWORD when both are set, otherwise asked for (the password
without echo). It is sent only to --auth-host and never printed or written.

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
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

STAC_URL = "https://api.lantmateriet.se/stac-hojd/v1"
COLLECTION = "dtm-cog"
AUTH_HOST = "dl1.lantmateriet.se"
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
    if urllib.parse.urlsplit(url).hostname != auth_host:
        raise ValueError(f"refusing to send the login to {url} (only to {auth_host})")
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


def download(url: str, target: Path, size: int, sha256: str, request: urllib.request.Request) -> None:
    """Stream into target.part, verify size and sha256, then rename."""
    part = target.with_name(target.name + ".part")
    digest, written = hashlib.sha256(), 0
    with urllib.request.urlopen(request, timeout=300) as response, part.open("wb") as f:
        while block := response.read(CHUNK):
            f.write(block)
            digest.update(block)
            written += len(block)
    if written != size or digest.hexdigest() != sha256:
        part.unlink()
        raise ValueError(f"{url}: got {written} B sha256 {digest.hexdigest()}, catalogue lists {size} B {sha256}")
    part.rename(target)


def login_header() -> str:
    user, password = os.environ.get("LANTMATERIET_USER"), os.environ.get("LANTMATERIET_PASSWORD")
    if not (user and password):
        user = input("Lantmäteriet username: ").strip()
        password = getpass.getpass("Lantmäteriet password: ")
    if not (user and password):
        sys.exit("ABORT: empty username or password")
    return "Basic " + base64.b64encode(f"{user}:{password}".encode()).decode()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bbox", type=float, nargs=4, required=True, metavar=("W", "S", "E", "N"),
                        help="WGS84 longitude/latitude")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--list", action="store_true", help="list the tiles and total size; no login, no download")
    parser.add_argument("--stac-url", default=STAC_URL)
    parser.add_argument("--auth-host", default=AUTH_HOST)
    args = parser.parse_args(argv)

    items = search(args.stac_url, args.bbox)
    if not items:
        print("No dtm-cog tiles intersect the box.")
        return 1
    files = [(item, item["assets"]["data"], *expected(item["assets"]["data"])) for item in items]
    print(f"{len(files)} tiles, {sum(f[2] for f in files) / 1e9:.2f} GB: {' '.join(item['id'] for item, *_ in files)}")
    if args.list:
        return 0

    header = login_header()
    probe_url = files[0][1]["href"]
    try:   # one byte first, so a refused login fails before gigabytes are attempted
        urllib.request.urlopen(authorized(probe_url, args.auth_host, header, "0-0"), timeout=60).close()
    except urllib.error.HTTPError as err:
        reason = {401: "wrong username or password",
                  403: "the account lacks 'Markhöjdmodell Nedladdning' (use the organisation's systemkonto)"}
        print(f"GET (1 byte) {probe_url} -> HTTP {err.code}: {reason.get(err.code, 'unexpected')}. Nothing downloaded.")
        return 1

    args.out.mkdir(parents=True, exist_ok=True)
    records = []
    for item, asset, size, sha256 in files:
        target = args.out / Path(urllib.parse.urlsplit(asset["href"]).path).name
        if target.exists() and target.stat().st_size == size and sha256_of(target) == sha256:
            print(f"{target.name}: present, verified")
        else:
            print(f"{target.name}: downloading {size / 1e6:.0f} MB")
            download(asset["href"], target, size, sha256, authorized(asset["href"], args.auth_host, header))
        records.append({"item": item["id"], "file": target.name, "href": asset["href"], "size_bytes": size,
                        "sha256": sha256, "proj:code": asset.get("proj:code"), "proj:bbox": asset.get("proj:bbox")})
    manifest = {"source": f"{args.stac_url}/collections/{COLLECTION}", "licence": "CC-BY-4.0, © Lantmäteriet",
                "bbox_wgs84": args.bbox, "produced_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                "files": records}
    (args.out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{len(records)} files verified in {args.out}; MANIFEST.json written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
