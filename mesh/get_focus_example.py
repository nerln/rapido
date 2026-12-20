# SPDX-License-Identifier: MIT
"""Download the published PHerc0343 joined tifxyz used by the Focus example in FOCUS.md.

    python get_focus_example.py DEST

DEST must be a new folder whose parent already exists. The helper reads sources.json next to
this script and takes only the four records of concat_w047-w048_R5B2_z9500-11000.tifxyz
(meta.json, x.tif, y.tif, z.tif). Each URL must be the original file at the pinned commit of
Nieuwlaar/pherc343-first-letters. All four bodies are downloaded into memory and checked
against the byte count and SHA-256 in sources.json. Only when all four match does the helper
create DEST/concat_w047-w048_R5B2_z9500-11000.tifxyz and write the files with exclusive create.

Nothing else is downloaded: no code, no checkpoint and no CT. Redirects and proxy settings
from the environment are refused. Nothing is overwritten or deleted. Exit status 0 on
success, 1 on any refusal.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAME = "concat_w047-w048_R5B2_z9500-11000.tifxyz"
FILES = ("meta.json", "x.tif", "y.tif", "z.tif")
LOCAL_PREFIX = f"raw/343/{NAME}/"
URL_PREFIX = ("https://raw.githubusercontent.com/Nieuwlaar/pherc343-first-letters/"
              f"e8370f1f88a211166056df62ea6fcfffe4a1063e/outputs/{NAME}/")
FIELDS = {"path", "url", "sha256", "bytes"}
MAX_BYTES = 1 << 20
MAX_SOURCES = 1 << 20
TIMEOUT = 60
_SHA256 = re.compile("[0-9a-f]{64}")


class Refused(Exception):
    """A pin, download or filesystem check failed. Nothing was written."""


def pinned(sources):
    """Return [(name, url, size, sha256)] for the four files, in FILES order."""
    raw = Path(sources).read_bytes()
    if len(raw) > MAX_SOURCES:
        raise Refused("sources.json is too large")
    try:
        rows = json.loads(raw)
    except ValueError as exc:
        raise Refused("sources.json is not valid JSON") from exc
    if type(rows) is not list:
        raise Refused("sources.json must be a list of records")
    found = {}
    for row in rows:
        if type(row) is not dict or not str(row.get("path", "")).startswith(LOCAL_PREFIX):
            continue
        name = row["path"][len(LOCAL_PREFIX):]
        if name not in FILES or name in found:
            raise Refused(f"unexpected or duplicate record {row['path']!r}")
        if set(row) != FIELDS or row["url"] != URL_PREFIX + name:
            raise Refused(f"record for {name} is not the pinned original URL")
        size, digest = row["bytes"], row["sha256"]
        if type(size) is not int or not 0 < size <= MAX_BYTES:
            raise Refused(f"invalid byte count for {name}")
        if type(digest) is not str or not _SHA256.fullmatch(digest):
            raise Refused(f"invalid SHA-256 for {name}")
        found[name] = (name, row["url"], size, digest)
    if set(found) != set(FILES):
        raise Refused(f"sources.json lacks records for {sorted(set(FILES) - set(found))}")
    return [found[name] for name in FILES]


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None  # urllib then raises HTTPError for the 3xx response


def http_get(url, size):
    """Return at most size + 1 bytes of an HTTP 200 identity response."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect)
    request = urllib.request.Request(url, headers={"Accept-Encoding": "identity",
                                                   "User-Agent": "get_focus_example"})
    try:
        with opener.open(request, timeout=TIMEOUT) as res:
            if res.status != 200:
                raise Refused(f"HTTP {res.status} for {url}")
            if res.headers.get("Content-Encoding", "identity").lower() != "identity":
                raise Refused(f"encoded response refused for {url}")
            return res.read(size + 1)
    except (urllib.error.URLError, TimeoutError) as exc:
        raise Refused(f"download failed for {url}: {exc}") from exc


def get(dest, sources=HERE / "sources.json", fetch=None):
    """Verify all four files in memory, then write them under a new DEST. Return the tifxyz folder."""
    fetch = fetch or http_get
    dest = Path(dest)
    if os.path.lexists(dest):
        raise Refused(f"{dest} already exists; choose a new folder")
    if not dest.parent.is_dir():
        raise Refused(f"the parent of {dest} must be an existing folder")
    bodies = {}
    for name, url, size, digest in pinned(sources):
        body = bytes(fetch(url, size))
        if len(body) != size:
            raise Refused(f"{name}: got {len(body)} bytes, pinned {size}")
        if hashlib.sha256(body).hexdigest() != digest:
            raise Refused(f"{name}: SHA-256 does not match sources.json")
        bodies[name] = body
    folder = dest / NAME
    try:
        dest.mkdir()
        folder.mkdir()
        for name in FILES:
            with (folder / name).open("xb") as file:
                file.write(bodies[name])
    except FileExistsError as exc:
        raise Refused(f"refusing to overwrite {exc.filename}") from exc
    return folder


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("dest", type=Path, help="new folder to create")
    args = parser.parse_args(argv)
    try:
        folder = get(args.dest)
    except (Refused, OSError) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 1
    print(folder)
    return 0


if __name__ == "__main__":
    sys.exit(main())
