"""Fetch public Zarr level-0 files listed in manifests/{name}.json.

Usage (from repo root): python -m rapido.fetch DATA_DIR [--only NAME] [--verify-only]

Manifest: {"files": {".zarray": sha256, "0/0/0": sha256, ...}} (keys relative to <key>/0/).
Chunks absent from the manifest are implicit fill, so any other local file under 0/ is an error.
Existing files are verified, never overwritten or deleted. Stdlib only, no credentials.
"""
import argparse
import concurrent.futures as cf
import hashlib
import http.client
import json
import os
import re
import sys
import time
import uuid
import urllib.error
import urllib.parse
import urllib.request

BASE = "https://vesuvius-challenge-open-data.s3.amazonaws.com/"
PROTOCOL = "protocol-rapido.json"
MANIFESTS = "manifests"
MAX_BYTES = 2 * 1024 * 1024
TIMEOUT = 30
RETRIES = 4
THREADS = 5
BACKOFF = 1.0
ZGROUP = {"zarr_format": 2}
_SAFE = re.compile(r"^[A-Za-z0-9._-]+$")
_SHA = re.compile(r"^[0-9a-f]{64}$")


class FetchError(Exception):
    pass


class _Transient(Exception):
    pass


class _HttpsOnly(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urllib.parse.urlsplit(newurl).scheme != "https":
            raise FetchError(f"redirect to non-HTTPS URL refused: {newurl}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_OPENER = urllib.request.build_opener(_HttpsOnly)


def _open(url, timeout):
    """Network entry point (patched in tests)."""
    req = urllib.request.Request(url, headers={"User-Agent": "rapido-fetch"})
    return _OPENER.open(req, timeout=timeout)


def safe_parts(rel, what="path"):
    parts = rel.split("/")
    if not rel or not all(_SAFE.fullmatch(p) and p not in (".", "..") for p in parts):
        raise FetchError(f"unsafe {what}: {rel!r}")
    return parts


def load_manifest(path):
    with open(path, encoding="utf-8") as f:
        files = json.load(f).get("files")
    if not isinstance(files, dict) or not files:
        raise FetchError(f"{path}: 'files' must be a non-empty mapping")
    for k, h in files.items():
        safe_parts(k, "manifest key")
        if not isinstance(h, str) or not _SHA.fullmatch(h):
            raise FetchError(f"{path}: bad sha256 for {k!r}")
    keys = set(files)
    for k in keys:
        parts = k.split("/")
        for i in range(1, len(parts)):
            if "/".join(parts[:i]) in keys:
                raise FetchError(f"{path}: {k!r} nested under file entry")
    return files


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def scan_level0(level0, files):
    """Return set of existing manifest keys; fail on unexpected entries or symlinks."""
    found = set()
    if not os.path.lexists(level0):
        return found
    if os.path.islink(level0) or not os.path.isdir(level0):
        raise FetchError(f"{level0} is not a plain directory")

    def walk(d, prefix):
        with os.scandir(d) as it:
            for e in sorted(it, key=lambda e: e.name):
                rel = prefix + e.name
                if e.is_symlink():
                    raise FetchError(f"symlink under 0: {rel}")
                if e.is_dir(follow_symlinks=False):
                    walk(e.path, rel + "/")
                elif e.is_file(follow_symlinks=False):
                    if rel not in files:
                        raise FetchError(f"unexpected local file under 0: {rel}")
                    found.add(rel)
                else:
                    raise FetchError(f"unexpected entry under 0: {rel}")

    walk(level0, "")
    return found


def check_zgroup(zarr_dir, create):
    p = os.path.join(zarr_dir, ".zgroup")
    if os.path.lexists(p):
        if os.path.islink(p):
            raise FetchError(f"{p} is a symlink")
        try:
            with open(p, encoding="utf-8") as f:
                ok = json.load(f) == ZGROUP
        except (OSError, ValueError):
            ok = False
        if not ok:
            raise FetchError(f"{p} exists with unexpected content")
    elif create:
        with open(p, "x", encoding="utf-8") as f:
            json.dump(ZGROUP, f)
    else:
        raise FetchError(f"missing {p}")


def download(url, expected, max_bytes=MAX_BYTES, timeout=TIMEOUT):
    """One attempt; returns verified bytes. Transient problems raise _Transient."""
    try:
        resp = _open(url, timeout)
        try:
            if not resp.geturl().startswith("https://"):
                raise FetchError(f"non-HTTPS final URL: {resp.geturl()}")
            cl = resp.headers.get("Content-Length")
            if cl is not None and int(cl) > max_bytes:
                raise FetchError(f"{url}: Content-Length {cl} exceeds limit")
            buf = bytearray()
            while True:
                b = resp.read(1 << 20)
                if not b:
                    break
                buf += b
                if len(buf) > max_bytes:
                    raise FetchError(f"{url}: download exceeds {max_bytes} bytes")
            if cl is not None and len(buf) != int(cl):
                raise _Transient("short read")
        finally:
            resp.close()
    except urllib.error.HTTPError as e:
        if e.code in (408, 429) or e.code >= 500:
            raise _Transient(f"HTTP {e.code}")
        raise FetchError(f"{url}: HTTP {e.code}")
    except (urllib.error.URLError, OSError, http.client.HTTPException) as e:
        raise _Transient(str(e))
    if hashlib.sha256(buf).hexdigest() != expected:
        raise FetchError(f"{url}: checksum mismatch")
    return bytes(buf)


def fetch_one(base_url, level0, rel, expected, max_bytes, timeout, retries, backoff):
    dest = os.path.join(level0, *rel.split("/"))
    if os.path.lexists(dest):
        if os.path.islink(dest) or sha256_file(dest) != expected:
            raise FetchError(f"existing file fails verification (not overwritten): {dest}")
        return "ok"
    url = base_url + urllib.parse.quote(rel, safe="/")
    for attempt in range(retries + 1):
        try:
            data = download(url, expected, max_bytes, timeout)
            break
        except _Transient as e:
            if attempt == retries:
                raise FetchError(f"{url}: giving up after {retries + 1} attempts: {e}")
            time.sleep(backoff * 2 ** attempt)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    # temp file lives outside 0/, so a crash never leaves a partial chunk under 0/
    tmp = os.path.join(os.path.dirname(level0), ".tmp-" + uuid.uuid4().hex)
    with open(tmp, "xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    try:
        try:
            os.link(tmp, dest)  # fails if dest appeared meanwhile: no overwrite
        except FileExistsError:
            raise FetchError(f"{dest} appeared during fetch; not overwritten")
        except OSError as e:
            raise FetchError("fetch needs a filesystem with hard links, e.g. APFS") from e
    finally:
        os.unlink(tmp)
    return "fetched"


def process(surface, manifest_path, data_dir, verify_only, max_bytes=MAX_BYTES,
            timeout=TIMEOUT, retries=RETRIES, backoff=BACKOFF, threads=THREADS):
    name = surface["name"]
    if len(safe_parts(name, "surface name")) != 1:
        raise FetchError("invalid surface name")
    key = surface["key"]
    safe_parts(key, "surface key")
    for p in key.split("/"):
        if p in ("", ".", ".."):
            raise FetchError(f"unsafe surface key: {key!r}")
    files = load_manifest(manifest_path)
    zarr_dir = os.path.join(data_dir, name + ".zarr")
    level0 = os.path.join(zarr_dir, "0")
    if not verify_only:
        os.makedirs(zarr_dir, exist_ok=True)
    elif not os.path.isdir(zarr_dir):
        raise FetchError(f"missing {zarr_dir}")
    if os.path.islink(zarr_dir):
        raise FetchError(f"{zarr_dir} is a symlink")
    check_zgroup(zarr_dir, create=not verify_only)
    present = scan_level0(level0, files)
    todo = sorted(set(files) - present)
    for rel in sorted(present):
        if sha256_file(os.path.join(level0, *rel.split("/"))) != files[rel]:
            raise FetchError(f"checksum mismatch for existing {name}/0/{rel}")
    if verify_only:
        if todo:
            raise FetchError(f"{name}: {len(todo)} manifest files missing, e.g. {todo[0]}")
        return len(present), 0
    base_url = BASE + urllib.parse.quote(key, safe="/") + "/0/"
    os.makedirs(level0, exist_ok=True)
    with cf.ThreadPoolExecutor(max_workers=min(THREADS, threads)) as ex:
        futs = [ex.submit(fetch_one, base_url, level0, r, files[r], max_bytes,
                          timeout, retries, backoff) for r in todo]
        try:
            for i, f in enumerate(cf.as_completed(futs), 1):
                f.result()
                if i % 100 == 0:
                    print(f"{name}: downloaded {i}/{len(todo)}", flush=True)
        finally:
            for future in futs:
                future.cancel()
    return len(present), len(todo)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m rapido.fetch", description=__doc__.splitlines()[0])
    ap.add_argument("data_dir")
    ap.add_argument("--edits", action="store_true", help="Fetch the two refresh experiment surfaces")
    ap.add_argument("--only", metavar="NAME")
    ap.add_argument("--verify-only", action="store_true", help="offline check of local files")
    a = ap.parse_args(argv)
    try:
        with open("protocol-refresh.json" if a.edits else PROTOCOL, encoding="utf-8") as f:
            surfaces = json.load(f)["surfaces"]
        if a.only:
            surfaces = [s for s in surfaces if s["name"] == a.only]
            if not surfaces:
                raise FetchError(f"unknown surface {a.only!r}")
        for s in surfaces:
            safe_parts(s["name"], "surface name")
            kept, got = process(s, os.path.join(MANIFESTS, s["name"] + ".json"),
                                a.data_dir, a.verify_only)
            print(f"{s['name']}: verified {kept}, fetched {got}")
    except (FetchError, OSError, ValueError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
