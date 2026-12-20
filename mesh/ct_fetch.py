"""Fetch only the requested 128³ uint8 chunks. Run: python ct_fetch.py R 306|343."""
import argparse
import fcntl
import hashlib
import json
import re
import threading
import time
import uuid
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlsplit

import requests

SIZE = 128 ** 3
HOST = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
SCANS = {"306": "PHerc0306B/volumes/20250521133212", "343": "PHerc0343/volumes/20250521140437"}
COORD = r"(?:0|[1-9][0-9]{0,3})"
LOCAL = threading.local()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def plan(root, key):
    name = f"ct/{key}/.zarray"
    src, = (r for r in json.loads((root / "sources.json").read_bytes()) if r["path"] == name)
    raw = (root / name).read_bytes()
    check(len(raw) == src["bytes"] and hashlib.sha256(raw).hexdigest() == src["sha256"], name)
    base = src["url"].removesuffix(".zarray")
    check(base + ".zarray" == src["url"] and
          base == HOST + SCANS[key] + "-8.640um-1.2m-116keV-masked.zarr/0/", "unexpected CT URL")
    meta = json.loads(raw)
    shape = meta.pop("shape")
    check(len(shape) == 3 and all(type(n) is int and n > 0 for n in shape), "invalid shape")
    check(meta == dict(chunks=[128]*3, dtype="|u1", order="C", fill_value=0, compressor=None,
                       filters=None, dimension_separator="/", zarr_format=2), "unsupported Zarr format")
    paths = json.loads((root / f"{key}-keys.json").read_bytes())
    check(type(paths) is list and paths, "expected a nonempty chunk list")
    for path in paths:
        check(type(path) is str and re.fullmatch("/".join([COORD]*3), path), "invalid chunk key")
        check(all(int(c)*128 < n for c,n in zip(path.split("/"), shape)), f"out of range {path}")
    check(len(set(paths)) == len(paths), "duplicate chunk key")
    return base, sorted(paths)


def request(url):
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
        LOCAL.session.trust_env = False
    with LOCAL.session.get(url, stream=True, allow_redirects=False, timeout=(12, 45),
                           headers={"Accept-Encoding": "identity"}) as res:
        if res.status_code in (408, 429, 500, 502, 503, 504):
            raise requests.ConnectionError(f"transient HTTP {res.status_code}")
        if res.status_code == 404:
            doc = ET.fromstring(res.raw.read(16385))
            check(doc.tag == "Error" and doc.findtext("Code") == "NoSuchKey" and
                  doc.findtext("Key") == urlsplit(url).path[1:], f"unverified missing key {url}")
            return bytes(SIZE), None
        check(res.status_code == 200, f"HTTP {res.status_code} for {url}")
        check(res.headers.get("Content-Length") == str(SIZE) and
              res.headers.get("Content-Encoding","identity") == "identity", f"wrong headers {url}")
        data = bytearray()
        for block in res.iter_content(131072):
            check(len(data) + len(block) <= SIZE, f"oversize chunk {url}")
            data.extend(block)
        etag = res.headers.get("ETag", "").strip('"').lower()
        check(len(data) == SIZE, f"short chunk {url}")
        if re.fullmatch("[0-9a-f]{32}", etag):
            check(hashlib.md5(data, usedforsecurity=False).hexdigest() == etag, f"bad ETag {url}")
        return data, etag


def download(url):
    for attempt in range(5):
        try:
            return request(url)
        except (requests.RequestException, OSError) as exc:
            if attempt == 4:
                raise RuntimeError(f"CT request failed {url}") from exc
            time.sleep(2**attempt)


def run(root, key):
    base, keys = plan(root, key)
    stage = root / f"{key}-ct-receipts"
    check(stage.resolve() == stage, "symlink in staging path")
    stage.mkdir(exist_ok=True)

    def save(path, data):
        if path.exists():
            check(path.read_bytes() == data, f"existing file differs, preserved {path}")
            return
        part = stage / f"{uuid.uuid4().hex}.part"
        with part.open("xb") as f:
            f.write(data)
        part.rename(path)

    def encode(obj):
        return (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode()

    def fetch(k):
        dest, receipt = root / "ct" / key / k, stage / (k.replace("/", "-") + ".json")
        check(dest.resolve() == dest and receipt.resolve() == receipt, f"symlink at {k}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        url = base + k
        identity = dict(path=str(dest.relative_to(root)), url=url, bytes=SIZE)
        old = json.loads(receipt.read_bytes()) if receipt.exists() else None
        if old is not None and dest.exists():
            check(all(old[b] == v for b,v in identity.items()) and dest.stat().st_size == SIZE
                  and hashlib.sha256(dest.read_bytes()).hexdigest() == old["sha256"],
                  f"failed resume check, preserved {k}")
            return old
        data, etag = download(url)
        row = dict(identity, sha256=hashlib.sha256(data).hexdigest(), etag=etag, zero_fill=etag is None)
        check(old is None or old == row, f"source changed {k}")
        save(dest, data)
        save(receipt, encode(row))
        return row

    print(f"stage {key} fetch {len(keys)}", flush=True)
    rows = []
    with ThreadPoolExecutor(max_workers=14) as pool:
        jobs = [pool.submit(fetch,k) for k in keys]
        try:
            for done in as_completed(jobs):
                rows.append(done.result())
                if len(rows) % 100 == 0:
                    print(f"stage {key} verified {len(rows)}/{len(keys)}", flush=True)
        except BaseException:
            for job in jobs:
                job.cancel()
            raise
    rows.sort(key=lambda r:r["path"])
    save(root / f"{key}-ct.json", encode(rows))
    print(f"stage {key} complete {len(rows)} zero_fill {sum(r['zero_fill'] for r in rows)}", flush=True)


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("root", type=Path)
    arg.add_argument("key", choices=SCANS)
    a = arg.parse_args()
    with (a.root / "ct" / a.key / ".zarray").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(a.root.resolve(), a.key)
