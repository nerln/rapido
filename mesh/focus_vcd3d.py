"""CT provider for mesh/focus.py that reads the compressed .vcd3d.zarr scans of the public bucket.

    source = PublicVcd3d(url, cache)      # https://.../<sample>/volumes/<scan>.vcd3d.zarr/0
    source.shape                          # (z, y, x)
    source(["z/y/x", ...], cubes)         # {key: read-only flat uint8[128**3]}
    source.weigh(cubes)                   # compressed bytes behind those cubes, from the indexes
    source.report()                       # JSON-friendly provenance and counters, as in focus_ct

These arrays are zarr v3: shards of 1024^3 voxels holding cubes of 64^3, each compressed without loss
with vc-delta3d (quant 1). A ranged request reads the index of a shard, others read only the cubes
asked for. `cubes` are "z/y/x" keys on the 64 grid, from layout.chunk_keys(..., size=64): every voxel
the renderer can touch. The rest of a block stays 0 and is never read. Without `cubes` the eight cubes
of every block are fetched.

The index is checked against its CRC-32C. Cube requests carry If-Match, so all of them come from the
version of the shard whose index was read. A cube that the index marks as empty is 0 by the format's
own definition. A missing shard is refused, never filled. Cache files are created exclusively and never
overwritten or deleted. Nothing to compile: requests, numpy and the official vc-delta3d wheels.
"""
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

from focus_ct import (ATTEMPTS, CHUNK, DEADLINE, KEY_RE, RETRY_DELAY, SIZE, TIMEOUT, TRANSIENT, Changed,
                      Transient, canon, check, encode, fetch, make_session, put, read_file, sha256,
                      strict_json, walk)

SHARD, CUBE = 1024, 64
SIDE = SHARD // CUBE                  # cubes per shard axis
CUBE_SIZE = CUBE ** 3
INDEX = SIDE ** 3 * 16 + 4            # (offset, length) pairs as little-endian u64, then a CRC-32C
EMPTY = 2 ** 64 - 1
MAX_CUBE = 2 * CUBE_SIZE              # a compressed cube larger than this is refused
GAP, SPAN = 1 << 15, 1 << 22          # join cube requests closer than GAP, up to SPAN bytes
WORKERS = 8
MAX_META = 1 << 16
URL_RE = re.compile(r"https://vesuvius-challenge-open-data\.s3\.us-east-1\.amazonaws\.com/"
                    r"[0-9A-Za-z]+/volumes/[0-9A-Za-z][0-9A-Za-z._-]*\.vcd3d\.zarr/0/?")


def crc32c(data):
    crc = 0xFFFFFFFF
    for byte in data:
        crc = _TABLE[(crc ^ byte) & 0xFF] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFF


def _table():
    out = []
    for n in range(256):
        for _ in range(8):
            n = (n >> 1) ^ (0x82F63B78 if n & 1 else 0)
        out.append(n)
    return tuple(out)


_TABLE = _table()


def parse_zarr_json(raw):
    """Return the shape of a supported array, else raise ValueError."""
    check(len(raw) <= MAX_META, "zarr.json too large")
    m = strict_json(raw)
    check(type(m) is dict, "zarr.json is not an object")
    shape = m.get("shape")
    check(type(shape) is list and len(shape) == 3 and all(type(n) is int and n > 0 for n in shape),
          "shape is not three positive integers")
    codecs = m.get("codecs")
    check(type(codecs) is list and len(codecs) == 1 and type(codecs[0]) is dict, "unsupported codecs")
    inner = codecs[0].get("configuration", {}).get("codecs")
    check(type(inner) is list and len(inner) == 2 and canon(inner[0]).startswith('{"name":"bytes"')
          and type(inner[1]) is dict and inner[1].get("name") == "vc-delta3d"
          and inner[1].get("configuration", {}).get("quant") == 1, "cubes are not lossless vc-delta3d")
    want = dict(zarr_format=3, node_type="array", data_type="uint8", fill_value=0,
                chunk_grid=dict(name="regular", configuration=dict(chunk_shape=[SHARD] * 3)),
                chunk_key_encoding=dict(name="default", configuration=dict(separator="/")))
    check(canon({k: m.get(k) for k in want}) == canon(want), "unsupported zarr v3 layout")
    outer = dict(codecs[0].get("configuration", {}), codecs=None)
    check(codecs[0].get("name") == "sharding_indexed" and canon(outer) == canon(dict(
        chunk_shape=[CUBE] * 3, codecs=None, index_location="end",
        index_codecs=[dict(name="bytes", configuration=dict(endian="little")), dict(name="crc32c")])),
        "unsupported shard layout")
    return tuple(shape)


def parse_index(raw, total):
    """Validated [16,16,16,2] array of (offset, length); empty cubes hold EMPTY twice."""
    check(len(raw) == INDEX, "shard index has the wrong size")
    check(crc32c(raw[:-4]) == int.from_bytes(raw[-4:], "little"), "shard index fails its CRC-32C")
    index = np.frombuffer(raw[:-4], "<u8").reshape(SIDE, SIDE, SIDE, 2)
    offset, length = index[..., 0], index[..., 1]
    empty = (offset == EMPTY) & (length == EMPTY)
    good = (length > 0) & (length <= MAX_CUBE) & (offset <= total - INDEX) & (length <= total - INDEX - np.minimum(offset, total - INDEX))
    check((empty | good).all(), "shard index points outside the shard")
    return index


def decode(blob):
    import vc_delta3d
    raw = vc_delta3d.decompress(bytes(blob), CUBE_SIZE)
    check(len(raw) == CUBE_SIZE, "decoded cube size mismatch")
    return bytes(raw)


def ranged(session, url, header, limit, etag=None):
    """One 206 response as (bytes, first byte, total size, etag)."""
    headers = {"Accept-Encoding": "identity", "Range": header}
    if etag is not None:
        headers["If-Match"] = etag
    end = time.monotonic() + DEADLINE
    with session.get(url, stream=True, allow_redirects=False, timeout=TIMEOUT, headers=headers) as res:
        if res.status_code in TRANSIENT:
            raise Transient(f"HTTP {res.status_code} for {url}")
        if res.status_code == 412:
            raise Changed(f"{url} changed during the session")
        check(res.status_code == 206, f"HTTP {res.status_code} for a range of {url}")
        m = re.fullmatch(r"bytes ([0-9]+)-([0-9]+)/([0-9]+)", res.headers.get("Content-Range", ""))
        check(m is not None, f"bad Content-Range for {url}")
        first, last, total = map(int, m.groups())
        check(0 <= last - first < limit and last < total, f"unexpected range for {url}")
        tag = res.headers.get("ETag", "")
        check(re.fullmatch(r'"[0-9a-f]{32}(-[0-9]+)?"', tag) and etag in (None, tag), f"unexpected ETag for {url}")
        data = bytearray()
        for block in res.iter_content(1 << 16):
            data += block
            if time.monotonic() > end:
                raise Transient(f"body deadline exceeded for {url}")
    if len(data) != last - first + 1:
        raise Transient(f"short body for {url}")
    return bytes(data), first, total, tag


def retry(call, *args):
    failures = (Transient, requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError)
    for attempt in range(ATTEMPTS):
        try:
            return call(*args)
        except failures as exc:
            if attempt == ATTEMPTS - 1:
                raise RuntimeError(f"giving up after {ATTEMPTS} attempts: {args[1]}") from exc
            time.sleep(RETRY_DELAY * 2 ** attempt)


class PublicVcd3d:
    """Public level-0 .vcd3d.zarr array with a checked, append-only private cache."""

    cube = CUBE

    def __init__(self, url, cache):
        check(type(url) is str and URL_RE.fullmatch(url) is not None, "PublicVcd3d accepts only "
              "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/<sample>/volumes/<scan>.vcd3d.zarr/0")
        self.url = url[:-1] if url.endswith("/") else url
        self._tls, self._lock = threading.local(), threading.Lock()
        meta = fetch(self._session(), self.url + "/zarr.json", MAX_META)
        self.shape = parse_zarr_json(meta)
        self._grid = tuple(-(-n // CUBE) for n in self.shape)
        self._meta_sha = sha256(meta)
        base = os.path.realpath(os.fspath(cache))
        os.makedirs(base, 0o700, exist_ok=True)
        self._dir = walk(base, [sha256(f"{self.url}\n{self._meta_sha}".encode())[:32]], create=True)
        put(os.path.join(self._dir, "zarr.json"), meta)
        self._shards, self._content, self._network, self._requests = {}, {}, 0, 0

    def __call__(self, keys, cubes=None):
        check(isinstance(keys, (list, tuple)), "keys must be a list of 'z/y/x' strings")
        blocks = {k: self._parse(k, CHUNK // CUBE) for k in dict.fromkeys(keys)}
        inside = {(2 * z + a, 2 * y + b, 2 * x + c): (k, a, b, c) for k, (z, y, x) in blocks.items()
                  for a in (0, 1) for b in (0, 1) for c in (0, 1)}
        if cubes is None:
            wanted = [c for c in inside if all(n < g for n, g in zip(c, self._grid))]
        else:
            wanted = [self._parse(c, 1) for c in dict.fromkeys(cubes)]
            check(all(c in inside for c in wanted), "a cube lies outside the requested blocks")
        out = {k: np.zeros((CHUNK,) * 3, np.uint8) for k in blocks}
        for c, raw in self._read(sorted(wanted)):
            k, a, b, d = inside[c]
            out[k][a * CUBE:(a + 1) * CUBE, b * CUBE:(b + 1) * CUBE, d * CUBE:(d + 1) * CUBE] = raw
        for a in out.values():
            a.flags.writeable = False
        return {k: a.reshape(SIZE) for k, a in out.items()}

    def weigh(self, cubes):
        """Compressed bytes of these cubes. Reads shard indexes only."""
        cubes = sorted({self._parse(c, 1) for c in cubes})
        self._open({tuple(n // SIDE for n in c) for c in cubes})
        return sum(self._entry(c)[1] for c in cubes)

    def report(self):
        with self._lock:
            content = dict(sorted(self._content.items()))
            return dict(chunks=len(content), raw_bytes=len(content) * CUBE_SIZE, network_bytes=self._network,
                        requests=self._requests, metadata_sha256=self._meta_sha, shape=list(self.shape),
                        compressor="vc-delta3d", cube=CUBE, content=content, url=self.url)

    def _session(self):
        if getattr(self._tls, "session", None) is None:
            self._tls.session = make_session()
        return self._tls.session

    def _parse(self, key, step):
        m = KEY_RE.fullmatch(key) if type(key) is str else None
        check(m is not None and all(int(n) * step < g for n, g in zip(m.groups(), self._grid)),
              f"invalid or out-of-range key {key!r}")
        return tuple(map(int, m.groups()))

    def _count(self, n):
        with self._lock:
            self._network += n
            self._requests += 1

    def _path(self, kind, c, create):
        folder = walk(self._dir, [kind, str(c[0]), str(c[1])], create)
        return folder and os.path.join(folder, str(c[2]))

    def _open(self, shards):
        """Load the indexes of these shards, from the cache or the network."""
        todo = [s for s in sorted(shards) if s not in self._shards]
        if todo:
            with ThreadPoolExecutor(min(WORKERS, len(todo))) as pool:
                self._shards.update(zip(todo, pool.map(self._index, todo)))

    def _index(self, s):
        url = "{}/c/{}/{}/{}".format(self.url, *s)
        path = self._path("index", s, False)
        if path and os.path.lexists(path + ".json"):
            rec, raw = strict_json(read_file(path + ".json", 4096)), read_file(path, INDEX)
            check(type(rec) is dict and set(rec) == {"etag", "sha256", "total", "url"} and rec["url"] == url
                  and rec["sha256"] == sha256(raw), "cached shard index does not match its receipt; preserved")
            return rec["etag"], url, parse_index(raw, rec["total"])
        raw, first, total, etag = retry(ranged, self._session(), url, f"bytes=-{INDEX}", INDEX)
        check(first == total - INDEX, f"short shard {url}")
        index = parse_index(raw, total)
        self._count(len(raw))
        path = self._path("index", s, True)
        put(path, raw)
        put(path + ".json", encode(dict(etag=etag, sha256=sha256(raw), total=total, url=url)))
        return etag, url, index

    def _entry(self, c):
        index = self._shards[tuple(n // SIDE for n in c)][2]
        offset, length = map(int, index[tuple(n % SIDE for n in c)])
        return (0, 0) if offset == EMPTY else (offset, length)

    def _read(self, cubes):
        """Yield (cube, uint8[64,64,64]) for the cubes that hold data."""
        self._open({tuple(n // SIDE for n in c) for c in cubes})
        missing, blobs = {}, {}
        for c in cubes:
            offset, length = self._entry(c)
            if length == 0:
                continue
            path = self._path("cubes", c, False)
            if path and os.path.lexists(path):
                data = read_file(path, MAX_CUBE + 32)
                check(len(data) == length + 32 and sha256(data[:-32]) == data[-32:].hex(),
                      f"cached cube {c} is damaged; preserved")
                blobs[c] = data[:-32]
            else:
                missing.setdefault(tuple(n // SIDE for n in c), []).append((offset, length, c))
        jobs = []
        for s, entries in missing.items():
            run = []
            for e in sorted(entries):
                if run and (e[0] - (run[-1][0] + run[-1][1]) > GAP or e[0] + e[1] - run[0][0] > SPAN):
                    jobs.append((s, run))
                    run = []
                run.append(e)
            jobs.append((s, run))
        if jobs:
            with ThreadPoolExecutor(min(WORKERS, len(jobs))) as pool:
                for part in pool.map(self._download, jobs):
                    blobs.update(part)
        for c, blob in blobs.items():
            raw = decode(blob)
            key, digest = "/".join(map(str, c)), sha256(raw)
            with self._lock:
                if self._content.setdefault(key, digest) != digest:
                    raise Changed(f"CT cube {key} changed during the session")
            yield c, np.frombuffer(raw, np.uint8).reshape((CUBE,) * 3)

    def _download(self, job):
        s, run = job
        etag, url, _ = self._shards[s]
        start, stop = run[0][0], run[-1][0] + run[-1][1]
        data, first, _, _ = retry(ranged, self._session(), url, f"bytes={start}-{stop - 1}", stop - start, etag)
        check(first == start and len(data) == stop - start, f"unexpected range for {url}")
        self._count(len(data))
        out = {}
        for offset, length, c in run:
            blob = data[offset - start:offset - start + length]
            put(self._path("cubes", c, True), blob + bytes.fromhex(sha256(blob)))
            out[c] = blob
        return out
