"""Selective CT chunk providers for mesh/focus.py.

    source = LocalCT(path)          # local zarr v2 level-0 array directory, read-only, may be partial
    source = PublicCT(url, cache)   # public S3 level-0 array, verified private on-disk cache
    source.shape                    # (z, y, x)
    source(["z/y/x", ...])          # {key: read-only flat uint8[128**3]}; [] -> {}
    source.report()                 # JSON-friendly provenance and counters for this instance

Accepted arrays: 128^3 uint8 chunks, C order, '/' separator, no filters, fill 0, stored raw or as
Blosc zstd byte-shuffle (any clevel). Missing chunks are refused, never filled. Local raw chunks are
memory-mapped; compressed chunks are decoded exactly after bounding the Blosc header. Cache files are
created exclusively and never overwritten or deleted. Pure Python: requests, numpy, numcodecs.
"""
import hashlib
import json
import os
import re
import stat
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

CHUNK = 128
SIZE = CHUNK ** 3
MAX_BLOB = SIZE + 16          # BLOSC_MAX_OVERHEAD: incompressible chunks are stored memcpy'd
MAX_META = 4096
MAX_RECEIPT = 4096
WORKERS = 4
TIMEOUT = (10, 60)            # connect, per-read seconds
DEADLINE = 300                # seconds for one whole response body
ATTEMPTS = 3
RETRY_DELAY = 1.0
TRANSIENT = {408, 429, 500, 502, 503, 504}
URL_RE = re.compile(r"https://vesuvius-challenge-open-data\.s3\.us-east-1\.amazonaws\.com/"
                    r"PHerc[0-9A-Za-z]+/volumes/[0-9A-Za-z][0-9A-Za-z._-]*\.zarr/0/?")
KEY_RE = re.compile("/".join(["(0|[1-9][0-9]{0,8})"] * 3))
META_KEYS = {"chunks", "compressor", "dimension_separator", "dtype", "fill_value", "filters",
             "order", "shape", "zarr_format"}
BLOSC_FIXED = {"blocksize": 0, "cname": "zstd", "id": "blosc", "shuffle": 1}
RECEIPT_KEYS = {"bytes", "compressed_bytes", "compressed_sha256", "etag_md5", "key",
                "metadata_sha256", "sha256", "url"}
OPEN_FLAGS = getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
BLOSC_SHUFFLE, BLOSC_MEMCPYED, BLOSC_BITSHUFFLE, BLOSC_ZSTD = 0x1, 0x2, 0x4, 4


class Changed(ValueError):
    """Data changed during the session; the source refuses all further reads."""


class Transient(Exception):
    """Retryable transport failure."""


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def md5(data):
    return hashlib.md5(data, usedforsecurity=False).hexdigest()


def canon(obj):
    """Type-exact comparison form: distinguishes 0, 0.0 and false."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def encode(obj):
    return (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode()


def strict_json(data):
    def pairs(items):
        check(len({k for k, _ in items}) == len(items), "duplicate JSON object key")
        return dict(items)

    def constant(name):
        raise ValueError(f"invalid JSON constant {name}")
    return json.loads(bytes(data).decode("utf-8"), object_pairs_hook=pairs, parse_constant=constant)


def parse_meta(raw):
    """Return (shape, compressed) for a supported .zarray, else raise ValueError."""
    check(len(raw) <= MAX_META, ".zarray too large")
    m = strict_json(raw)
    check(type(m) is dict and set(m) == META_KEYS, "unsupported .zarray fields")
    shape = m["shape"]
    check(type(shape) is list and len(shape) == 3 and all(type(n) is int and n > 0 for n in shape),
          "shape is not three positive integers")
    check(m["dtype"] in ("|u1", "<u1"), "dtype is not uint8")
    fixed = {k: m[k] for k in ("chunks", "dimension_separator", "fill_value", "order", "zarr_format")}
    check(canon(fixed) == canon(dict(chunks=[CHUNK] * 3, dimension_separator="/", fill_value=0,
                                     order="C", zarr_format=2)), "unsupported zarr layout")
    check(m["filters"] is None or m["filters"] == [], "filters are not supported")
    c = m["compressor"]
    if c is not None:
        check(type(c) is dict and set(c) == set(BLOSC_FIXED) | {"clevel"} and type(c["clevel"]) is int
              and 0 <= c["clevel"] <= 9 and canon({k: c[k] for k in BLOSC_FIXED}) == canon(BLOSC_FIXED),
              "compressor is not Blosc zstd byte-shuffle")
    return tuple(shape), c is not None


def decode(blob):
    """Bound and validate the Blosc header, then decode exactly SIZE bytes."""
    check(16 <= len(blob) <= MAX_BLOB, "compressed chunk size out of bounds")
    _, _, flags, typesize, nbytes, blocksize, cbytes = struct.unpack_from("<BBBBIII", blob)
    check(typesize == 1 and nbytes == SIZE and cbytes == len(blob) and 0 < blocksize <= SIZE,
          "unexpected Blosc header sizes")
    check(flags >> 5 == BLOSC_ZSTD and flags & BLOSC_SHUFFLE and not flags & BLOSC_BITSHUFFLE,
          "Blosc chunk is not zstd byte-shuffle")
    check(not flags & BLOSC_MEMCPYED or cbytes == MAX_BLOB, "bad memcpy Blosc chunk")
    # Reading an uncompressed store requires no codec package.
    from numcodecs import blosc as nblosc
    raw = nblosc.decompress(bytes(blob))
    check(len(raw) == SIZE, "decoded size mismatch")
    return bytes(raw)


def walk(root, parts, create=False):
    """Return root/parts... (created if asked) or None if missing; refuses symlinks and non-dirs."""
    path = root
    for part in parts:
        path = os.path.join(path, part)
        if create:
            try:
                os.mkdir(path, 0o700)
            except FileExistsError:
                pass
        try:
            mode = os.lstat(path).st_mode
        except FileNotFoundError:
            return None
        check(stat.S_ISDIR(mode), f"not a plain directory: {part}")
    return path


def _open(path):
    check(not os.path.islink(path), "symbolic links are refused")
    return os.fdopen(os.open(path, os.O_RDONLY | OPEN_FLAGS), "rb")


def read_file(path, limit):
    with _open(path) as f:
        st = os.fstat(f.fileno())
        check(stat.S_ISREG(st.st_mode) and st.st_size <= limit, "not a bounded regular file")
        data = f.read(limit + 1)
    check(len(data) <= limit, "file too large")
    return data


def map_file(path):
    with _open(path) as f:
        st = os.fstat(f.fileno())
        check(stat.S_ISREG(st.st_mode) and st.st_size == SIZE, "raw chunk is not 128^3 bytes")
        return np.memmap(f, dtype=np.uint8, mode="r", shape=(SIZE,))


def put(path, data):
    """Exclusive create; an existing file must already hold exactly `data` and is never replaced."""
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | OPEN_FLAGS, 0o600)
    except FileExistsError:
        check(read_file(path, len(data)) == data,
              f"existing cache file {os.path.basename(path)} differs; preserved, move it aside to retry")
        return
    with os.fdopen(fd, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def make_session():
    s = requests.Session()
    s.trust_env = False   # no proxy variables, .netrc credentials or CA overrides
    s.max_redirects = 0
    s.verify = True
    return s


def http_get(session, url, limit):
    end = time.monotonic() + DEADLINE
    with session.get(url, stream=True, allow_redirects=False, timeout=TIMEOUT,
                     headers={"Accept-Encoding": "identity"}) as res:
        code = res.status_code
        if code in TRANSIENT:
            raise Transient(f"HTTP {code} for {url}")
        check(code == 200, f"HTTP {code} for {url} (missing objects and redirects are refused)")
        check(res.headers.get("Content-Encoding", "identity").lower() == "identity",
              f"unexpected Content-Encoding for {url}")
        length = res.headers.get("Content-Length", "")
        check(re.fullmatch("[0-9]{1,10}", length) and 0 < int(length) <= limit,
              f"bad Content-Length {length!r} for {url}")
        length = int(length)
        etag = res.headers.get("ETag", "")
        etag = etag[1:-1] if len(etag) == 34 and etag[0] == etag[-1] == '"' else etag
        check(re.fullmatch("[0-9a-f]{32}", etag), f"ETag is not a single-part MD5 for {url}")
        data = bytearray()
        for block in res.iter_content(1 << 16):
            data += block
            check(len(data) <= length, f"body exceeds Content-Length for {url}")
            if time.monotonic() > end:
                raise Transient(f"body deadline exceeded for {url}")
    if len(data) != length:
        raise Transient(f"short body for {url}")
    check(md5(data) == etag, f"ETag MD5 mismatch for {url}")
    return bytes(data)


def fetch(session, url, limit):
    retryable = (Transient, requests.ConnectionError, requests.Timeout,
                 requests.exceptions.ChunkedEncodingError)
    for attempt in range(ATTEMPTS):
        try:
            return http_get(session, url, limit)
        except retryable as exc:
            if attempt == ATTEMPTS - 1:
                raise RuntimeError(f"giving up after {ATTEMPTS} attempts: {url}") from exc
            time.sleep(RETRY_DELAY * 2 ** attempt)


class _Source:
    url = None

    def _setup(self, meta_raw):
        self._shape, self._compressed = parse_meta(meta_raw)
        self._grid = tuple(-(-n // CHUNK) for n in self._shape)
        self._meta_sha = sha256(meta_raw)
        self._content, self._network, self._failed = {}, 0, None
        self._lock = threading.Lock()

    @property
    def shape(self):
        return self._shape

    def _key(self, key):
        m = KEY_RE.fullmatch(key) if type(key) is str else None
        check(m is not None and all(int(c) < g for c, g in zip(m.groups(), self._grid)),
              f"invalid or out-of-range CT key {key!r}")
        return key

    def __call__(self, keys):
        check(isinstance(keys, (list, tuple)), "keys must be a list of 'z/y/x' strings")
        keys = list(dict.fromkeys(self._key(k) for k in keys))
        if not keys:
            return {}
        check(self._failed is None, f"CT source closed after a change: {self._failed}")
        try:
            got = self._get(keys)
            with self._lock:
                for k in keys:
                    if self._content.get(k, got[k][1]) != got[k][1]:
                        raise Changed(f"CT chunk {k} changed during the session")
                self._content.update((k, got[k][1]) for k in keys)
        except Changed as exc:
            self._failed = str(exc)
            raise
        return {k: got[k][0] for k in keys}

    def report(self):
        with self._lock:
            content = dict(sorted(self._content.items()))
            network = self._network
        out = dict(chunks=len(content), raw_bytes=len(content) * SIZE, network_bytes=network,
                   metadata_sha256=self._meta_sha, shape=list(self._shape),
                   compressor="blosc-zstd-shuffle" if self._compressed else None, content=content)
        if self.url is not None:
            out["url"] = self.url
        return out


class LocalCT(_Source):
    """Read-only zarr v2 level-0 array directory (the one holding .zarray); partial stores allowed."""

    def __init__(self, path):
        check("://" not in os.fspath(path), "LocalCT needs a local directory, not a URL")
        root = os.path.realpath(os.fspath(path))
        check(os.path.isdir(root), "CT store root is not a directory")
        if os.path.isfile(os.path.join(os.path.dirname(root), ".zgroup")):
            check(os.path.basename(root) == "0", "CT array is not level 0 of its multiscale group")
        self._root = root
        self._setup(read_file(os.path.join(root, ".zarray"), MAX_META))

    def _get(self, keys):
        try:
            same = sha256(read_file(os.path.join(self._root, ".zarray"), MAX_META)) == self._meta_sha
        except (OSError, ValueError):
            same = False
        if not same:
            raise Changed(".zarray changed during the session")
        return {k: self._load(k) for k in keys}

    def _load(self, key):
        z, y, x = key.split("/")
        try:
            folder = walk(self._root, [z, y])
            if folder is None:
                raise FileNotFoundError(key)
            path = os.path.join(folder, x)
            arr = (np.frombuffer(decode(read_file(path, MAX_BLOB)), np.uint8) if self._compressed
                   else map_file(path))
        except FileNotFoundError:
            raise ValueError(f"missing CT chunk {key} (missing chunks are not filled)") from None
        return arr, sha256(arr)


class PublicCT(_Source):
    """Public Vesuvius Challenge S3 level-0 array with a verified, append-only private cache."""

    def __init__(self, url, cache):
        check(type(url) is str and URL_RE.fullmatch(url) is not None,
              "PublicCT accepts only https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
              "PHerc.../volumes/<scan>.zarr/0")
        self.url = url[:-1] if url.endswith("/") else url
        self._tls = threading.local()
        meta = fetch(self._session(), self.url + "/.zarray", MAX_META)
        self._setup(meta)
        base = os.path.realpath(os.fspath(cache))
        os.makedirs(base, 0o700, exist_ok=True)
        digest = sha256(f"{self.url}\n{self._meta_sha}".encode())[:32]
        self._dir = walk(base, [digest], create=True)
        put(os.path.join(self._dir, "zarray"), meta)

    def _session(self):
        if getattr(self._tls, "session", None) is None:
            self._tls.session = make_session()
        return self._tls.session

    def _paths(self, key, create):
        z, y, x = key.split("/")
        c, r = (walk(self._dir, [top, z, y], create) for top in ("chunks", "receipts"))
        return (c and os.path.join(c, x)), (r and os.path.join(r, x + ".json"))

    def _cached(self, key):
        chunk, receipt = self._paths(key, False)
        if receipt is None or not os.path.lexists(receipt):
            return None
        rec = strict_json(read_file(receipt, MAX_RECEIPT))
        check(type(rec) is dict and set(rec) == RECEIPT_KEYS and rec["key"] == key
              and rec["url"] == f"{self.url}/{key}" and rec["metadata_sha256"] == self._meta_sha
              and rec["bytes"] == SIZE, f"cache receipt mismatch for {key}; preserved")
        check(chunk is not None and os.path.lexists(chunk), f"cache receipt without chunk {key}")
        arr = map_file(chunk)
        digest = sha256(arr)
        if digest != rec["sha256"]:
            raise (Changed if key in self._content else ValueError)(
                f"cached chunk {key} does not match its receipt; preserved")
        return arr, digest

    def _download(self, key):
        url = f"{self.url}/{key}"
        blob = fetch(self._session(), url, MAX_BLOB if self._compressed else SIZE)
        raw = decode(blob) if self._compressed else blob
        check(len(raw) == SIZE, f"raw chunk {key} is not 128^3 bytes")
        digest = sha256(raw)
        with self._lock:
            self._network += len(blob)
        rec = dict(key=key, url=url, metadata_sha256=self._meta_sha, sha256=digest, bytes=SIZE,
                   compressed_bytes=len(blob), compressed_sha256=sha256(blob), etag_md5=md5(blob))
        chunk, receipt = self._paths(key, True)
        put(chunk, raw)
        put(receipt, encode(rec))
        return np.frombuffer(raw, np.uint8), digest

    def _get(self, keys):
        out = {k: self._cached(k) for k in keys}
        missing = [k for k, v in out.items() if v is None]
        if missing:
            pool = ThreadPoolExecutor(max_workers=min(WORKERS, len(missing)))
            try:
                jobs = {k: pool.submit(self._download, k) for k in missing}
                for k, job in jobs.items():
                    out[k] = job.result()
            finally:
                pool.shutdown(wait=True, cancel_futures=True)
        return out
