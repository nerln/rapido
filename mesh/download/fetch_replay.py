"""Replay the pinned downloads of the real mesh benchmark into an existing local folder.

Usage:
    python download/fetch_replay.py ROOT [--offline]

ROOT is an existing local folder, separate from the folder that holds this script. It must
already contain these control files: sources.json, 306-keys.json, 343-keys.json and the two
frozen chunk manifests 306-ct.json and 343-ct.json, written by ct_fetch.py (4065 and 974 rows).

Only these downloads happen:
  1. The 18 geometry and metadata files listed in sources.json. Each record must use one of the
     pinned URL prefixes (a fixed GitHub commit or the fixed S3 volume). Its URL must end with the
     same relative path as its local path, and the record paths must equal the pinned set of 18.
     Each file is checked against the byte count and SHA-256 recorded in sources.json.
  2. The raw level-0 CT chunks. The chunk list comes from ct_fetch.plan, which first checks the
     local ct/{key}/.zarray against sources.json. Each chunk needs exactly one record in
     {key}-ct.json with the expected path, URL, size 128**3, SHA-256 and S3 ETag. zero_fill must be
     false. Missing (HTTP 404) or zero-filled chunks are refused, not filled.

Safety rules:
  * Relative paths use only [A-Za-z0-9._-] components, never "", "." or "..". A symlink or
    non-directory in any path component, a symlinked or non-regular file, or a symlinked ROOT
    is refused.
  * Requests do not follow redirects, ignore proxy settings from the environment, and require
    HTTP 200 with identity encoding. Content-Length must match when present, and S3 requests
    must include it. For chunks, the ETag must equal the frozen value. A 32-hex ETag is also
    checked as an MD5.
  * Bodies are streamed in 1 MiB blocks into a new uniquely named file under ROOT/replay-partial/.
    A body that would exceed the pinned size is stopped. Short reads, connection errors and HTTP
    408/429/5xx are retried up to 5 times with backoff. Everything else is a refusal and is not
    retried: redirects, other HTTP errors, wrong sizes, wrong hashes and ETag substitutions.
  * A verified file is published to its final path with a hard link, which never replaces an
    existing file. The staging name is then unlinked, and the data stays at the destination. If
    the filesystem cannot make hard links, the file is renamed only after confirming that the
    destination does not exist, while holding the ROOT lock. Existing files are never modified
    or removed. If an existing file is wrong, the run stops and the file is preserved. Failed or
    interrupted staging files stay in ROOT/replay-partial/ for inspection, and the script never
    deletes them.
  * Resuming: an existing file is accepted only after a full size and SHA-256 check, then skipped.
  * --offline opens no network connection. It only verifies existing files, blocks socket use
    while it runs, and writes nothing.
  * Downloads go directly to their final location under ROOT. Bulk data is not copied anywhere else.

Exit status is 0 when every pinned file is present and verified, and 1 otherwise.
"""
import argparse
import contextlib
import errno
import fcntl
import hashlib
import importlib.util
import json
import os
import re
import socket
import stat
import sys
import threading
import time
import uuid
from collections import Counter, namedtuple
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load_ct_fetch():
    """Load the benchmark ct_fetch.py by its path relative to this script."""
    spec = importlib.util.spec_from_file_location("ct_fetch", HERE.parent / "ct_fetch.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ct_fetch = _load_ct_fetch()
requests = ct_fetch.requests  # the dependency ct_fetch.py already uses; nothing new

KEYS = ("306", "343")
CHUNK_BYTES = ct_fetch.SIZE
EXPECTED_CHUNKS = {"306": 4065, "343": 974}
CONTROL_FILES = (("sources.json",) + tuple(f"{k}-keys.json" for k in KEYS)
                 + tuple(f"{k}-ct.json" for k in KEYS))
CT_ROW_FIELDS = frozenset({"path", "url", "bytes", "sha256", "etag", "zero_fill"})
SOURCE_FIELDS = frozenset({"path", "url", "sha256", "bytes"})
PARTIAL_DIR = "replay-partial"
LOCK_FILE = "fetch_replay.lock"
MAX_CONTROL_BYTES = 64 << 20
MAX_SOURCE_BYTES = 64 << 20
READ_BLOCK = 1 << 20
ATTEMPTS = 5
TIMEOUT = (12, 45)
TRANSIENT_STATUS = frozenset({408, 429, 500, 502, 503, 504})
WORKERS = 6

_SHA256 = re.compile("[0-9a-f]{64}")
_MD5 = re.compile("[0-9a-f]{32}")
_ETAG = re.compile("[0-9a-f]{32}(?:-[1-9][0-9]{0,4})?")
_PART = re.compile("[A-Za-z0-9._-]+")

_REPO_306 = ("https://raw.githubusercontent.com/SirProdigle/pherc0306b-first-letters/"
             "7e40c10c231b8ebe4c9ce6dbc92e4f931bee1ab3/")
_REPO_343 = ("https://raw.githubusercontent.com/Nieuwlaar/pherc343-first-letters/"
             "e8370f1f88a211166056df62ea6fcfffe4a1063e/")
PREFIXES = {
    "raw/306/": _REPO_306 + "submission/code/surface/inputs/",
    "raw/343/": _REPO_343 + "outputs/",
    **{f"ct/{k}/": ct_fetch.HOST + ct_fetch.SCANS[k] + "-8.640um-1.2m-116keV-masked.zarr/0/"
       for k in KEYS},
}
_TIFXYZ = ("concat_w047-w048_R5B2_z9500-11000.tifxyz", "w047_R5B2_z9500-11000.tifxyz",
           "w048_R5B2_z9500-11000.tifxyz")
SOURCE_PATHS = frozenset(
    [f"raw/306/{n}" for n in ("carrier.npz", "track.npz", "track_m7.npz", "x_z99_w074.npy")]
    + [f"raw/343/{d}/{n}" for d in _TIFXYZ for n in ("meta.json", "x.tif", "y.tif", "z.tif")]
    + [f"ct/{k}/.zarray" for k in KEYS])
assert len(SOURCE_PATHS) == 18

Item = namedtuple("Item", "rel url sha256 size etag require_length")
_MISSING = object()


class Refusal(Exception):
    """A policy or verification failure. Never retried."""


class Transient(Exception):
    """A network failure that may succeed on retry."""


# ---------------------------------------------------------------- filesystem helpers

def safe_parts(rel):
    """Split a safe relative POSIX path into components, or refuse it."""
    if type(rel) is not str or not rel or rel.startswith("/") or "\\" in rel:
        raise Refusal(f"unsafe relative path {rel!r}")
    parts = rel.split("/")
    for part in parts:
        if part in ("", ".", "..") or not _PART.fullmatch(part):
            raise Refusal(f"unsafe relative path {rel!r}")
    return parts


def plain_dir(path, create):
    """Return True if path is a real directory, not a symlink. Optionally create it."""
    try:
        mode = os.lstat(path).st_mode
    except FileNotFoundError:
        if not create:
            return False
        with contextlib.suppress(FileExistsError):
            os.mkdir(path)
        mode = os.lstat(path).st_mode
    if not stat.S_ISDIR(mode):
        raise Refusal(f"refusing symlink or non-directory {path}")
    return True


def local_path(root, rel, create=False):
    """Map rel below root. Refuse symlinked or non-directory parents, and create them if asked."""
    parts = safe_parts(rel)
    current = root
    for part in parts[:-1]:
        current = current / part
        if not plain_dir(current, create):
            return root.joinpath(*parts)
    return current / parts[-1]


def _open_regular(path):
    """Open an existing regular file without following a final symlink. Return None if absent."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return None
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise Refusal(f"refusing symlink {path}") from exc
        raise
    handle = os.fdopen(fd, "rb")
    if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
        handle.close()
        raise Refusal(f"refusing non-regular file {path}")
    return handle


def verify_existing(path, item):
    """Return False if path is absent, True if it matches the pin. Otherwise refuse."""
    handle = _open_regular(path)
    if handle is None:
        return False
    with handle:
        size = os.fstat(handle.fileno()).st_size
        if size != item.size:
            raise Refusal(f"existing file has {size} bytes, pinned {item.size}; preserved {path}")
        digest, total = hashlib.sha256(), 0
        while block := handle.read(READ_BLOCK):
            total += len(block)
            if total > item.size:
                raise Refusal(f"existing file grew while reading; preserved {path}")
            digest.update(block)
    if total != item.size or digest.hexdigest() != item.sha256:
        raise Refusal(f"existing file does not match its pinned SHA-256; preserved {path}")
    return True


def read_control(root, name):
    """Read a bounded JSON control file from ROOT. Return (object, sha256)."""
    handle = _open_regular(root / name)
    if handle is None:
        raise Refusal(f"missing control file {root / name}")
    with handle:
        raw = handle.read(MAX_CONTROL_BYTES + 1)
    if len(raw) > MAX_CONTROL_BYTES:
        raise Refusal(f"control file too large {name}")
    try:
        return json.loads(raw), hashlib.sha256(raw).hexdigest()
    except ValueError as exc:
        raise Refusal(f"invalid JSON in {name}") from exc


def checked_root(path):
    path = Path(path)
    if path.is_symlink():
        raise Refusal(f"ROOT must not be a symlink: {path}")
    try:
        root = path.resolve(strict=True)
    except OSError as exc:
        raise Refusal(f"ROOT does not exist: {path}") from exc
    if not root.is_dir():
        raise Refusal(f"ROOT is not a directory: {root}")
    if root == HERE or HERE in root.parents:
        raise Refusal("ROOT must be a separate folder, not the script folder or inside it")
    return root


@contextlib.contextmanager
def root_lock(root):
    """Hold an exclusive lock on ROOT/fetch_replay.lock. The lock file is never removed."""
    fd = os.open(root / LOCK_FILE, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o644)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise Refusal("lock file is not a regular file")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise Refusal("another fetch_replay.py run holds the ROOT lock") from exc
        yield
    finally:
        os.close(fd)


@contextlib.contextmanager
def network_blocked():
    """Make any socket connection or name lookup in this process fail with a Refusal."""
    def refuse(*args, **kwargs):
        raise Refusal("network access attempted in offline mode")

    targets = [(socket.socket, "connect"), (socket.socket, "connect_ex"),
               (socket, "getaddrinfo"), (socket, "create_connection")]
    saved = [(obj, name, vars(obj).get(name, _MISSING)) for obj, name in targets]
    for obj, name, _ in saved:
        setattr(obj, name, refuse)
    try:
        yield
    finally:
        for obj, name, value in saved:
            if value is _MISSING:
                delattr(obj, name)
            else:
                setattr(obj, name, value)


# ---------------------------------------------------------------- manifests

def source_items(rows):
    """Validate sources.json against the pinned paths and URL prefixes."""
    if type(rows) is not list or len(rows) != len(SOURCE_PATHS):
        raise Refusal(f"sources.json must list exactly {len(SOURCE_PATHS)} records")
    items = []
    for row in rows:
        if type(row) is not dict or set(row) != SOURCE_FIELDS:
            raise Refusal(f"malformed sources.json record {row!r}")
        rel, url, digest, size = row["path"], row["url"], row["sha256"], row["bytes"]
        safe_parts(rel)
        if rel not in SOURCE_PATHS:
            raise Refusal(f"unexpected source path {rel!r}")
        prefix = next(p for p in PREFIXES if rel.startswith(p))
        if url != PREFIXES[prefix] + rel[len(prefix):]:
            raise Refusal(f"URL for {rel} is not the pinned URL: {url!r}")
        if type(digest) is not str or not _SHA256.fullmatch(digest):
            raise Refusal(f"invalid SHA-256 for {rel}")
        if type(size) is not int or not 0 < size <= MAX_SOURCE_BYTES:
            raise Refusal(f"invalid byte count for {rel}")
        items.append(Item(rel, url, digest, size, None, url.startswith(ct_fetch.HOST)))
    if {item.rel for item in items} != SOURCE_PATHS:
        raise Refusal("sources.json has duplicate or missing paths")
    return items


def chunk_items(root, key, rows):
    """Use ct_fetch.plan for the chunk list, then match it 1:1 against the frozen records."""
    try:
        base, keys = ct_fetch.plan(root, key)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        raise Refusal(f"ct_fetch.plan rejected {key}: {exc}") from exc
    if base != PREFIXES[f"ct/{key}/"]:
        raise Refusal(f"unexpected CT base URL for {key}")
    if len(keys) != EXPECTED_CHUNKS[key]:
        raise Refusal(f"{key}-keys.json lists {len(keys)} chunks, pinned {EXPECTED_CHUNKS[key]}")
    if type(rows) is not list or len(rows) != len(keys):
        raise Refusal(f"{key}-ct.json must have exactly {len(keys)} records")
    items = []
    for chunk, row in zip(keys, rows):  # both sorted by path, as ct_fetch.py wrote them
        rel = f"ct/{key}/{chunk}"
        if type(row) is not dict or set(row) != CT_ROW_FIELDS:
            raise Refusal(f"malformed {key}-ct.json record for {chunk}")
        if row["path"] != rel or row["url"] != base + chunk:
            raise Refusal(f"{key}-ct.json record does not match chunk {chunk} (path, URL or order)")
        if type(row["bytes"]) is not int or row["bytes"] != CHUNK_BYTES:
            raise Refusal(f"chunk {rel} must be {CHUNK_BYTES} bytes")
        if row["zero_fill"] is not False:
            raise Refusal(f"zero-filled or missing chunk {rel} is not accepted")
        if type(row["sha256"]) is not str or not _SHA256.fullmatch(row["sha256"]):
            raise Refusal(f"invalid SHA-256 for {rel}")
        if type(row["etag"]) is not str or not _ETAG.fullmatch(row["etag"]):
            raise Refusal(f"invalid S3 ETag for {rel}")
        safe_parts(rel)
        items.append(Item(rel, row["url"], row["sha256"], CHUNK_BYTES, row["etag"], True))
    return items


# ---------------------------------------------------------------- downloads

class Replayer:
    def __init__(self, root, offline, session_factory, workers, sleep, log):
        self.root, self.offline, self.workers = root, offline, workers
        self.session_factory, self.sleep, self.log = session_factory, sleep, log
        self.local = threading.local()
        self.lock = threading.Lock()
        self.sessions, self.partials = [], []
        self.partial_dir = root / PARTIAL_DIR
        if not offline:
            plain_dir(self.partial_dir, create=True)

    def session(self):
        session = getattr(self.local, "session", None)
        if session is None:
            session = self.session_factory()
            session.trust_env = False
            self.local.session = session
            with self.lock:
                self.sessions.append(session)
        return session

    def close(self):
        for session in self.sessions:
            session.close()

    def left_partials(self):
        return [str(p) for p in self.partials if os.path.lexists(p)]

    def process(self, item):
        dest = local_path(self.root, item.rel, create=not self.offline)
        if verify_existing(dest, item):
            return "present"
        if self.offline:
            return "missing"
        for attempt in range(1, ATTEMPTS + 1):
            try:
                self.fetch_once(item, dest)
                break
            except Refusal:
                raise
            except (Transient, OSError) as exc:  # requests exceptions are OSError subclasses
                if attempt == ATTEMPTS:
                    raise Refusal(f"giving up after {ATTEMPTS} attempts on {item.url}: {exc}") from exc
                self.log(f"retry {attempt}/{ATTEMPTS - 1} {item.rel}: {exc}")
                self.sleep(min(2 ** attempt, 30))
        if not verify_existing(dest, item):
            raise Refusal(f"published file vanished {dest}")
        return "downloaded"

    def fetch_once(self, item, dest):
        response = self.session().get(item.url, stream=True, allow_redirects=False, timeout=TIMEOUT,
                                      headers={"Accept-Encoding": "identity"})
        with response as res:
            status = res.status_code
            if status in TRANSIENT_STATUS:
                raise Transient(f"HTTP {status}")
            if status != 200:
                raise Refusal(f"HTTP {status} for {item.url} (redirects and missing objects are refused)")
            headers = res.headers
            if headers.get("Content-Encoding", "identity") != "identity":
                raise Refusal(f"encoded response refused for {item.url}")
            length = headers.get("Content-Length")
            if length is None and item.require_length:
                raise Refusal(f"missing Content-Length for {item.url}")
            if length is not None and length != str(item.size):
                raise Refusal(f"Content-Length {length} for {item.url}, pinned {item.size}")
            etag = headers.get("ETag", "").strip('"').lower()
            if item.etag is not None and etag != item.etag:
                raise Refusal(f"ETag {etag!r} for {item.url}, frozen {item.etag!r} (substitution)")
            part = self.partial_dir / f"{item.rel.replace('/', '_')}.{uuid.uuid4().hex}.part"
            fd = os.open(part, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
            with self.lock:
                self.partials.append(part)
            sha, md5, total = hashlib.sha256(), hashlib.md5(usedforsecurity=False), 0
            with os.fdopen(fd, "wb") as out:
                for block in res.iter_content(READ_BLOCK):
                    if total + len(block) > item.size:
                        raise Refusal(f"oversize response for {item.url}; partial kept at {part}")
                    out.write(block)
                    sha.update(block)
                    md5.update(block)
                    total += len(block)
                out.flush()
                os.fsync(out.fileno())
        if total != item.size:
            raise Transient(f"short read {total}/{item.size}; partial kept at {part}")
        if sha.hexdigest() != item.sha256:
            raise Refusal(f"SHA-256 mismatch for {item.url}; partial kept at {part}")
        if item.etag and _MD5.fullmatch(item.etag) and md5.hexdigest() != item.etag:
            raise Refusal(f"MD5 does not match ETag for {item.url}; partial kept at {part}")
        self.publish(part, dest, item)

    def publish(self, part, dest, item):
        try:
            os.link(part, dest)  # fails if dest exists: never overwrites
        except FileExistsError:
            if not verify_existing(dest, item):
                raise Refusal(f"destination vanished {dest}")
            self.log(f"{item.rel} appeared concurrently and matches; staging copy kept at {part}")
            return
        except OSError as exc:
            if exc.errno not in (errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP, errno.EMLINK):
                raise
            if os.path.lexists(dest):
                raise Refusal(f"refusing to overwrite {dest}") from exc
            os.rename(part, dest)  # no hard links here; the ROOT lock excludes other replays
        else:
            os.unlink(part)  # removes the staging name only; the data stays at dest
        with self.lock:
            self.partials.remove(part)

    def run(self, items, label):
        counts, missing = Counter(), []
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            futures = {pool.submit(self.process, item): item for item in items}
            try:
                for done, future in enumerate(as_completed(futures), 1):
                    status = future.result()
                    counts[status] += 1
                    if status == "missing":
                        missing.append(futures[future].rel)
                    if done % 250 == 0 or done == len(items):
                        self.log(f"{label}: {done}/{len(items)} checked")
            except BaseException:
                for future in futures:
                    future.cancel()
                raise
        if missing:
            raise Refusal(f"{label}: {len(missing)} file(s) missing in offline mode, "
                          f"first {sorted(missing)[:5]}")
        return {"present": counts["present"], "downloaded": counts["downloaded"]}


def replay(root, offline=False, *, session_factory=None, workers=WORKERS, sleep=time.sleep, log=None):
    """Fetch or verify everything pinned under ROOT. Return a summary dict, or raise Refusal."""
    root = checked_root(root)
    log = log or (lambda message: print(message, file=sys.stderr, flush=True))
    if not offline and session_factory is None:
        session_factory = requests.Session
    with contextlib.ExitStack() as stack:
        stack.enter_context(network_blocked() if offline else root_lock(root))
        controls = {name: read_control(root, name) for name in CONTROL_FILES}
        sources = source_items(controls["sources.json"][0])
        for key in KEYS:  # early shape check; full record check follows ct_fetch.plan
            rows = controls[f"{key}-ct.json"][0]
            if type(rows) is not list or len(rows) != EXPECTED_CHUNKS[key]:
                raise Refusal(f"{key}-ct.json must have exactly {EXPECTED_CHUNKS[key]} records")
        replayer = Replayer(root, offline, session_factory, workers, sleep, log)
        try:
            counts = {"sources": replayer.run(sources, "sources")}
            for key in KEYS:
                items = chunk_items(root, key, controls[f"{key}-ct.json"][0])
                counts[f"ct/{key}"] = replayer.run(items, f"ct/{key}")
        finally:
            replayer.close()
            if replayer.left_partials():
                log(f"partial files kept for inspection: {len(replayer.left_partials())} "
                    f"under {replayer.partial_dir}")
        return {
            "root": str(root),
            "offline": offline,
            "control_sha256": {name: digest for name, (_, digest) in controls.items()},
            "counts": counts,
            "partials_left_this_run": replayer.left_partials(),
        }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Fetch or verify pinned benchmark inputs under ROOT.")
    parser.add_argument("root", type=Path, help="existing folder with sources.json, *-keys.json, *-ct.json")
    parser.add_argument("--offline", action="store_true",
                        help="verify existing files only; no network, no writes")
    args = parser.parse_args(argv)
    try:
        summary = replay(args.root, args.offline)
    except (Refusal, OSError, ValueError) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
