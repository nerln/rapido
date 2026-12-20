"""Synthetic offline tests for fetch_replay.py. They use no real data and no network.

Run from the folder that holds both files:  python -m unittest test_fetch_replay
Each test builds a temporary ROOT with fake control files and serves fake bytes through a mocked
HTTP session. Chunks are real 128**3-byte buffers, but only four are used.
"""
import contextlib
import fcntl
import hashlib
import io
import json
import os
import socket
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch_replay as fr  # noqa: E402

SIZE = fr.CHUNK_BYTES
ZARRAY = dict(shape=[256, 256, 384], chunks=[128] * 3, dtype="|u1", order="C", fill_value=0,
              compressor=None, filters=None, dimension_separator="/", zarr_format=2)
CHUNKS = {"306": ["0/0/0", "0/1/2", "1/0/1"], "343": ["1/1/0"]}


def sha(data):
    return hashlib.sha256(data).hexdigest()


class Fixture:
    """Synthetic ROOT with control files, plus the bytes each pinned URL should serve."""

    def __init__(self, root):
        self.root, self.by_url, self.files, self.etags = root, {}, {}, {}
        self.sources = []
        for rel in sorted(fr.SOURCE_PATHS):
            if rel.endswith(".zarray"):
                data = json.dumps(ZARRAY).encode()
            else:
                data = hashlib.sha256(rel.encode()).digest() * 40 + rel.encode()
            prefix = next(p for p in fr.PREFIXES if rel.startswith(p))
            url = fr.PREFIXES[prefix] + rel[len(prefix):]
            self.sources.append(dict(path=rel, url=url, sha256=sha(data), bytes=len(data)))
            self.by_url[url], self.files[rel] = data, data
        self.write("sources.json", self.sources)
        self.ct = {}
        for key, chunks in CHUNKS.items():
            self.write(f"{key}-keys.json", chunks)
            base = fr.PREFIXES[f"ct/{key}/"]
            rows = []
            for chunk in sorted(chunks):
                data = hashlib.sha256(f"{key}/{chunk}".encode()).digest() * (SIZE // 32)
                etag = hashlib.md5(data).hexdigest()
                rel, url = f"ct/{key}/{chunk}", base + chunk
                rows.append(dict(path=rel, url=url, bytes=SIZE, sha256=sha(data), etag=etag,
                                 zero_fill=False))
                self.by_url[url], self.files[rel], self.etags[url] = data, data, etag
            self.ct[key] = rows
            self.write(f"{key}-ct.json", rows)

    def write(self, name, obj):
        (self.root / name).write_text(json.dumps(obj, indent=1))

    def place(self, rel, data=None):
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.files[rel] if data is None else data)


class FakeResponse:
    def __init__(self, status=200, body=b"", headers=None):
        self.status_code, self.body, self.headers = status, body, dict(headers or {})
        self.read_bytes = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def iter_content(self, size):
        for start in range(0, len(self.body), size):
            self.read_bytes += len(self.body[start:start + size])
            yield self.body[start:start + size]


class FakeServer:
    """Serves the fixture bytes. Per-URL overrides form a queue that is used before the good reply."""

    def __init__(self, fixture):
        self.fixture, self.calls, self.overrides, self.sessions = fixture, [], {}, []
        self.lock = threading.Lock()

    def good(self, url):
        data = self.fixture.by_url[url]
        headers = {"Content-Length": str(len(data))}
        if url in self.fixture.etags:
            headers["ETag"] = f'"{self.fixture.etags[url]}"'
        return FakeResponse(200, data, headers)

    def get(self, url, **kwargs):
        with self.lock:
            self.calls.append((url, kwargs))
            queue = self.overrides.get(url)
            override = queue.pop(0) if queue else None
        if url not in self.fixture.by_url:
            raise AssertionError(f"unexpected URL {url}")
        return override(url) if callable(override) else override or self.good(url)

    def factory(self):
        session = FakeSession(self)
        with self.lock:
            self.sessions.append(session)
        return session

    def urls(self):
        return [u for u, _ in self.calls]


class FakeSession:
    def __init__(self, server):
        self.server, self.trust_env, self.closed = server, True, False

    def get(self, url, **kwargs):
        return self.server.get(url, **kwargs)

    def close(self):
        self.closed = True


def no_session():
    raise AssertionError("offline mode must not create an HTTP session")


class Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve() / "root"
        self.root.mkdir()
        self.fx = Fixture(self.root)
        self.server = FakeServer(self.fx)
        self.sleeps, self.logs = [], []
        patch = mock.patch.dict(fr.EXPECTED_CHUNKS, {k: len(v) for k, v in CHUNKS.items()})
        patch.start()
        self.addCleanup(patch.stop)

    def run_replay(self, offline=False, factory=None):
        return fr.replay(self.root, offline, session_factory=factory or self.server.factory,
                         workers=3, sleep=self.sleeps.append, log=self.logs.append)

    def place_sources(self):
        for rel in fr.SOURCE_PATHS:
            self.fx.place(rel)

    def partials(self):
        folder = self.root / fr.PARTIAL_DIR
        return sorted(folder.glob("*.part")) if folder.exists() else []

    def source_url(self, rel):
        return next(r["url"] for r in self.fx.sources if r["path"] == rel)

    def chunk_url(self, key, chunk):
        return fr.PREFIXES[f"ct/{key}/"] + chunk

    def snapshot(self):
        return {str(p.relative_to(self.root)): (p.read_bytes() if p.is_file() else None)
                for p in self.root.rglob("*")}


class TestHappyPath(Base):
    def test_download_all_then_verify_offline(self):
        summary = self.run_replay()
        self.assertEqual(summary["counts"], {
            "sources": {"present": 0, "downloaded": 18},
            "ct/306": {"present": 0, "downloaded": 3},
            "ct/343": {"present": 0, "downloaded": 1}})
        for rel, data in self.fx.files.items():
            self.assertEqual((self.root / rel).read_bytes(), data, rel)
        self.assertEqual(sorted(self.server.urls()), sorted(self.fx.by_url))  # nothing else fetched
        for _, kwargs in self.server.calls:
            self.assertIs(kwargs["allow_redirects"], False)
            self.assertIs(kwargs["stream"], True)
            self.assertEqual(kwargs["headers"], {"Accept-Encoding": "identity"})
            self.assertTrue(kwargs["timeout"])
        self.assertTrue(self.server.sessions)
        self.assertTrue(all(s.trust_env is False and s.closed for s in self.server.sessions))
        self.assertEqual(self.partials(), [])
        self.assertEqual(summary["partials_left_this_run"], [])
        self.assertEqual(set(summary["control_sha256"]), set(fr.CONTROL_FILES))

        self.server.calls.clear()
        before = self.snapshot()
        again = self.run_replay(offline=True, factory=no_session)
        self.assertEqual(again["counts"]["sources"], {"present": 18, "downloaded": 0})
        self.assertEqual(again["counts"]["ct/306"], {"present": 3, "downloaded": 0})
        self.assertEqual(self.server.calls, [])
        self.assertEqual(self.snapshot(), before)

    def test_resume_fetches_only_missing(self):
        self.place_sources()
        self.fx.place("ct/306/0/0/0")
        summary = self.run_replay()
        self.assertEqual(summary["counts"]["sources"], {"present": 18, "downloaded": 0})
        self.assertEqual(summary["counts"]["ct/306"], {"present": 1, "downloaded": 2})
        self.assertEqual(sorted(self.server.urls()), sorted([
            self.chunk_url("306", "0/1/2"), self.chunk_url("306", "1/0/1"),
            self.chunk_url("343", "1/1/0")]))

    def test_cli_exit_codes(self):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), \
                mock.patch.object(fr.requests, "Session", no_session):
            self.assertEqual(fr.main([str(self.root), "--offline"]), 1)
        self.assertIn("missing in offline mode", err.getvalue())
        self.place_sources()
        for rel in self.fx.files:
            if rel.startswith("ct/") and not rel.endswith(".zarray"):
                self.fx.place(rel)
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()), \
                mock.patch.object(fr.requests, "Session", no_session):
            self.assertEqual(fr.main([str(self.root), "--offline"]), 0)
        self.assertEqual(json.loads(out.getvalue())["counts"]["ct/343"], {"present": 1, "downloaded": 0})


class TestOffline(Base):
    def test_offline_missing_is_refused_without_network_or_writes(self):
        before = self.snapshot()
        with self.assertRaisesRegex(fr.Refusal, "18 file\\(s\\) missing in offline mode"):
            self.run_replay(offline=True, factory=no_session)
        self.assertEqual(self.snapshot(), before)  # no lock, no partial folder, no directories

    def test_network_blocked_and_restored(self):
        originals = (socket.socket.connect, socket.socket.connect_ex, socket.getaddrinfo,
                     socket.create_connection)
        with fr.network_blocked():
            with self.assertRaises(fr.Refusal):
                socket.create_connection(("127.0.0.1", 9))
            with self.assertRaises(fr.Refusal):
                socket.getaddrinfo("localhost", 80)
            with socket.socket() as sock, self.assertRaises(fr.Refusal):
                sock.connect(("127.0.0.1", 9))
        self.assertEqual((socket.socket.connect, socket.socket.connect_ex, socket.getaddrinfo,
                          socket.create_connection), originals)

    def test_offline_detects_corruption(self):
        self.place_sources()
        for rel in self.fx.files:
            if rel.startswith("ct/"):
                self.fx.place(rel)
        rel = "ct/343/1/1/0"
        bad = bytearray(self.fx.files[rel])
        bad[12345] ^= 1
        self.fx.place(rel, bytes(bad))
        with self.assertRaisesRegex(fr.Refusal, "does not match its pinned SHA-256"):
            self.run_replay(offline=True, factory=no_session)
        self.assertEqual((self.root / rel).read_bytes(), bytes(bad))


class TestNetworkRefusals(Base):
    def setUp(self):
        super().setUp()
        self.rel = "raw/306/carrier.npz"
        self.url = self.source_url(self.rel)
        self.data = self.fx.files[self.rel]

    def assert_refused(self, pattern, response, calls=1):
        self.server.overrides[self.url] = [response]
        with self.assertRaisesRegex(fr.Refusal, pattern):
            self.run_replay()
        self.assertFalse(os.path.lexists(self.root / self.rel))
        self.assertEqual(self.server.urls().count(self.url), calls)
        self.assertFalse(any(u.startswith(fr.ct_fetch.HOST) and not u.endswith(".zarray")
                             for u in self.server.urls()))  # no chunk requested

    def test_redirect_refused(self):
        self.assert_refused("HTTP 302", FakeResponse(302, b"", {"Location": "https://example.invalid/x"}))
        self.assertEqual(self.partials(), [])

    def test_not_found_refused(self):
        self.assert_refused("HTTP 404", FakeResponse(404, b"", {}))

    def test_wrong_content_length_refused(self):
        self.assert_refused("Content-Length", FakeResponse(200, self.data, {"Content-Length": "7"}))
        self.assertEqual(self.partials(), [])

    def test_encoded_response_refused(self):
        self.assert_refused("encoded", FakeResponse(
            200, self.data, {"Content-Length": str(len(self.data)), "Content-Encoding": "gzip"}))

    def test_oversize_body_refused_and_partial_kept(self):
        self.assert_refused("oversize", FakeResponse(200, self.data + b"x", {}))
        self.assertEqual(len(self.partials()), 1)

    def test_corrupt_body_refused_and_partial_kept(self):
        bad = bytes([self.data[0] ^ 1]) + self.data[1:]
        self.assert_refused("SHA-256 mismatch", FakeResponse(200, bad, {"Content-Length": str(len(bad))}))
        (part,) = self.partials()
        self.assertEqual(part.read_bytes(), bad)

    def test_transient_status_retried(self):
        self.server.overrides[self.url] = [FakeResponse(503), FakeResponse(429)]
        self.run_replay()
        self.assertEqual(self.server.urls().count(self.url), 3)
        self.assertEqual(self.sleeps, [2, 4])
        self.assertEqual((self.root / self.rel).read_bytes(), self.data)

    def test_short_read_retried_and_partial_kept(self):
        short = FakeResponse(200, self.data[:100], {"Content-Length": str(len(self.data))})
        self.server.overrides[self.url] = [short]
        summary = self.run_replay()
        self.assertEqual((self.root / self.rel).read_bytes(), self.data)
        (part,) = self.partials()
        self.assertEqual(part.read_bytes(), self.data[:100])
        self.assertEqual(summary["partials_left_this_run"], [str(part)])

    def test_connection_errors_give_up_after_limit(self):
        def broken(url):
            raise fr.requests.ConnectionError("reset")
        self.server.overrides[self.url] = [broken] * fr.ATTEMPTS
        with self.assertRaisesRegex(fr.Refusal, "giving up after"):
            self.run_replay()
        self.assertEqual(self.server.urls().count(self.url), fr.ATTEMPTS)
        self.assertFalse((self.root / self.rel).exists())

    def test_missing_chunk_is_not_zero_filled(self):
        self.place_sources()
        url = self.chunk_url("306", "0/1/2")
        self.server.overrides[url] = [FakeResponse(404, b"<Error><Code>NoSuchKey</Code></Error>")]
        with self.assertRaisesRegex(fr.Refusal, "HTTP 404"):
            self.run_replay()
        self.assertFalse((self.root / "ct/306/0/1/2").exists())

    def test_chunk_etag_substitution_refused(self):
        self.place_sources()
        url = self.chunk_url("343", "1/1/0")
        data = self.fx.by_url[url]
        self.server.overrides[url] = [FakeResponse(
            200, data, {"Content-Length": str(SIZE), "ETag": '"' + "0" * 32 + '"'})]
        with self.assertRaisesRegex(fr.Refusal, "substitution"):
            self.run_replay()
        self.assertFalse((self.root / "ct/343/1/1/0").exists())

    def test_chunk_without_content_length_refused(self):
        self.place_sources()
        url = self.chunk_url("306", "0/0/0")
        self.server.overrides[url] = [FakeResponse(
            200, self.fx.by_url[url], {"ETag": f'"{self.fx.etags[url]}"'})]
        with self.assertRaisesRegex(fr.Refusal, "missing Content-Length"):
            self.run_replay()


class TestLocalRefusals(Base):
    def test_existing_wrong_file_preserved(self):
        rel = "raw/343/w047_R5B2_z9500-11000.tifxyz/x.tif"
        for bad in (b"short", bytes(len(self.fx.files[rel]))):
            with self.subTest(size=len(bad)):
                self.fx.place(rel, bad)
                with self.assertRaisesRegex(fr.Refusal, "preserved"):
                    self.run_replay()
                self.assertEqual((self.root / rel).read_bytes(), bad)
                self.assertNotIn(self.source_url(rel), self.server.urls())

    def test_symlinked_file_refused(self):
        outside = self.root.parent / "outside.npz"
        outside.write_bytes(self.fx.files["raw/306/carrier.npz"])
        (self.root / "raw/306").mkdir(parents=True)
        (self.root / "raw/306/carrier.npz").symlink_to(outside)
        with self.assertRaisesRegex(fr.Refusal, "symlink"):
            self.run_replay()
        self.assertTrue((self.root / "raw/306/carrier.npz").is_symlink())

    def test_symlinked_directory_refused(self):
        elsewhere = self.root.parent / "elsewhere"
        elsewhere.mkdir()
        (self.root / "raw").symlink_to(elsewhere, target_is_directory=True)
        with self.assertRaisesRegex(fr.Refusal, "symlink"):
            self.run_replay()
        self.assertEqual(list(elsewhere.iterdir()), [])

    def test_symlinked_root_and_control_file_refused(self):
        link = self.root.parent / "link"
        link.symlink_to(self.root, target_is_directory=True)
        with self.assertRaisesRegex(fr.Refusal, "ROOT must not be a symlink"):
            fr.replay(link, True)
        real = self.root.parent / "real-ct.json"
        os.replace(self.root / "343-ct.json", real)
        (self.root / "343-ct.json").symlink_to(real)
        with self.assertRaisesRegex(fr.Refusal, "symlink"):
            self.run_replay(offline=True, factory=no_session)

    def test_root_must_be_separate_from_script_folder(self):
        with self.assertRaisesRegex(fr.Refusal, "separate folder"):
            fr.checked_root(fr.HERE)

    def test_concurrent_run_refused(self):
        with open(self.root / fr.LOCK_FILE, "a") as held:
            fcntl.flock(held, fcntl.LOCK_EX)
            with self.assertRaisesRegex(fr.Refusal, "lock"):
                self.run_replay()
        self.assertEqual(self.server.calls, [])

    def test_safe_parts(self):
        for bad in ("", "/abs", "a//b", "a/./b", "../x", "a/..", "a\\b", "a/b c", "a/é", None, 3):
            with self.subTest(bad=bad), self.assertRaises(fr.Refusal):
                fr.safe_parts(bad)
        self.assertEqual(fr.safe_parts("ct/306/.zarray"), ["ct", "306", ".zarray"])

    def test_publish_never_overwrites(self):
        rel = "raw/306/track.npz"
        item = next(i for i in fr.source_items(self.fx.sources) if i.rel == rel)
        replayer = fr.Replayer(self.root, False, self.server.factory, 1, self.sleeps.append, self.logs.append)
        dest = fr.local_path(self.root, rel, create=True)
        dest.write_bytes(b"different")
        part = self.root / fr.PARTIAL_DIR / "x.part"
        part.write_bytes(self.fx.files[rel])
        replayer.partials.append(part)
        with self.assertRaisesRegex(fr.Refusal, "preserved"):
            replayer.publish(part, dest, item)
        self.assertEqual(dest.read_bytes(), b"different")
        self.assertTrue(part.exists())


class TestManifestRefusals(Base):
    def tampered_sources(self, change):
        rows = json.loads(json.dumps(self.fx.sources))
        change(rows)
        return rows

    def test_sources_tampering_refused_before_any_request(self):
        raw = [i for i, row in enumerate(self.fx.sources) if row["path"].startswith("raw/306/")][0]
        cases = {
            "other commit": lambda r: r[raw].update(url=r[raw]["url"].replace(
                "7e40c10c231b8ebe4c9ce6dbc92e4f931bee1ab3", "0" * 40)),
            "other host": lambda r: r[0].update(url=r[0]["url"].replace(
                "vesuvius-challenge-open-data.s3", "example.s3")),
            "traversal": lambda r: r[0].update(path="raw/306/../306/carrier.npz"),
            "unknown path": lambda r: r[0].update(path="raw/306/extra.npz"),
            "mismatched url tail": lambda r: r[0].update(url=r[1]["url"]),
            "extra record": lambda r: r.append(dict(r[0])),
            "duplicate": lambda r: r.__setitem__(1, dict(r[0])),
            "bad hash": lambda r: r[0].update(sha256="XYZ"),
            "bad size": lambda r: r[0].update(bytes=True),
            "extra field": lambda r: r[0].update(note="x"),
            "query string": lambda r: r[0].update(url=r[0]["url"] + "?x=1"),
        }
        for name, change in cases.items():
            with self.subTest(name):
                self.fx.write("sources.json", self.tampered_sources(change))
                with self.assertRaises(fr.Refusal):
                    self.run_replay()
                self.assertEqual(self.server.calls, [])
        self.fx.write("sources.json", self.fx.sources)

    def test_ct_manifest_tampering_refused_before_chunk_requests(self):
        self.place_sources()
        cases = {
            "zero fill": lambda r: r[0].update(zero_fill=True),
            "other url": lambda r: r[0].update(url=r[0]["url"].replace("/0/0/0", "/0/0/1")),
            "path traversal": lambda r: r[0].update(path="ct/306/../306/0/0/0"),
            "wrong bytes": lambda r: r[0].update(bytes=SIZE - 1),
            "bad etag": lambda r: r[0].update(etag=""),
            "bad hash": lambda r: r[0].update(sha256="0" * 63),
            "extra field": lambda r: r[0].update(note="x"),
            "reordered": lambda r: r.reverse(),
            "substituted chunk": lambda r: r[0].update(path="ct/306/1/1/1", url=r[0]["url"][:-5] + "1/1/1"),
        }
        for name, change in cases.items():
            with self.subTest(name):
                rows = json.loads(json.dumps(self.fx.ct["306"]))
                change(rows)
                self.fx.write("306-ct.json", rows)
                with self.assertRaises(fr.Refusal):
                    self.run_replay()
                self.assertFalse(any(u.startswith(fr.PREFIXES["ct/306/"]) for u in self.server.urls()))
        self.fx.write("306-ct.json", self.fx.ct["306"][:-1])
        with self.assertRaisesRegex(fr.Refusal, "exactly 3 records"):
            self.run_replay()

    def test_pinned_chunk_count_enforced(self):
        self.place_sources()
        with mock.patch.dict(fr.EXPECTED_CHUNKS, {"306": 4065}):
            with self.assertRaisesRegex(fr.Refusal, "4065"):
                self.run_replay()
        self.assertEqual(self.server.calls, [])

    def test_bad_zarray_rejected_by_plan(self):
        self.place_sources()
        self.fx.write("306-keys.json", ["0/0/0", "9/0/0", "0/1/2"])  # chunk outside the shape
        with self.assertRaisesRegex(fr.Refusal, "ct_fetch.plan rejected 306"):
            self.run_replay()
        self.assertEqual(self.server.calls, [])


if __name__ == "__main__":
    unittest.main()
