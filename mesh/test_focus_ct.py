"""CPU unittests for focus_ct on synthetic zarr fixtures with fake HTTP responses (no network)."""
import hashlib
import json
import os
import tempfile
import threading
import time
import unittest
from unittest import mock

import numpy as np
import requests
from numcodecs import Blosc

import focus_ct as F

SIZE = F.SIZE
SHAPE = [200, 300, 130]          # grid 2 x 3 x 2, partial edge chunks
HOST = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
URL = HOST + "PHercTest/volumes/20990101000000-1.000um-test.zarr/0"


def meta(compressor=None, **over):
    m = dict(chunks=[128] * 3, compressor=compressor, dimension_separator="/", dtype="|u1",
             fill_value=0, filters=None, order="C", shape=SHAPE, zarr_format=2)
    m.update(over)
    return json.dumps(m).encode()


def blosc(clevel=5):
    return dict(blocksize=0, clevel=clevel, cname="zstd", id="blosc", shuffle=1)


def chunk(seed, noisy=False):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256 if noisy else 4, SIZE, dtype=np.uint8).tobytes()


def compress(raw, clevel=5):
    return bytes(Blosc(cname="zstd", clevel=clevel, shuffle=Blosc.SHUFFLE).encode(
        np.frombuffer(raw, np.uint8)))


def write_store(root, chunks, clevel=None, zarray=None):
    os.makedirs(root, exist_ok=True)
    with open(os.path.join(root, ".zarray"), "wb") as f:
        f.write(zarray if zarray is not None else meta(None if clevel is None else blosc(clevel)))
    for key, raw in chunks.items():
        path = os.path.join(root, *key.split("/"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(raw if clevel is None else compress(raw, clevel))


def sha(b):
    return hashlib.sha256(b).hexdigest()


class FakeResponse:
    def __init__(self, status, body=b"", headers=None):
        self.status_code, self.body, self.headers = status, body, headers or {}

    def iter_content(self, n):
        for i in range(0, len(self.body), n):
            yield self.body[i:i + n]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeServer:
    """Serves url -> bytes with S3-like headers; `special` overrides url -> list of responses."""

    def __init__(self, objects, delay=0.0):
        self.objects, self.special, self.delay = dict(objects), {}, delay
        self.calls, self.lock, self.active, self.peak = [], threading.Lock(), 0, 0

    def session(self):
        server = self

        class Session:
            def get(self, url, **kw):
                assert kw["stream"] is True and kw["allow_redirects"] is False
                assert kw["timeout"] == F.TIMEOUT and kw["headers"]["Accept-Encoding"] == "identity"
                with server.lock:
                    server.calls.append(url)
                    server.active += 1
                    server.peak = max(server.peak, server.active)
                try:
                    time.sleep(server.delay)
                    return server.respond(url)
                finally:
                    with server.lock:
                        server.active -= 1
        return Session()

    def respond(self, url):
        if self.special.get(url):
            return self.special[url].pop(0)
        if url not in self.objects:
            return FakeResponse(404, b"<Error><Code>NoSuchKey</Code></Error>")
        return ok(self.objects[url])

    def chunk_calls(self):
        return [u for u in self.calls if not u.endswith(".zarray")]


def ok(body, **headers):
    h = {"Content-Length": str(len(body)), "ETag": '"%s"' % hashlib.md5(body).hexdigest()}
    h.update(headers)
    return FakeResponse(200, body, h)


def remote(chunks, clevel=5, zarray=None):
    objs = {URL + "/.zarray": zarray if zarray is not None else
            meta(None if clevel is None else blosc(clevel))}
    for k, raw in chunks.items():
        objs[f"{URL}/{k}"] = raw if clevel is None else compress(raw, clevel)
    return FakeServer(objs)


class Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name
        patch = mock.patch.object(F, "RETRY_DELAY", 0.0)
        patch.start()
        self.addCleanup(patch.stop)

    def serve(self, server):
        patch = mock.patch.object(F, "make_session", server.session)
        patch.start()
        self.addCleanup(patch.stop)
        return server

    def no_paths(self, report):
        text = json.dumps(report)
        self.assertNotIn(self.tmp, text)
        self.assertNotIn(os.path.realpath(self.tmp), text)


class TestLocal(Base):
    def test_raw_memmap_and_report(self):
        data = {"0/0/0": chunk(1), "1/2/1": chunk(2)}
        root = os.path.join(self.tmp, "ct.zarr", "0")
        write_store(root, data)
        src = F.LocalCT(root)
        self.assertEqual(src.shape, (200, 300, 130))
        self.assertEqual(src([]), {})
        got = src(["1/2/1", "0/0/0", "1/2/1"])
        self.assertEqual(sorted(got), ["0/0/0", "1/2/1"])
        for k, arr in got.items():
            self.assertIsInstance(arr, np.memmap)
            self.assertEqual((arr.dtype, arr.shape), (np.uint8, (SIZE,)))
            self.assertFalse(arr.flags.writeable)
            self.assertEqual(arr.tobytes(), data[k])
        src(["0/0/0"])
        rep = src.report()
        self.assertEqual(rep["chunks"], 2)
        self.assertEqual(rep["raw_bytes"], 2 * SIZE)
        self.assertEqual(rep["network_bytes"], 0)
        self.assertEqual(rep["metadata_sha256"], sha(meta()))
        self.assertEqual(rep["content"], {k: sha(v) for k, v in data.items()})
        self.assertNotIn("url", rep)
        self.no_paths(rep)
        self.assertEqual(F.LocalCT(root).report()["chunks"], 0)  # counters per instance

    def test_blosc_clevels_exact(self):
        for clevel in (0, 1, 5, 9):
            data = {"0/1/0": chunk(clevel), "1/0/1": chunk(clevel + 10, noisy=True)}
            root = os.path.join(self.tmp, f"c{clevel}")
            write_store(root, data, clevel=clevel)
            got = F.LocalCT(root)(list(data))
            for k in data:
                self.assertEqual(got[k].tobytes(), data[k])
                self.assertFalse(got[k].flags.writeable)

    def test_partial_store_and_bad_keys(self):
        root = os.path.join(self.tmp, "s")
        write_store(root, {"0/0/0": chunk(1)})
        src = F.LocalCT(root)
        for key in ("0/0/1", "1/2/1"):
            with self.assertRaisesRegex(ValueError, "missing"):
                src([key])
        for key in ("2/0/0", "0/3/0", "0/0/2", "00/0/0", "0/0", "0/0/0/", " 0/0/0", "0.0.0",
                    "0\\0\\0", "-1/0/0", "+0/0/0", "0/0/0\n", "٠/0/0", 0, None, b"0/0/0"):
            with self.assertRaises(ValueError, msg=repr(key)):
                src([key])
        with self.assertRaises(ValueError):
            src("0/0/0")
        self.assertEqual(src.report()["chunks"], 0)

    def test_rejects_bad_metadata(self):
        bad = [meta(chunks=[64] * 3), meta(chunks=[128.0] * 3), meta(dtype="<u2"), meta(dtype="|i1"),
               meta(order="F"), meta(fill_value=None), meta(fill_value=1), meta(fill_value=0.0),
               meta(fill_value=False), meta(filters=[{"id": "delta"}]), meta(dimension_separator="."),
               meta(zarr_format=3), meta(shape=[10, 10]), meta(shape=[0, 1, 1]), meta(shape=[1.0, 1, 1]),
               meta(compressor=dict(blosc(), cname="lz4")), meta(compressor=dict(blosc(), shuffle=2)),
               meta(compressor=dict(blosc(), blocksize=4096)), meta(compressor=dict(blosc(), clevel=10)),
               meta(compressor=dict(blosc(), clevel=True)), meta(compressor={"id": "zstd", "level": 1}),
               meta(extra=1), meta().replace(b'"order"', b'"order": "C", "order"'),
               meta(fill_value=float("nan")), b"not json", b"[]"]
        for i, z in enumerate(bad):
            root = os.path.join(self.tmp, f"b{i}")
            write_store(root, {}, zarray=z)
            with self.assertRaises(ValueError, msg=z):
                F.LocalCT(root)

    def test_rejects_bad_chunks(self):
        root = os.path.join(self.tmp, "raw")
        write_store(root, {"0/0/0": chunk(1)[:-1], "0/0/1": chunk(1) + b"\0"})
        src = F.LocalCT(root)
        for key in ("0/0/0", "0/0/1"):
            with self.assertRaises(ValueError):
                src([key])
        root = os.path.join(self.tmp, "blosc")
        write_store(root, {"0/0/0": chunk(1), "0/0/1": chunk(2), "0/1/0": chunk(3)}, clevel=5)
        good = compress(chunk(1))
        bitshuf = bytes(Blosc(cname="zstd", clevel=5, shuffle=Blosc.BITSHUFFLE).encode(
            np.frombuffer(chunk(1), np.uint8)))
        lz4 = bytes(Blosc(cname="lz4", clevel=5, shuffle=Blosc.SHUFFLE).encode(
            np.frombuffer(chunk(1), np.uint8)))
        small = compress(chunk(1)[:SIZE // 2])
        for i, blob in enumerate([good[:-7], good + b"\0", bitshuf, lz4, small, b"\2" * 15]):
            with open(os.path.join(root, "0", "0", "0"), "wb") as f:
                f.write(blob)
            with self.assertRaises(ValueError, msg=i):
                F.LocalCT(root)(["0/0/0"])

    @unittest.skipUnless(hasattr(os, "symlink"), "needs symlinks")
    def test_symlinks_refused(self):
        root = os.path.join(self.tmp, "s")
        write_store(root, {"0/0/0": chunk(1)})
        os.symlink(os.path.join(root, "0", "0", "0"), os.path.join(root, "0", "0", "1"))
        os.symlink(os.path.join(root, "0", "0"), os.path.join(root, "0", "1"))
        src = F.LocalCT(root)
        for key in ("0/0/1", "0/1/0"):
            with self.assertRaises(ValueError):
                src([key])
        src(["0/0/0"])

    def test_level0_and_url(self):
        group = os.path.join(self.tmp, "g.zarr")
        write_store(os.path.join(group, "1"), {})
        open(os.path.join(group, ".zgroup"), "w").close()
        with self.assertRaisesRegex(ValueError, "level 0"):
            F.LocalCT(os.path.join(group, "1"))
        with self.assertRaises(ValueError):
            F.LocalCT(URL)

    def test_change_fails_closed(self):
        root = os.path.join(self.tmp, "c")
        write_store(root, {"0/0/0": chunk(1), "0/0/1": chunk(2)})
        src = F.LocalCT(root)
        src(["0/0/0"])
        with open(os.path.join(root, "0", "0", "0"), "r+b") as f:
            f.write(b"\xff")
        with self.assertRaises(F.Changed):
            src(["0/0/0"])
        with self.assertRaisesRegex(ValueError, "closed"):
            src(["0/0/1"])
        src2 = F.LocalCT(root)
        with open(os.path.join(root, ".zarray"), "wb") as f:
            f.write(meta(shape=[256, 300, 130]))
        with self.assertRaises(F.Changed):
            src2(["0/0/1"])


class TestPublic(Base):
    def test_download_cache_and_report(self):
        data = {f"{z}/{y}/{x}": chunk(z * 9 + y * 3 + x, noisy=(x == 1))
                for z in range(2) for y in range(3) for x in range(2)}
        server = self.serve(remote(data))
        cache = os.path.join(self.tmp, "cache")
        src = F.PublicCT(URL + "/", cache)
        self.assertEqual(src.shape, (200, 300, 130))
        self.assertEqual(src([]), {})
        want = ["0/0/0", "1/2/1", "0/1/1"]
        got = src(want)
        self.assertEqual(sorted(server.chunk_calls()), sorted(f"{URL}/{k}" for k in want))
        for k in want:
            self.assertEqual(got[k].tobytes(), data[k])
            self.assertFalse(got[k].flags.writeable)
        net = sum(len(server.objects[f"{URL}/{k}"]) for k in want)
        rep = src.report()
        self.assertEqual((rep["chunks"], rep["raw_bytes"], rep["network_bytes"]), (3, 3 * SIZE, net))
        self.assertEqual(rep["url"], URL)
        self.assertEqual(rep["metadata_sha256"], sha(server.objects[URL + "/.zarray"]))
        self.assertEqual(rep["content"], {k: sha(data[k]) for k in sorted(want)})
        self.no_paths(rep)
        json.dumps(rep)

        n = len(server.calls)
        again = src(want + ["1/0/0"])
        self.assertEqual(server.calls[n:], [f"{URL}/1/0/0"])
        self.assertEqual(again["0/0/0"].tobytes(), data["0/0/0"])
        self.assertIsInstance(again["0/0/0"], np.memmap)

        n = len(server.calls)
        fresh = F.PublicCT(URL, cache)
        got = fresh(want)
        self.assertEqual(server.calls[n:], [URL + "/.zarray"])
        self.assertEqual(fresh.report()["network_bytes"], 0)
        self.assertEqual(fresh.report()["chunks"], 3)
        self.assertEqual(got["1/2/1"].tobytes(), data["1/2/1"])

        dirs = os.listdir(cache)
        self.assertEqual(len(dirs), 1)
        rec = json.load(open(os.path.join(cache, dirs[0], "receipts", "1", "2", "1.json")))
        self.assertEqual((rec["key"], rec["url"], rec["sha256"]), ("1/2/1", f"{URL}/1/2/1", sha(data["1/2/1"])))

    def test_raw_remote_store(self):
        data = {"0/0/0": chunk(3)}
        server = self.serve(remote(data, clevel=None))
        src = F.PublicCT(URL, os.path.join(self.tmp, "c"))
        self.assertEqual(src(["0/0/0"])["0/0/0"].tobytes(), data["0/0/0"])
        self.assertEqual(src.report()["network_bytes"], SIZE)
        self.assertEqual(len(server.chunk_calls()), 1)

    def test_cache_segregated_by_metadata(self):
        cache = os.path.join(self.tmp, "c")
        for clevel in (3, 7):
            self.serve(remote({"0/0/0": chunk(1)}, clevel=clevel))
            F.PublicCT(URL, cache)(["0/0/0"])
        self.assertEqual(len(os.listdir(cache)), 2)

    def test_url_policy(self):
        server = self.serve(remote({}))
        bad = [URL.replace("https://", "http://"), URL + "?x=1", URL + "#f", URL + "/1",
               URL[:-2], URL.replace("/0", "/1"), URL.replace(".com/", ".com:443/"),
               URL.replace("https://", "https://user:pw@"), URL.replace("vesuvius-challenge-open-data.s3.us-east-1",
               "vesuvius-challenge-open-data.s3.amazonaws"), URL.replace("PHercTest", "Other"),
               URL.replace("20990101000000-1.000um-test", ".."), URL.replace("volumes/", "volumes/../"),
               URL + "//", URL.replace("test.zarr", "te%2Fst.zarr"), URL + "\n", URL.upper(), None]
        for url in bad:
            with self.assertRaises(ValueError, msg=url):
                F.PublicCT(url, self.tmp)
        self.assertEqual(server.calls, [])

    def test_missing_and_bad_responses(self):
        good = compress(chunk(1))
        cases = {
            "404": [FakeResponse(404, b"<Error/>")],
            "redirect": [FakeResponse(301, b"", {"Location": URL + "/0/0/1"})],
            "forbidden": [FakeResponse(403, b"")],
            "etag": [ok(good, ETag='"%s"' % ("0" * 32))],
            "multipart": [ok(good, ETag='"%s-2"' % hashlib.md5(good).hexdigest())],
            "no-etag": [ok(good, ETag="")],
            "gzip": [ok(good, **{"Content-Encoding": "gzip"})],
            "oversize": [ok(good + b"\0" * (F.MAX_BLOB + 1 - len(good)))],
            "no-length": [ok(good, **{"Content-Length": ""})],
            "long-body": [FakeResponse(200, good + b"x", ok(good).headers)],
            "garbage": [ok(b"\0" * 1000)],
        }
        for name, responses in cases.items():
            server = self.serve(remote({}))
            cache = os.path.join(self.tmp, name)
            src = F.PublicCT(URL, cache)
            server.special[f"{URL}/0/0/0"] = list(responses)
            with self.assertRaises(ValueError, msg=name):
                src(["0/0/0"])
            rep = src.report()
            self.assertEqual((rep["chunks"], rep["network_bytes"]), (0, 0), msg=name)
            self.assertFalse(os.path.exists(os.path.join(cache, os.listdir(cache)[0], "chunks")), msg=name)

    def test_transient_retry_and_giving_up(self):
        data = {"0/0/0": chunk(1)}
        server = self.serve(remote(data))
        src = F.PublicCT(URL, os.path.join(self.tmp, "c"))
        blob = server.objects[f"{URL}/0/0/0"]
        short = FakeResponse(200, blob[:100], ok(blob).headers)
        server.special[f"{URL}/0/0/0"] = [FakeResponse(503), short]
        self.assertEqual(src(["0/0/0"])["0/0/0"].tobytes(), data["0/0/0"])
        self.assertEqual(src.report()["network_bytes"], len(blob))
        server.special[f"{URL}/0/0/1"] = [FakeResponse(503)] * F.ATTEMPTS
        with self.assertRaises(RuntimeError):
            src(["0/0/1"])

        def boom(*a, **k):
            raise requests.ConnectionError("down")
        server.special[f"{URL}/0/1/0"] = []
        with mock.patch.object(server, "respond", boom), self.assertRaises(RuntimeError):
            src(["0/1/0"])

    def test_never_overwrites_cache(self):
        data = {"0/0/0": chunk(1)}
        self.serve(remote(data))
        cache = os.path.join(self.tmp, "c")
        src = F.PublicCT(URL, cache)
        store = os.path.join(cache, os.listdir(cache)[0])
        os.makedirs(os.path.join(store, "chunks", "0", "0"))
        partial = os.path.join(store, "chunks", "0", "0", "0")
        with open(partial, "wb") as f:
            f.write(b"partial")
        with self.assertRaisesRegex(ValueError, "preserved"):
            src(["0/0/0"])
        self.assertEqual(open(partial, "rb").read(), b"partial")
        os.rename(partial, partial + ".aside")
        self.assertEqual(src(["0/0/0"])["0/0/0"].tobytes(), data["0/0/0"])

        with open(partial, "r+b") as f:     # corrupt a receipted chunk, then reopen
            f.write(b"\xff")
        before = open(partial, "rb").read()
        with self.assertRaises(F.Changed):
            src(["0/0/0"])
        with self.assertRaisesRegex(ValueError, "preserved"):
            F.PublicCT(URL, cache)(["0/0/0"])
        self.assertEqual(open(partial, "rb").read(), before)

    def test_at_most_four_workers_and_only_requested(self):
        data = {f"{z}/{y}/{x}": chunk(z * 9 + y * 3 + x)
                for z in range(2) for y in range(3) for x in range(2)}
        server = self.serve(remote(data))
        server.delay = 0.02
        src = F.PublicCT(URL, os.path.join(self.tmp, "c"))
        keys = sorted(data)[:10]
        got = src(keys)
        self.assertLessEqual(server.peak, 4)
        self.assertGreater(server.peak, 1)
        self.assertEqual(sorted(server.chunk_calls()), sorted(f"{URL}/{k}" for k in keys))
        self.assertTrue(all(got[k].tobytes() == data[k] for k in keys))

    def test_metadata_must_verify(self):
        server = self.serve(remote({}))
        server.special[URL + "/.zarray"] = [ok(meta(blosc()), ETag='"%s"' % ("f" * 32))]
        with self.assertRaises(ValueError):
            F.PublicCT(URL, self.tmp)
        server.special[URL + "/.zarray"] = [ok(meta(dtype="<u2"))]
        with self.assertRaises(ValueError):
            F.PublicCT(URL, self.tmp)

    def test_session_policy(self):
        s = F.make_session()
        self.assertFalse(s.trust_env)
        self.assertEqual(s.max_redirects, 0)
        self.assertIs(s.verify, True)
        s.close()


if __name__ == "__main__":
    unittest.main()
