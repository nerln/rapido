"""Offline tests for rapido.fetch; the network is mocked."""
import hashlib
import io
import json
import os
import tempfile
import unittest
import urllib.error
import urllib.request
from unittest import mock

from rapido import fetch

SURF = {"name": "S", "key": "P/segments/x/v.zarr", "shape": [1, 1, 1]}
DATA = {".zarray": b'{"chunks":[1]}', "0/0/0": b"abc", "0/1/0": b"defg"}


def sha(b):
    return hashlib.sha256(b).hexdigest()


class Resp(io.BytesIO):
    def __init__(self, body, url, cl=True):
        super().__init__(body)
        self.headers = {"Content-Length": str(len(body))} if cl else {}
        self._url = url

    def geturl(self):
        return self._url


class FetchTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = os.path.join(self.tmp.name, "data")
        os.makedirs(self.dir)
        self.man = os.path.join(self.tmp.name, "m.json")
        self.write_manifest({k: sha(v) for k, v in DATA.items()})
        self.urls = []
        self.fail = {}
        p = mock.patch.object(fetch, "_open", self.fake_open)
        p.start()
        self.addCleanup(p.stop)

    def write_manifest(self, files):
        with open(self.man, "w") as f:
            json.dump({"files": files}, f)

    def fake_open(self, url, timeout):
        self.urls.append(url)
        rel = url.split("/0/", 1)[1]
        if self.fail.get(rel):
            raise self.fail[rel].pop(0) if isinstance(self.fail[rel], list) else self.fail[rel]
        self.assertTrue(url.startswith(fetch.BASE + "P/segments/x/v.zarr/0/"))
        return Resp(DATA[rel], url)

    def run_proc(self, **kw):
        kw.setdefault("backoff", 0)
        return fetch.process(SURF, self.man, self.dir, False, **kw)

    def level0(self, *p):
        return os.path.join(self.dir, "S.zarr", "0", *p)

    def test_fetch_and_resume(self):
        self.assertEqual(self.run_proc(), (0, 3))
        for k, v in DATA.items():
            with open(self.level0(*k.split("/")), "rb") as f:
                self.assertEqual(f.read(), v)
        with open(os.path.join(self.dir, "S.zarr", ".zgroup")) as f:
            self.assertEqual(json.load(f), {"zarr_format": 2})
        n = len(self.urls)
        self.assertEqual(self.run_proc(), (3, 0))
        self.assertEqual(len(self.urls), n)
        self.assertEqual(fetch.process(SURF, self.man, self.dir, True), (3, 0))

    def test_resume_partial(self):
        self.run_proc()
        os.unlink(self.level0("0", "1", "0"))
        self.urls.clear()
        self.assertEqual(self.run_proc(), (2, 1))
        self.assertEqual(len(self.urls), 1)

    def test_verify_only_offline_missing(self):
        with self.assertRaises(fetch.FetchError):
            fetch.process(SURF, self.man, self.dir, True)
        self.assertEqual(self.urls, [])
        self.assertFalse(os.path.exists(os.path.join(self.dir, "S.zarr")))

    def test_unexpected_local_file(self):
        self.run_proc()
        os.makedirs(self.level0("0", "9"))
        with open(self.level0("0", "9", "9"), "wb") as f:
            f.write(b"x")
        with self.assertRaisesRegex(fetch.FetchError, "unexpected"):
            self.run_proc()
        with self.assertRaises(fetch.FetchError):
            fetch.process(SURF, self.man, self.dir, True)

    def test_existing_corrupt_not_overwritten(self):
        self.run_proc()
        with open(self.level0("0", "0", "0"), "wb") as f:
            f.write(b"bad")
        with self.assertRaises(fetch.FetchError):
            self.run_proc()
        with open(self.level0("0", "0", "0"), "rb") as f:
            self.assertEqual(f.read(), b"bad")

    def test_symlink_refused(self):
        self.run_proc()
        os.symlink(self.level0("0", "0", "0"), self.level0("link"))
        with self.assertRaisesRegex(fetch.FetchError, "symlink"):
            self.run_proc()

    def test_checksum_mismatch(self):
        self.write_manifest({k: sha(b"other") for k in DATA})
        with self.assertRaisesRegex(fetch.FetchError, "checksum"):
            self.run_proc()
        self.assertFalse(os.path.exists(self.level0("0", "0", "0")))

    def test_oversize(self):
        with self.assertRaisesRegex(fetch.FetchError, "exceeds"):
            self.run_proc(max_bytes=2)
        with mock.patch.object(fetch, "_open", lambda u, t: Resp(b"abcdef", u, cl=False)):
            with self.assertRaisesRegex(fetch.FetchError, "exceeds"):
                fetch.download("https://h/x", sha(b"abcdef"), max_bytes=3)

    def test_non_https_final_url(self):
        with mock.patch.object(fetch, "_open", lambda u, t: Resp(b"abc", "http://evil/x")):
            with self.assertRaisesRegex(fetch.FetchError, "HTTPS"):
                fetch.download("https://h/x", sha(b"abc"))

    def test_redirect_handler(self):
        h = fetch._HttpsOnly()
        req = urllib.request.Request("https://h/x")
        with self.assertRaisesRegex(fetch.FetchError, "non-HTTPS"):
            h.redirect_request(req, None, 302, "Found", {}, "http://h/y")
        self.assertIsNotNone(h.redirect_request(req, None, 302, "Found", {}, "https://h/y"))

    def test_retry_transient(self):
        self.fail["0/0/0"] = [urllib.error.URLError("boom"), TimeoutError()]
        self.assertEqual(self.run_proc(), (0, 3))
        self.assertEqual(sum(u.endswith("/0/0/0/0") for u in self.urls), 3)

    def test_retry_exhausted_and_404(self):
        self.fail["0/0/0"] = urllib.error.URLError("down")
        with self.assertRaises(fetch.FetchError):
            self.run_proc(retries=1)
        self.fail["0/0/0"] = urllib.error.HTTPError("u", 404, "nf", {}, None)
        self.urls.clear()
        with self.assertRaisesRegex(fetch.FetchError, "404"):
            self.run_proc(threads=1)
        self.assertEqual(sum(u.endswith("/0/0/0/0") for u in self.urls), 1)

    def test_unsafe_manifest_keys(self):
        for bad in ("../x", "/abs", "a//b", "a/../b", "a\\b", "", "./a", "a/."):
            self.write_manifest({bad: sha(b"x")})
            with self.assertRaises(fetch.FetchError, msg=bad):
                fetch.load_manifest(self.man)
        self.write_manifest({"a": sha(b"x"), "a/b": sha(b"y")})
        with self.assertRaises(fetch.FetchError):
            fetch.load_manifest(self.man)
        self.write_manifest({"a": "nothex"})
        with self.assertRaises(fetch.FetchError):
            fetch.load_manifest(self.man)

    def test_unsafe_surface(self):
        for s in ({"name": "../x", "key": "k"}, {"name": "S", "key": "a/../b"}):
            with self.assertRaises(fetch.FetchError):
                fetch.process(s, self.man, self.dir, False)

    def test_bad_zgroup_not_overwritten(self):
        os.makedirs(os.path.join(self.dir, "S.zarr"))
        with open(os.path.join(self.dir, "S.zarr", ".zgroup"), "w") as f:
            f.write("{}")
        with self.assertRaises(fetch.FetchError):
            self.run_proc()


if __name__ == "__main__":
    unittest.main()
