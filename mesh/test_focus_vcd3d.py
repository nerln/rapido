"""Offline tests for focus_vcd3d.py on a synthetic shard. No network, no scan, no weights.

    python -m unittest -v test_focus_vcd3d
"""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
import vc_delta3d

import focus_vcd3d as fv
from focus import Focus, TILE
from focus_ct import Changed

URL = ("https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0000/volumes/"
       "20260101000000-8.640um-test-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0")
META = dict(shape=[1024, 1024, 1024], data_type="uint8", fill_value=0, attributes={}, zarr_format=3,
            node_type="array", storage_transformers=[],
            chunk_grid=dict(name="regular", configuration=dict(chunk_shape=[1024] * 3)),
            chunk_key_encoding=dict(name="default", configuration=dict(separator="/")),
            codecs=[dict(name="sharding_indexed", configuration=dict(
                chunk_shape=[64] * 3, index_location="end",
                codecs=[dict(name="bytes"), dict(name="vc-delta3d", configuration=dict(predictor="fast", quant=1))],
                index_codecs=[dict(name="bytes", configuration=dict(endian="little")), dict(name="crc32c")]))])
SPAN = 4            # the synthetic data fill cubes 0..3 on each axis, 256 voxels


def volume():
    """Smooth but uneven uint8 field, 256 voxels on a side, with one cube of zeros."""
    z, y, x = np.meshgrid(*[np.arange(64 * SPAN, dtype=np.float32)] * 3, indexing="ij")
    a = 120 + 60 * np.sin(z / 9) * np.cos(y / 13) + 40 * np.sin((x + y) / 17)
    a += np.random.default_rng(3).normal(0, 4, a.shape).astype(np.float32)
    a = np.clip(a, 1, 255).astype(np.uint8)
    a[64:128, 0:64, 192:256] = 0
    return a


class Bucket:
    """Stands in for the public bucket: one zarr.json and one shard."""

    def __init__(self, vol, meta=META):
        body, index = bytearray(), np.full((16, 16, 16, 2), fv.EMPTY, "<u8")
        for c in np.ndindex(SPAN, SPAN, SPAN):
            cube = vol[tuple(slice(64 * n, 64 * n + 64) for n in c)]
            if cube.any():
                blob = vc_delta3d.compress(cube.tobytes(), 64, 64, 64, 1)
                index[c] = len(body), len(blob)
                body += blob
        raw = index.tobytes()
        self.shard = bytes(body) + raw + fv.crc32c(raw).to_bytes(4, "little")
        self.meta, self.etag, self.calls = json.dumps(meta).encode(), '"' + "a" * 32 + '-3"', []

    def fetch(self, session, url, limit):
        assert url == URL + "/zarr.json"
        return self.meta

    def ranged(self, session, url, header, limit, etag=None):
        if url != URL + "/c/0/0/0":
            raise ValueError(f"HTTP 404 for a range of {url}")
        if etag not in (None, self.etag):
            raise Changed(f"{url} changed during the session")
        a, b = header.removeprefix("bytes=").split("-")
        total = len(self.shard)
        first, last = (total - int(b), total - 1) if a == "" else (int(a), int(b))
        self.calls.append((first, last))
        return self.shard[first:last + 1], first, total, self.etag


class Case(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vol = volume()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.bucket = Bucket(self.vol)
        for name in ("fetch", "ranged"):
            patch = mock.patch.object(fv, name, getattr(self.bucket, name))
            patch.start()
            self.addCleanup(patch.stop)

    def open(self):
        return fv.PublicVcd3d(URL, self.tmp.name)

    def block(self, key):
        return self.vol[tuple(slice(128 * int(n), 128 * int(n) + 128) for n in key.split("/"))]


class Provider(Case):
    def test_crc32c_reference_value(self):
        self.assertEqual(fv.crc32c(b"123456789"), 0xE3069283)

    def test_whole_blocks_equal_the_scan(self):
        keys = ["0/0/0", "0/0/1", "1/1/0"]
        got = self.open()(keys)
        for k in keys:
            np.testing.assert_array_equal(got[k].reshape((128,) * 3), self.block(k))
            self.assertFalse(got[k].flags.writeable)

    def test_only_the_wanted_cubes_are_fetched(self):
        source = self.open()
        got = source(["0/0/0"], ["0/1/1"])["0/0/0"].reshape((128,) * 3)
        want = np.zeros_like(got)
        want[:64, 64:, 64:] = self.block("0/0/0")[:64, 64:, 64:]
        np.testing.assert_array_equal(got, want)
        first, last = self.bucket.calls[-1]
        self.assertEqual(last - first + 1, source.weigh(["0/1/1"]))
        self.assertEqual(source.report()["chunks"], 1)

    def test_an_empty_cube_is_zero_and_costs_nothing(self):
        source = self.open()
        self.assertEqual(source.weigh(["1/0/3"]), 0)
        self.assertFalse(source(["0/0/1"], ["1/0/3"])["0/0/1"].any())
        self.assertEqual(len(self.bucket.calls), 1)          # the index alone

    def test_the_cache_needs_no_network(self):
        first = self.open()(["0/1/0"])["0/1/0"].copy()
        self.bucket.calls.clear()
        source = self.open()
        np.testing.assert_array_equal(source(["0/1/0"])["0/1/0"], first)
        self.assertEqual((self.bucket.calls, source.report()["network_bytes"]), ([], 0))

    def test_a_damaged_cache_file_is_refused_and_kept(self):
        self.open()(["0/0/0"], ["0/0/1"])
        path = next(Path(self.tmp.name).glob("*/cubes/0/0/1"))
        data = bytearray(path.read_bytes())
        data[10] ^= 1
        path.write_bytes(data)
        with self.assertRaisesRegex(ValueError, "damaged"):
            self.open()(["0/0/0"], ["0/0/1"])
        self.assertEqual(path.read_bytes(), bytes(data))

    def test_a_damaged_index_is_refused(self):
        shard = bytearray(self.bucket.shard)
        shard[-100] ^= 1
        self.bucket.shard = bytes(shard)
        with self.assertRaisesRegex(ValueError, "CRC-32C"):
            self.open()(["0/0/0"])

    def test_a_shard_that_changes_is_refused(self):
        source = self.open()
        source.weigh(["0/0/0"])
        self.bucket.etag = '"' + "b" * 32 + '-3"'
        with self.assertRaises(Changed):
            source(["0/0/0"])

    def test_a_missing_shard_is_never_filled(self):
        meta = copy.deepcopy(META)
        meta["shape"] = [2048, 1024, 1024]
        self.bucket.meta = json.dumps(meta).encode()
        with self.assertRaisesRegex(ValueError, "404"):
            self.open()(["8/0/0"])

    def test_lossy_and_other_layouts_are_refused(self):
        lossy, small, big = (copy.deepcopy(META) for _ in range(3))
        lossy["codecs"][0]["configuration"]["codecs"][1]["configuration"]["quant"] = 2
        small["codecs"][0]["configuration"]["chunk_shape"] = [32] * 3
        big["data_type"] = "uint16"
        for meta in (lossy, small, big):
            self.bucket.meta = json.dumps(meta).encode()
            with self.assertRaises(ValueError):
                self.open()

    def test_bad_keys_and_urls_are_refused(self):
        source = self.open()
        for keys, cubes in ((["8/0/0"], None), (["0/0"], None), (["0/0/0"], ["2/0/0"]), ("0/0/0", None)):
            with self.assertRaises(ValueError):
                source(keys, cubes)
        for url in (URL.replace(".vcd3d", ""), URL + "/c/0/0/0", URL.replace("https", "http"), URL[:-1] + "1"):
            with self.assertRaises(ValueError):
                fv.PublicVcd3d(url, self.tmp.name)


class Window(Case):
    """A tilted, curved surface read through Focus."""

    def setUp(self):
        super().setUp()
        v, u = np.meshgrid(np.arange(21, dtype=np.float32), np.arange(21, dtype=np.float32), indexing="ij")
        u, v = 40 + 8.5 * u, 40 + 8.5 * v
        xyz = np.stack([u, v, 128 + 25 * np.sin(u / 40) + 0.2 * v], -1).astype(np.float32)
        self.mesh = xyz, np.ones(xyz.shape[:2], np.uint8)

    def read(self, provider):
        forward = lambda t: torch.sigmoid(t.float().reshape(1, -1, TILE, TILE).mean(1))
        focus = Focus(self.mesh, (1024, 1024, 1024), provider, forward)
        return focus.read(20, 10, 300, 320), focus.plan(20, 10, 300, 320)

    def test_the_same_window_as_from_whole_blocks(self):
        plain = lambda keys: {k: self.block(k).reshape(-1).copy() for k in keys}
        (ink0, ct0, _), plan0 = self.read(plain)
        source = self.open()
        (ink1, ct1, _), plan1 = self.read(source)
        np.testing.assert_array_equal(ct1, ct0)
        np.testing.assert_array_equal(ink1, ink0)
        self.assertTrue(ct0.any())
        self.assertEqual(plan0["keys"], plan1["keys"])
        self.assertNotIn("cubes", plan0)
        self.assertLess(len(plan1["cubes"]), 8 * len(plan1["keys"]))
        self.assertLessEqual(set(source.report()["content"]), set(plan1["cubes"]))

    def test_the_renderer_never_reads_the_voxels_left_out(self):
        outer = self

        class Marked:
            """Whole blocks with 255 written wherever no wanted cube lies."""
            cube = 64

            def __call__(self, keys, cubes):
                out = {}
                wanted = {tuple(map(int, c.split("/"))) for c in cubes}
                for k in keys:
                    a = outer.block(k).copy()
                    b = [2 * int(n) for n in k.split("/")]
                    for d in np.ndindex(2, 2, 2):
                        if tuple(p + q for p, q in zip(b, d)) not in wanted:
                            a[tuple(slice(64 * n, 64 * n + 64) for n in d)] = 255
                    out[k] = a.reshape(-1)
                return out

        (ink0, ct0, _), _ = self.read(Marked())
        (ink1, ct1, _), _ = self.read(self.open())
        np.testing.assert_array_equal(ct1, ct0)
        np.testing.assert_array_equal(ink1, ink0)


if __name__ == "__main__":
    unittest.main()
