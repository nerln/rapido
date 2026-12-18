# SPDX-License-Identifier: MIT
"""Synthetic CPU tests for rapido.tilecache (fake model, tiny zarr; no checkpoint, no MPS)."""
import json
from pathlib import Path

import numpy as np
import unittest
import tempfile
import torch

from rapido import tilecache as tc

CALLS = []


def fake_loader(checkpoint, device):
    def model(x):
        CALLS.append(1)
        return torch.sigmoid(x.mean(dim=2)[:, 0] * 3)
    return model


def make_zarr(path, arr):
    import zarr
    g = zarr.open_group(str(path), mode="w")
    g.create_array("0", data=arr) if hasattr(g, "create_array") else g.create_dataset("0", data=arr)


def volume(seed=0, w=576):
    rng = np.random.default_rng(seed)
    v = rng.integers(1, 256, (tc.DEPTH_IN, 384, w), dtype=np.uint8)
    v[:, :, 384:] = 0  # right tile region empty except the overlap
    v[:, :, 192:384] = rng.integers(1, 256, (tc.DEPTH_IN, 384, 192), dtype=np.uint8)
    return v


def env(tmp_path):
    CALLS.clear()
    ck = tmp_path / "ck.bin"
    ck.write_bytes(b"weights-a")
    return tmp_path, ck


def go(tmp, ck, name, vol_path, cache="cache"):
    return tc.run(vol_path, ck, tmp / name, tmp / cache, load_model=fake_loader, device="cpu")


class CacheTest(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.tmp = Path(d.name)

    def test_populate_then_reuse_identical_tiff(self):
        tmp_path = self.tmp
        tmp, ck = env(tmp_path)
        make_zarr(tmp / "v.zarr", volume())
        r1 = go(tmp, ck, "a.tif", tmp / "v.zarr")
        n1 = len(CALLS)
        r2 = go(tmp, ck, "b.tif", tmp / "v.zarr")
        assert r1["tiles_total"] == 2 and r1["tiles_computed"] == 2 and r1["tiles_hits"] == 0
        assert r2["tiles_computed"] == 0 and r2["tiles_hits"] == 2
        assert len(CALLS) == n1 + 2  # synthetic warm-ups only
        assert r1["tiff_sha256"] == r2["tiff_sha256"]
        assert r1["cache_bytes"] == r2["cache_bytes"] == 2 * (tc._PAYLOAD + tc._DIGEST)
        assert json.loads((tmp / "a.tif.cache.json").read_text())["checkpoint_sha256"] == r1["checkpoint_sha256"]


    def test_update_recomputes_only_changed_tile_and_keeps_old(self):
        tmp_path = self.tmp
        tmp, ck = env(tmp_path)
        v = volume()
        make_zarr(tmp / "v.zarr", v)
        go(tmp, ck, "a.tif", tmp / "v.zarr")
        before = {p.name: p.read_bytes() for p in (tmp / "cache").glob("*.f32")}
        v2 = v.copy()
        v2[tc.Z0 + 3, 10, 10] ^= 0xFF  # inside tile x=0 only? x=0 covers 0..384; also tile x=192 not (10<192)
        make_zarr(tmp / "w.zarr", v2)
        r = go(tmp, ck, "b.tif", tmp / "w.zarr")
        assert r["tiles_computed"] == 1 and r["tiles_hits"] == 1
        after = {p.name: p.read_bytes() for p in (tmp / "cache").glob("*.f32")}
        assert len(after) == 3 and all(after[k] == b for k, b in before.items())


    def test_matches_uncached_blend(self):
        tmp_path = self.tmp
        tmp, ck = env(tmp_path)
        v = volume()
        make_zarr(tmp / "v.zarr", v)
        go(tmp, ck, "a.tif", tmp / "v.zarr")
        from PIL import Image
        got = np.asarray(Image.open(tmp / "a.tif"))
        # empty tile (x=192..576 region is non-empty on 192:384 only; compute reference directly)
        from . import infer
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(1) as pool:
            ref, *_ = infer.blend(np.ascontiguousarray(v[tc.Z0:tc.Z1]), fake_loader(None, "cpu"), pool, "cpu")
        assert np.array_equal(got, ref)


    def test_empty_tiles_skipped(self):
        tmp_path = self.tmp
        tmp, ck = env(tmp_path)
        make_zarr(tmp / "v.zarr", np.zeros((tc.DEPTH_IN, 384, 576), np.uint8))
        r = go(tmp, ck, "a.tif", tmp / "v.zarr")
        assert (r["tiles_total"], r["tiles_computed"], r["tiles_hits"], r["cache_bytes"]) == (2, 0, 0, 0)
        assert not CALLS[2:]  # only the two warmups


    def test_duplicate_tiles_computed_once(self):
        tmp_path = self.tmp
        tmp, ck = env(tmp_path)
        rng = np.random.default_rng(1)
        t = rng.integers(1, 256, (tc.DEPTH_IN, 384, 192), dtype=np.uint8)
        v = np.concatenate([t, t, t], axis=2)  # tiles x=0 and x=192 are identical content
        make_zarr(tmp / "v.zarr", v)
        r = go(tmp, ck, "a.tif", tmp / "v.zarr")
        assert r["tiles_total"] == 2 and r["tiles_computed"] + r["tiles_hits"] == 2
        assert len(list((tmp / "cache").glob("*.f32"))) == r["tiles_computed"]


    def test_stale_keys_on_weights_change(self):
        tmp_path = self.tmp
        tmp, ck = env(tmp_path)
        make_zarr(tmp / "v.zarr", volume())
        go(tmp, ck, "a.tif", tmp / "v.zarr")
        ck.write_bytes(b"weights-b")
        r = go(tmp, ck, "b.tif", tmp / "v.zarr")
        assert r["tiles_hits"] == 0 and r["tiles_computed"] == 2
        assert len(list((tmp / "cache").glob("*.f32"))) == 4


    def test_fingerprint_depends_on_code(self):
        tmp_path = self.tmp
        a, b = tmp_path / "a.py", tmp_path / "b.py"
        a.write_text("1")
        b.write_text("1")
        f1 = tc.fingerprint("w", "cpu", [a])
        b.write_text("2")
        assert f1 == tc.fingerprint("w", "cpu", [a]) and f1 != tc.fingerprint("w", "cpu", [b])
        assert f1 != tc.fingerprint("w", "mps", [a]) and f1 != tc.fingerprint("v", "cpu", [a])


    def test_corrupt_entry_is_error_not_hit(self):
        tmp_path = self.tmp
        tmp, ck = env(tmp_path)
        make_zarr(tmp / "v.zarr", volume())
        go(tmp, ck, "a.tif", tmp / "v.zarr")
        f = next((tmp / "cache").glob("*.f32"))
        raw = bytearray(f.read_bytes())
        raw[100] ^= 1
        f.write_bytes(bytes(raw))
        with self.assertRaisesRegex(RuntimeError, "corrupt"):
            go(tmp, ck, "b.tif", tmp / "v.zarr")


    def test_put_never_overwrites(self):
        tmp_path = self.tmp
        c = tc.TileCache(tmp_path, "fp")
        c.put("k", np.zeros((384, 384), "f"))
        c.put("k", np.ones((384, 384), "f"))
        assert not c.get("k").any() and not list(tmp_path.glob(".*.tmp"))


    def test_refuses_existing_output(self):
        tmp_path = self.tmp
        tmp, ck = env(tmp_path)
        make_zarr(tmp / "v.zarr", volume())
        go(tmp, ck, "a.tif", tmp / "v.zarr")
        with self.assertRaises(FileExistsError):
            go(tmp, ck, "a.tif", tmp / "v.zarr")
