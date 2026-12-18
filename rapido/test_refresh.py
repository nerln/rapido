# SPDX-License-Identifier: MIT
"""Synthetic CPU tests for rapido.refresh (fake forward, no real data)."""
import io
import shutil
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from torch import nn

from . import infer, refresh

H, W = 420, 1400  # tile starts y: 0,36  x: 0,192,...,960,1016 -> 14 tiles


def fwd(x):
    """Depends on the whole tile (global mean) and on position, like attention would."""
    return torch.sigmoid(x[:, 0, 8] * .5 + x.mean() * 3)


def bump(v, y, x):
    v[:, y, x] = 1 + v[:, y, x] % 255  # always a different nonzero value


class RefreshTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pool = ThreadPoolExecutor(max_workers=1)
        cls.vol = np.random.default_rng(0).integers(1, 256, (17, H, W), dtype=np.uint8)
        cls.img, cls.man, cls.st = refresh.refresh(cls.vol, fwd, cls.pool, "cpu")

    @classmethod
    def tearDownClass(cls):
        cls.pool.shutdown()

    def upd(self, vol, box=False, base=None):
        return refresh.refresh(vol, fwd, self.pool, "cpu", base or (self.img, self.man), box)

    def full(self, vol):
        return infer.blend(vol, fwd, self.pool, "cpu")[0]

    def test_cells_partition(self):
        ys, xs = self.man["ys"], self.man["xs"]
        cov = np.zeros((H, W), int)
        for y0, y1 in zip(ys, ys[1:]):
            for x0, x1 in zip(xs, xs[1:]):
                cov[y0:y1, x0:x1] += 1
        self.assertTrue((cov == 1).all())
        self.assertEqual((ys[0], ys[-1], xs[0], xs[-1]), (0, H, 0, W))
        for s, e in ((infer.starts(H), ys), (infer.starts(W), xs)):
            for v in s:
                self.assertIn(v, e)
                self.assertIn(v + 384, e)
        self.assertEqual((len(self.man["cells"]), len(self.man["cells"][0])), (len(ys) - 1, len(xs) - 1))

    def test_full_matches_blend(self):
        self.assertTrue(np.array_equal(self.img, self.full(self.vol)))
        self.assertEqual((self.st["mode"], self.st["tiles_total"], self.st["tiles_computed"],
                          self.st["pixels_rewritten"]), ("full", 14, 14, H * W))

    def test_unchanged_skips(self):
        img, _, st = self.upd(self.vol.copy())
        self.assertTrue(np.array_equal(img, self.img))
        self.assertIsNot(img, self.img)
        self.assertEqual((st["tiles_invalidated"], st["tiles_selected"], st["tiles_computed"],
                          st["pixels_rewritten"], st["mode"]), (0, 0, 0, 0, "update"))

    def test_edge_flush_edit(self):
        v = self.vol.copy()
        bump(v, -1, -1)  # only the flush tile contains the last voxel
        img, _, st = self.upd(v)
        self.assertTrue(np.array_equal(img, self.full(v)))
        self.assertEqual((st["tiles_invalidated"], st["tiles_selected"]), (1, 6))
        self.assertEqual(st["pixels_rewritten"], 384 * 384)

    def test_distant_edits_and_box(self):
        v = self.vol.copy()
        bump(v, 0, 0)
        bump(v, -1, -1)
        ref = self.full(v)
        img, _, st = self.upd(v)
        self.assertTrue(np.array_equal(img, ref))
        self.assertEqual((st["tiles_invalidated"], st["tiles_selected"], st["tiles_computed"]), (2, 10, 10))
        self.assertLess(st["tiles_computed"], st["tiles_total"])
        self.assertEqual(st["pixels_rewritten"], 2 * 384 * 384)  # disjoint masks
        bimg, _, bst = self.upd(v, box=True)
        self.assertTrue(np.array_equal(bimg, ref))
        self.assertEqual((bst["mode"], bst["tiles_selected"], bst["pixels_rewritten"]), ("box", 14, H * W))

    def test_zero_and_empty_transitions(self):
        v0 = self.vol.copy()
        v0[:, :, 800:] = 0  # tiles starting at x=960 and x=1016 become empty
        img0, man0, st0 = self.upd(v0)
        self.assertTrue(np.array_equal(img0, self.full(v0)))
        v1 = v0.copy()
        v1[:, 100, 1100] = 77  # empty -> nonempty
        img1, man1, st1 = self.upd(v1, base=(img0, man0))
        self.assertTrue(np.array_equal(img1, self.full(v1)))
        self.assertGreater(st1["tiles_computed"], 0)
        back, _, st2 = self.upd(v0, base=(img1, man1))  # nonempty -> empty
        self.assertTrue(np.array_equal(back, img0))
        zeros = np.zeros_like(self.vol)
        zimg, _, st3 = self.upd(zeros)  # everything becomes empty
        self.assertEqual((int(zimg.max()), st3["tiles_computed"]), (0, 0))
        self.assertEqual(st3["tiles_invalidated"], 14)
        up, _, _ = self.upd(self.vol, base=(zimg, refresh.manifest(zeros)))  # all empty -> data
        self.assertTrue(np.array_equal(up, self.img))

    def test_grid_mismatch_fails(self):
        small = np.ones((17, 400, 420), np.uint8)
        with self.assertRaises(refresh.ProvenanceError):
            refresh.refresh(small, fwd, self.pool, "cpu", (self.img, self.man))


class Fake(nn.Module):
    def __init__(self):
        super().__init__()
        self.depth_fusion = nn.Identity()
        self.network = nn.Identity()
        self.p = nn.Parameter(torch.zeros(1))


def stem(x):
    return x[:, 0, 6:10] + x.mean()


def write_zarr(path, data):
    import zarr
    zarr.open_group(str(path), mode="w")
    zarr.open_array(str(path / "0"), mode="w", shape=data.shape, dtype="u1")[:] = data


class CliTest(unittest.TestCase):
    def setUp(self):
        self._d = tempfile.TemporaryDirectory()
        self.d = Path(self._d.name)
        self.addCleanup(self._d.cleanup)
        data = np.random.default_rng(3).integers(1, 256, (28, 400, 420), dtype=np.uint8)
        write_zarr(self.d / "v.zarr", data)
        edit = data.copy()
        edit[6:23, 380:400, 400:420] = 1 + edit[6:23, 380:400, 400:420] % 255
        write_zarr(self.d / "v2.zarr", edit)
        outside = data.copy()
        outside[0, 5, 5] = 1 + outside[0, 5, 5] % 255  # z outside the slab
        write_zarr(self.d / "v3.zarr", outside)
        (self.d / "ck.pt").write_bytes(b"synthetic")
        for p in (mock.patch.object(infer, "DEVICE", "cpu"),
                  mock.patch.object(infer, "load_v3", side_effect=lambda *a: Fake()),
                  mock.patch.object(infer, "metal_stem", return_value=stem)):
            p.start()
            self.addCleanup(p.stop)

    def run_cli(self, zarr_name, out, *extra, ck="ck.pt"):
        return refresh.main([str(self.d / zarr_name), str(self.d / ck), str(self.d / out), *extra])

    def assert_failed_closed(self, out, *args, **kw):
        with self.assertRaises(refresh.ProvenanceError):
            self.run_cli("v.zarr", out, *args, **kw)
        self.assertFalse((self.d / out).exists())
        self.assertFalse((self.d / (out + refresh.SUFFIX)).exists())

    def decoded(self, name):
        from PIL import Image
        return np.asarray(Image.open(self.d / name))

    def test_full_update_chain(self):
        r1 = self.run_cli("v.zarr", "a.tif")
        r2 = self.run_cli("v2.zarr", "b.tif", "--base", str(self.d / "a.tif"))
        r3 = self.run_cli("v2.zarr", "c.tif")
        self.assertEqual((r1["mode"], r2["mode"]), ("full", "update"))
        self.assertEqual(r2["decoded_sha256"], r3["decoded_sha256"])
        self.assertTrue(np.array_equal(self.decoded("b.tif"), self.decoded("c.tif")))
        self.assertNotEqual(r1["decoded_sha256"], r2["decoded_sha256"])
        self.assertEqual(r2["base_tiff_sha256"], r1["tiff_sha256"])
        self.assertEqual(r2["base_sidecar_sha256"], infer.sha256_file(self.d / ("a.tif" + refresh.SUFFIX)))
        for k in ("tiles_total", "tiles_invalidated", "tiles_selected", "tiles_computed", "pixels_rewritten",
                  "seconds_zarr_to_tiff", "mode", "peak_rss_bytes", "checkpoint_sha256", "tiff_sha256",
                  "decoded_sha256"):
            self.assertIn(k, r2)
        self.assertEqual(r2["tiles_total"], 4)
        text = (self.d / ("b.tif" + refresh.SUFFIX)).read_text()
        self.assertNotIn(str(self.d), text)
        # chain from the updated output; box ablation; edit outside the slab is no change
        r4 = self.run_cli("v2.zarr", "d.tif", "--base", str(self.d / "b.tif"))
        self.assertEqual((r4["tiles_invalidated"], r4["tiles_computed"], r4["pixels_rewritten"]), (0, 0, 0))
        r5 = self.run_cli("v3.zarr", "e.tif", "--base", str(self.d / "a.tif"), "--box")
        self.assertEqual((r5["mode"], r5["tiles_computed"]), ("box", 0))
        r6 = self.run_cli("v2.zarr", "f.tif", "--base", str(self.d / "a.tif"), "--box")
        self.assertEqual((r6["mode"], r6["decoded_sha256"]), ("box", r3["decoded_sha256"]))

    def test_exclusive_and_args(self):
        self.run_cli("v.zarr", "a.tif")
        with redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
            self.run_cli("v.zarr", "a.tif")
        self.assertIn("refusing to overwrite", err.getvalue())
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.run_cli("v.zarr", "z.tif", "--box")

    def test_broken_provenance_fails_closed(self):
        self.run_cli("v.zarr", "a.tif")
        base = ["--base", str(self.d / "a.tif")]
        # sidecar edited
        for name in ("a.tif", "a.tif" + refresh.SUFFIX):
            shutil.copy(self.d / name, self.d / name.replace("a.tif", "bad.tif"))
        p = self.d / ("bad.tif" + refresh.SUFFIX)
        p.write_text(p.read_text().replace('"mode": "full"', '"mode": "box"'))
        self.assert_failed_closed("o1.tif", "--base", str(self.d / "bad.tif"))
        # TIFF corrupted
        for name in ("a.tif", "a.tif" + refresh.SUFFIX):
            shutil.copy(self.d / name, self.d / name.replace("a.tif", "bad2.tif"))
        t = self.d / "bad2.tif"
        raw = bytearray(t.read_bytes())
        raw[-1] ^= 1
        t.write_bytes(raw)
        self.assert_failed_closed("o2.tif", "--base", str(t))
        # missing / garbage sidecar
        shutil.copy(self.d / "a.tif", self.d / "nosc.tif")
        self.assert_failed_closed("o3.tif", "--base", str(self.d / "nosc.tif"))
        (self.d / ("nosc.tif" + refresh.SUFFIX)).write_text("{")
        self.assert_failed_closed("o4.tif", "--base", str(self.d / "nosc.tif"))
        # different weights
        (self.d / "ck2.pt").write_bytes(b"other")
        self.assert_failed_closed("o5.tif", *base, ck="ck2.pt")
        # code fingerprint, library versions
        with mock.patch.object(refresh, "code_fingerprint", return_value={"refresh.py": "0" * 64}):
            self.assert_failed_closed("o6.tif", *base)
        v = dict(refresh.versions(), torch="0.0")
        with mock.patch.object(refresh, "versions", return_value=v):
            self.assert_failed_closed("o7.tif", *base)
        # device
        self.assertNotEqual(refresh.binding("c", (28, 400, 420), "cpu"), refresh.binding("c", (28, 400, 420), "mps"))
        # shape
        write_zarr(self.d / "wide.zarr", np.ones((28, 400, 421), np.uint8))
        with self.assertRaises(refresh.ProvenanceError):
            self.run_cli("wide.zarr", "o9.tif", *base)
        self.assertFalse((self.d / "o9.tif").exists())


if __name__ == "__main__":
    unittest.main()
