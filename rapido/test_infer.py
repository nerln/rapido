# SPDX-License-Identifier: MIT
"""Synthetic tests for rapido.infer (CPU, fake models, no real data)."""
import json
import io
from contextlib import redirect_stderr
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from torch import nn

from . import infer


class Fake(nn.Module):
    """Stands in for DepthNet: constant probability 0.5."""

    def __init__(self):
        super().__init__()
        self.depth_fusion = nn.Identity()
        self.network = nn.Identity()
        self.p = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return torch.full((x.shape[0], 384, 384), .5)


def half(x):
    return torch.full((1, 384, 384), .5)


class InferTest(unittest.TestCase):
    def test_starts(self):
        self.assertEqual(infer.starts(384), [0])
        self.assertEqual(infer.starts(600), [0, 192, 216])
        self.assertEqual(infer.starts(768), [0, 192, 384])
        with self.assertRaises(ValueError):
            infer.starts(383)

    def test_weight(self):
        w = infer.hann_weight()
        self.assertEqual(w.shape, (384, 384))
        self.assertAlmostEqual(float(w.max()), 1., places=5)
        self.assertAlmostEqual(float(w.min()), .001, places=6)
        np.testing.assert_allclose(w, w.T)
        np.testing.assert_allclose(w, w[::-1, ::-1], atol=1e-6)

    def blend(self, vol):
        with ThreadPoolExecutor(max_workers=1) as pool:
            return infer.blend(vol, half, pool, "cpu")

    def test_blend_truncates_bytes(self):
        vol = np.random.default_rng(0).integers(1, 256, (17, 500, 600), dtype=np.uint8)
        img, total, done = self.blend(vol)
        self.assertEqual((total, done), (6, 6))
        self.assertTrue((img == 127).all())  # 127.5 truncated

    def test_empty_tiles_skipped(self):
        vol = np.zeros((17, 500, 500), np.uint8)
        vol[:, :100, :100] = np.random.default_rng(1).integers(1, 256, (17, 100, 100), dtype=np.uint8)
        img, total, done = self.blend(vol)
        self.assertEqual((total, done), (4, 1))
        self.assertTrue((img[:384, :384] == 127).all())
        self.assertEqual(int(img[384:].max()), 0)
        self.assertEqual(int(img[:, 384:].max()), 0)

    def test_all_empty(self):
        img, total, done = self.blend(np.zeros((17, 384, 384), np.uint8))
        self.assertEqual((total, done), (1, 0))
        self.assertEqual(int(img.max()), 0)

    def test_make_forward(self):
        model = Fake()
        x = torch.zeros(1, 1, 17, 384, 384)
        self.assertIs(infer.make_forward(model, True), model)
        stem = mock.Mock(return_value=torch.zeros(1, 32, 384, 384))
        with mock.patch.object(infer, "metal_stem", return_value=stem) as ms:
            y = infer.make_forward(model, False)(x)
        ms.assert_called_once_with(model.depth_fusion)
        stem.assert_called_once()
        self.assertEqual(tuple(y.shape), (1, 384, 384))
        self.assertTrue(torch.allclose(y, torch.full_like(y, .5)))

    def test_cli_end_to_end(self):
        import zarr
        from PIL import Image
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            data = np.random.default_rng(2).integers(0, 256, (28, 400, 420), dtype=np.uint8)
            zarr.open_group(str(d / "v.zarr"), mode="w")
            arr = zarr.open_array(str(d / "v.zarr" / "0"), mode="w", shape=data.shape, dtype="u1")
            arr[:] = data
            ck = d / "ck.pt"
            ck.write_bytes(b"synthetic")
            out = d / "o.tif"
            args = [str(d / "v.zarr"), str(ck), str(out), "--reference"]
            with mock.patch.object(infer, "DEVICE", "cpu"), mock.patch.object(infer, "load_v3", return_value=Fake()):
                r = infer.main(args)
                with redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
                    infer.main(args)
                self.assertIn("refusing to overwrite", err.getvalue())
            self.assertEqual((r["tiles_total"], r["tiles_computed"]), (4, 4))
            self.assertEqual(r["decoded_bytes"], 400 * 420)
            self.assertEqual(r["dimensions"]["volume_zyx"], [28, 400, 420])
            self.assertGreater(r["seconds_total"], r["seconds_zarr_to_tiff"])
            self.assertEqual(np.asarray(Image.open(out)).dtype, np.uint8)
            self.assertTrue((np.asarray(Image.open(out)) == 127).all())
            with Image.open(out) as im:
                self.assertEqual(im.info.get("compression", "raw"), "raw")
            text = (d / "o.tif.json").read_text()
            self.assertEqual(json.loads(text)["tiff_sha256"], r["tiff_sha256"])
            self.assertNotIn(str(d), text)


if __name__ == "__main__":
    unittest.main()
