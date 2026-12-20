# SPDX-License-Identifier: MIT
"""Synthetic, CPU-only checks of incremental inference against rapido.infer.blend."""
from concurrent.futures import ThreadPoolExecutor
import unittest

import numpy as np
import torch

from rapido import infer
from mesh_ink import InkSession


def _fake(x):
    # Include the first, central and last planes, plus tile-wide context.
    return torch.sigmoid(x[:, 0, 0] + x[:, 0, 8] - x[:, 0, -1] + x[:, 0, 8].mean())


class TestInkSession(unittest.TestCase):
    def setUp(self):
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.addCleanup(self.pool.shutdown)
        self.n = 0
        self.fail_on = None

    def forward(self, x):
        self.n += 1
        if self.n == self.fail_on:
            raise RuntimeError("simulated failure")
        return _fake(x)

    def start(self, slab):
        self.session = InkSession(slab, self.forward, self.pool, device="cpu")
        self.previous = slab
        self.assertEqual(self.session.invalidated, self.session.total)
        self.assertEqual(self.session.calls, self.n)
        self.check(slab)

    def check(self, slab):
        image, total, full_calls = infer.blend(slab, _fake, self.pool, "cpu")
        np.testing.assert_array_equal(self.session.image, image)
        self.assertEqual(self.session.total, total)
        self.assertEqual(self.session.cache_bytes, full_calls * infer.TILE ** 2 * 4)
        self.assertFalse(self.session.image.flags.writeable)

    def edit(self, slab):
        # Compare individual windows directly, independent of the plane-wise mask.
        n = self.n
        old_image = self.session.image
        old_copy = old_image.copy()
        calls = dirty = 0
        for y in infer.starts(slab.shape[1]):
            for x in infer.starts(slab.shape[2]):
                b = np.s_[:, y:y + infer.TILE, x:x + infer.TILE]
                if not np.array_equal(self.previous[b], slab[b]):
                    dirty += 1
                    calls += int(slab[b].any())
        result = self.session.update(slab)
        np.testing.assert_array_equal(result, self.session.image)
        np.testing.assert_array_equal(old_image, old_copy)
        self.assertEqual((self.session.calls, self.n - n, self.session.invalidated),
                         (calls, calls, dirty))
        self.check(slab)
        self.previous = slab

    def test_overlap_flush_and_unchanged(self):
        a = np.random.default_rng(42).integers(0, 256, (17, 395, 781), dtype=np.uint8)
        self.start(a)
        self.edit(a.copy())
        self.assertEqual(self.session.calls, 0)
        b = a.copy()
        b[0, 0, 0] ^= 1
        b[-1, -1, -1] ^= 1
        self.edit(b)
        self.assertEqual(self.session.calls, 2)
        c = b.copy()
        c[8, 193, 402] ^= 127
        self.edit(c)
        self.assertTrue(1 < self.session.calls < self.session.total)
        self.edit(a)

    def test_empty_to_nonempty_to_empty(self):
        a = np.zeros((17, 384, 768), dtype=np.uint8)
        self.start(a)
        self.assertEqual(self.session.calls, 0)
        b = a.copy()
        b[6, 43, 52] = 4
        self.edit(b)
        self.assertEqual(self.session.calls, 1)
        c = b.copy()
        c[8, 41, 301] = 8
        self.edit(c)
        self.assertEqual(self.session.calls, 2)
        self.edit(a)
        self.assertEqual((self.session.calls, self.session.invalidated, self.session.cache_bytes),
                         (0, 2, 0))
        self.assertFalse(self.session.image.any())

    def test_failure_after_one_prediction_is_atomic(self):
        a = np.ones((17, 384, 580), dtype=np.uint8)
        self.start(a)
        b = a.copy()
        b[0, 160, 240] = 100
        self.fail_on = self.n + 2
        before = (self.session.calls, self.session.invalidated, self.session.cache_bytes)
        with self.assertRaises(RuntimeError):
            self.session.update(b)
        self.assertEqual(before, (self.session.calls, self.session.invalidated, self.session.cache_bytes))
        self.check(a)
        self.fail_on = None
        self.edit(a.copy())
        self.edit(b)

    def test_grid_type_and_alias_guards(self):
        a = np.zeros((17, 384, 384), dtype=np.uint8)
        self.start(a)
        for bad in [a, a.view(), a[1:], a[:, 1:], a.astype(np.float32),
                    np.zeros((17, 385, 384), dtype=np.uint8)]:
            with self.assertRaises(ValueError):
                self.session.update(bad)
        self.check(a)

    def test_reject_bad_model_output(self):
        a = np.ones((17, 384, 384), dtype=np.uint8)
        for f in [lambda x: x, lambda x: torch.full((1, 384, 384), float("nan"))]:
            with self.assertRaises(ValueError):
                InkSession(a, f, self.pool, "cpu")


if __name__ == "__main__":
    unittest.main()
