# SPDX-License-Identifier: MIT
"""Synthetic CPU tests for rapido.live (fake forward, no real data)."""
import math
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

import numpy as np
import torch

from . import infer, live

H, W = 420, 800  # tile starts y: 0, 36  x: 0, 192, 384, 416 -> 8 tiles
TILE = infer.TILE


def fwd(x):
    """Depends on the whole tile (global mean) and on position, like attention would."""
    return torch.sigmoid(x[:, 0, 8] * .5 + x.mean() * 3)


def make_raw():
    raw = np.random.default_rng(0).integers(1, 256, (28, H, W), dtype=np.uint8)
    raw[infer.Z0:infer.Z1, :, 416:] = 0  # the two x=416 tiles start empty; planes outside the slab do not
    raw[:, 10, 10] = 100  # constant column: shifting it never changes its samples
    return raw


class Model:
    """Fake CPU forward with call counting and switchable failures."""

    def __init__(self):
        self.calls, self.mode, self.threads = 0, "ok", set()

    def __call__(self, x):
        self.calls += 1
        self.threads.add(threading.get_ident())
        if self.mode == "raise":
            raise RuntimeError("model failed")
        y = fwd(x)
        if self.mode == "nan":
            y = y.clone()
            y[0, 5, 5] = float("nan")
        if self.mode == "shape":
            y = y[:, :-1]
        return y


def field(h, w, v):
    return np.full((h, w), v, np.int16)


class SampleTest(unittest.TestCase):
    def test_all_offsets_match_exact_rounding(self):
        offs = np.arange(-80, 81, dtype=np.int16)[None]
        raw = np.random.default_rng(1).integers(0, 256, (28, 1, offs.size), dtype=np.uint8)
        got = live.sample(raw, offs)
        self.assertEqual((got.dtype, got.shape), (np.uint8, (17, 1, offs.size)))
        for k, z in enumerate(range(infer.Z0, infer.Z1)):
            for j, o in enumerate(range(-80, 81)):
                s = 16 * z + o
                i, f = s // 16, s % 16
                a, b = int(raw[i, 0, j]), int(raw[min(i + 1, 27), 0, j])
                want = math.floor(Fraction(a * (16 - f) + b * f, 16) + Fraction(1, 2))
                self.assertEqual(int(got[k, 0, j]), want, (z, o))

    def test_ties_and_negative_shifts(self):
        raw = np.ascontiguousarray(np.broadcast_to((9 * np.arange(28)).astype(np.uint8)[:, None, None], (28, 1, 4)))
        got = live.sample(raw, np.array([[-8, 8, -1, 0]], np.int16)).astype(int)
        z = np.arange(infer.Z0, infer.Z1)
        np.testing.assert_array_equal(got[:, 0, 0], 9 * z - 4)  # 9z - 4.5 rounds half up
        np.testing.assert_array_equal(got[:, 0, 1], 9 * z + 5)  # 9z + 4.5 rounds half up
        np.testing.assert_array_equal(got[:, 0, 2], 9 * z - 1)  # floor to the lower plane, then 9z - 0.5625
        np.testing.assert_array_equal(got[:, 0, 3], 9 * z)

    def test_zero_and_subarray(self):
        rng = np.random.default_rng(2)
        raw = rng.integers(0, 256, (28, 30, 40), dtype=np.uint8)
        np.testing.assert_array_equal(live.sample(raw, np.zeros((30, 40), np.int16)), raw[6:23])
        off = rng.integers(-80, 81, (30, 40)).astype(np.int16)
        np.testing.assert_array_equal(live.sample(raw[:, 5:17, 9:31], off[5:17, 9:31]),
                                      live.sample(raw, off)[:, 5:17, 9:31])

    def test_rejects(self):
        raw = np.zeros((28, 4, 5), np.uint8)
        off = np.zeros((4, 5), np.int16)
        for r, o in ((raw, off.astype(np.int32)), (raw, off[:, :4]), (raw, off[None]), (raw, off + 81),
                     (raw, off - 81), (raw[:27], off), (raw.astype(np.float32), off), (raw[0], off)):
            with self.assertRaises(ValueError):
                live.sample(r, o)


class SessionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pool = ThreadPoolExecutor(max_workers=1)
        cls.raw = make_raw()
        cls.raw.flags.writeable = False

    @classmethod
    def tearDownClass(cls):
        cls.pool.shutdown()

    def new(self, **kw):
        self.model = Model()
        return live.Session(self.raw, self.model, self.pool, "cpu", **kw)

    def check(self, s):
        """The slab is a fresh sample of raw and the map equals a full infer.blend of it."""
        np.testing.assert_array_equal(s.slab, live.sample(self.raw, s.offsets.copy()))
        np.testing.assert_array_equal(s.image, infer.blend(s.slab, fwd, self.pool, "cpu")[0])

    def snap(self, s):
        return s.image.copy(), s.slab.copy(), s.offsets.copy(), dict(s._preds), s.undo_depth, s.history_bytes

    def assert_state(self, s, snap):
        now = self.snap(s)
        for a, b in zip(now[:3], snap[:3]):
            np.testing.assert_array_equal(a, b)
        self.assertEqual(now[3].keys(), snap[3].keys())
        for t in now[3]:
            self.assertIs(now[3][t], snap[3][t])
        self.assertEqual(now[4:], snap[4:])

    def counts(self, s, before_img, before_off):
        changed = s.image != before_img
        on = s.offsets != before_off
        return int(changed.sum()), int((changed & ~on).sum())

    def test_init_matches_blend(self):
        s = self.new()
        self.assertEqual(self.model.calls, 6)  # two empty tiles skipped
        np.testing.assert_array_equal(s.image, infer.blend(self.raw[6:23], fwd, self.pool, "cpu")[0])
        np.testing.assert_array_equal(s.slab, self.raw[6:23])
        self.assertEqual((s.image.dtype, s.image.shape), (np.uint8, (H, W)))
        self.assertEqual((s.slab.dtype, s.slab.shape), (np.uint8, (17, H, W)))
        self.assertEqual((s.offsets.dtype, s.offsets.shape, int(abs(s.offsets).max())), (np.int16, (H, W), 0))
        self.assertEqual(s.last_box, (0, 0, H, W))
        self.assertEqual((s.cache_bytes, s.history_bytes, s.undo_depth), (6 * TILE * TILE * 4, 0, 0))
        self.assertEqual(self.model.threads, {threading.get_ident()})
        with self.assertRaises(ValueError):
            s.image[0, 0] = 1  # exposed state is read-only

    def test_overlap_update_matches_blend(self):
        s = self.new()
        img, off = s.image.copy(), s.offsets.copy()
        r = s.apply(200, 200, field(4, 6, 24))  # in both y tiles and x tiles 0, 192
        changed, outside = self.counts(s, img, off)
        self.assertEqual(r, dict(calls=4, invalidated=4, changed_pixels=changed, outside_pixels=outside))
        self.assertGreater(outside, 0)  # the tile-wide model spreads the change
        self.assertEqual(s.last_box, (0, 0, H, 192 + TILE))
        self.assertEqual(self.model.calls, 10)
        self.check(s)
        self.assertTrue(all(type(v) is int for v in r.values()))

    def test_edge_and_empty_transitions(self):
        s = self.new()
        img0 = s.image.copy()
        r = s.apply(H - 3, W - 3, field(3, 3, -40))  # flush corner tile, empty -> nonempty
        self.assertEqual((r["calls"], r["invalidated"]), (1, 1))
        self.assertEqual(s.last_box, (36, 416, H, W))
        self.assertEqual(s.cache_bytes, 7 * TILE * TILE * 4)
        self.check(s)
        r = s.apply(100, 790, field(1, 1, 80))  # samples nonzero planes 23..27
        self.assertEqual((r["calls"], r["invalidated"]), (2, 2))
        self.check(s)
        r = s.apply(H - 3, W - 3, field(3, 3, 0))
        r = s.apply(100, 790, field(1, 1, 0))  # nonempty -> empty: no model call
        self.assertEqual((r["calls"], r["invalidated"]), (0, 2))
        self.assertEqual(s.cache_bytes, 6 * TILE * TILE * 4)
        np.testing.assert_array_equal(s.image, img0)
        self.check(s)

    def test_brush_formula_clip_and_no_cumulative_resampling(self):
        s = self.new()
        y, x, rad = 5, W - 3, 20
        r = s.brush(y, x, rad, 3)  # clipped at top and right edges
        want = np.zeros((H, W), np.int16)
        for yy in range(0, y + rad + 1):
            for xx in range(x - rad, W):
                w = max(0.0, 1 - ((yy - y) ** 2 + (xx - x) ** 2) / rad ** 2) ** 2
                want[yy, xx] = np.rint(16 * 3 * w)
        np.testing.assert_array_equal(s.offsets, want)
        self.assertGreater(r["invalidated"], 0)
        self.check(s)
        s.brush(y, x, rad, 5)
        self.assertEqual(int(s.offsets[y, x]), 80)  # 48 + 80 clipped
        s.brush(200, 300, 384, -5)
        s.brush(200, 300, 384, -5)
        self.assertEqual(int(s.offsets.min()), -80)
        self.check(s)
        depth = s.undo_depth
        self.assertEqual(s.brush(200, 300, 50, 0), dict(calls=0, invalidated=0, changed_pixels=0, outside_pixels=0))
        self.assertEqual(s.undo_depth, depth)

    def test_noop_keeps_history(self):
        s = self.new()
        r = s.apply(0, 0, field(5, 5, 0))
        self.assertEqual(r, dict(calls=0, invalidated=0, changed_pixels=0, outside_pixels=0))
        self.assertEqual((s.undo_depth, s.history_bytes, s.last_box, self.model.calls), (0, 0, None, 6))
        s.apply(200, 200, field(4, 6, 24))
        snap = self.snap(s)
        s.apply(201, 201, field(2, 2, 24))
        self.assert_state(s, snap)

    def test_unchanged_slab_skips_model(self):
        s = self.new()
        slab = s.slab.copy()
        r = s.apply(10, 10, field(1, 1, 33))
        self.assertEqual(r, dict(calls=0, invalidated=0, changed_pixels=0, outside_pixels=0))
        self.assertEqual((s.last_box, s.undo_depth, int(s.offsets[10, 10])), ((10, 10, 11, 11), 1, 33))
        self.assertEqual(s.history_bytes, 2 + 17)  # one offset and one slab column
        np.testing.assert_array_equal(s.slab, slab)
        self.assertEqual(s.undo(), r)
        self.assertEqual((s.last_box, int(s.offsets[10, 10]), s.history_bytes), ((10, 10, 11, 11), 0, 0))

    def test_undo_restores_exactly_without_model(self):
        s = self.new()
        snaps, steps = [self.snap(s)], []
        for op in (lambda: s.apply(200, 200, field(4, 6, 24)), lambda: s.brush(300, 100, 50, -2),
                   lambda: s.apply(201, 203, field(2, 2, -80))):
            steps.append((op(), s.last_box))
            snaps.append(self.snap(s))
        self.assertGreater(s.history_bytes, 0)
        calls, self.model.mode = self.model.calls, "raise"
        for i in reversed(range(3)):
            self.assertEqual(s.undo(), dict(steps[i][0], calls=0))
            self.assertEqual(s.last_box, steps[i][1])
            self.assert_state(s, snaps[i])
        self.assertEqual(self.model.calls, calls)
        with self.assertRaises(ValueError):
            s.undo()
        self.model.mode = "ok"
        s.brush(250, 250, 30, 4)
        self.check(s)

    def test_history_bound(self):
        s = self.new(history=2)
        s.apply(200, 200, field(4, 6, 24))
        after1 = self.snap(s)
        s.apply(100, 500, field(3, 3, -16))
        s.apply(300, 700, field(3, 3, 7))
        self.assertEqual(s.undo_depth, 2)
        s.undo()
        s.undo()
        self.assert_state(s, after1[:4] + (0, 0))  # the first step was evicted
        with self.assertRaises(ValueError):
            s.undo()
        self.check(s)

    def test_failed_model_rolls_back(self):
        s = self.new()
        s.apply(50, 50, field(2, 2, 8))
        snap, box = self.snap(s), s.last_box
        for mode, exc in (("raise", RuntimeError), ("nan", ValueError), ("shape", ValueError)):
            self.model.mode = mode
            with self.assertRaises(exc):
                s.apply(200, 200, field(4, 6, 24))
            with self.assertRaises(exc):
                s.brush(390, 600, 40, 2)
            self.assert_state(s, snap)
            self.assertEqual(s.last_box, box)
        self.model.mode = "ok"
        s.apply(200, 200, field(4, 6, 24))
        self.check(s)
        s.undo()
        s.undo()
        np.testing.assert_array_equal(s.image, infer.blend(self.raw[6:23], fwd, self.pool, "cpu")[0])

    def test_command_validation(self):
        s = self.new()
        snap = self.snap(s)
        bad = [lambda: s.apply(0, 0, np.zeros((2, 2), np.int32)), lambda: s.apply(0, 0, np.zeros((1, 2, 2), np.int16)),
               lambda: s.apply(0, 0, np.zeros((0, 3), np.int16)), lambda: s.apply(0, 0, field(2, 2, 81)),
               lambda: s.apply(0, 0, field(2, 2, -81)), lambda: s.apply(H - 1, 0, field(2, 2, 1)),
               lambda: s.apply(0, W - 1, field(2, 2, 1)), lambda: s.apply(-1, 0, field(2, 2, 1)),
               lambda: s.apply(0.0, 0, field(2, 2, 1)), lambda: s.apply(True, 0, field(2, 2, 1)),
               lambda: s.apply(0, 0, [[1, 2]]), lambda: s.apply(0, 0, field(H + 1, 1, 1)),
               lambda: s.brush(5, 5, 0, 1), lambda: s.brush(5, 5, 385, 1), lambda: s.brush(5, 5, 10, 6),
               lambda: s.brush(5, 5, 10, -6), lambda: s.brush(5, 5, 10, 2.5), lambda: s.brush(H, 5, 10, 1),
               lambda: s.brush(5, -1, 10, 1), lambda: s.brush(True, 5, 10, 1)]
        for i, f in enumerate(bad):
            with self.subTest(i=i), self.assertRaises(ValueError):
                f()
        self.assert_state(s, snap)
        self.assertEqual(self.model.calls, 6)

    def test_session_validation(self):
        for raw in (self.raw.astype(np.float32), self.raw[:, :383].copy(), self.raw[6:23].copy(),
                    np.asfortranarray(self.raw), self.raw[0].copy()):
            with self.assertRaises(ValueError):
                live.Session(raw, Model(), self.pool, "cpu")
        with self.assertRaises(ValueError):
            live.Session(self.raw, Model(), self.pool, "cpu", history=-1)


if __name__ == "__main__":
    unittest.main()
