# SPDX-License-Identifier: MIT
"""Synthetic tests for rapido.refresh_score: gate boundaries and pixel counts (no real data)."""
import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

from . import refresh_score as rs


class GateBoundaries(unittest.TestCase):
    def test_speed_exactly_3x_passes(self):
        self.assertTrue(rs.speed_ok(3.0, 1.0))
        self.assertTrue(rs.speed_ok(1.5, 0.5))
        self.assertFalse(rs.speed_ok(np.nextafter(3.0, 0), 1.0))
        self.assertFalse(rs.speed_ok(2.0, 1.0))
        self.assertEqual(rs.speed_ratio(6.0, 2.0), 3.0)

    def test_speed_rejects_nonpositive(self):
        with self.assertRaises(rs.Invalid):
            rs.speed_ratio(1.0, 0.0)

    def test_share_exactly_25pct_passes(self):
        self.assertTrue(rs.share_ok(25, 100))
        self.assertFalse(rs.share_ok(26, 100))
        self.assertTrue(rs.share_ok(1, 4))
        self.assertFalse(rs.share_ok(1, 3))
        self.assertFalse(rs.share_ok(2, 7))
        self.assertTrue(rs.share_ok(0, 0))
        self.assertFalse(rs.share_ok(1, 0))
        big = 10 ** 12  # exact integer arithmetic on byte counts
        self.assertTrue(rs.share_ok(big, 4 * big))
        self.assertFalse(rs.share_ok(big + 1, 4 * big))

    def test_case_gates_and_verdict(self):
        ok = dict(full_s=30.0, update_s=10.0, full_calls=100, update_calls=25, retained_bytes=250,
                  prior_cache_bytes=1000, identical=True, changed_pixels=1)
        g = rs.case_gates(**ok)
        self.assertTrue(all(g.values()))
        self.assertEqual(rs.verdict([g, {"identical_to_full": True}]), "PASS")
        for k, bad in (("update_s", 10.000001), ("update_calls", 26), ("retained_bytes", 251),
                       ("identical", False), ("changed_pixels", 0)):
            g = rs.case_gates(**dict(ok, **{k: bad}))
            self.assertEqual(sum(not x for x in g.values()), 1, k)
            self.assertEqual(rs.verdict([g]), "STOP")
        self.assertEqual(rs.verdict([rs.case_gates(**ok), {"identical_to_full": False}]), "STOP")


class PixelCounts(unittest.TestCase):
    def test_flips_at_128(self):
        prev = np.array([127, 128, 0, 255, 127, 128], np.uint8)
        cur = np.array([128, 127, 1, 128, 126, 255], np.uint8)
        self.assertEqual(rs.flips(prev, cur), 2)
        self.assertEqual(rs.flips(prev, prev), 0)

    def test_changes_outside_input(self):
        prev = np.zeros((4, 4), np.uint8)
        cur = prev.copy()
        cur[0, 0], cur[3, 3], cur[1, 1] = 200, 5, 128
        edited = np.zeros((4, 4), bool)
        edited[:2, :2] = True
        self.assertEqual(rs.changes(prev, cur, edited),
                         dict(changed_pixels=3, flips_at_128=2, changed_outside_input_edit=1))

    def test_agreement(self):
        a = np.arange(16, dtype=np.uint8).reshape(4, 4)
        self.assertEqual(rs.agreement(a, a.copy()), dict(identical=True, differing_pixels=0, max_abs_difference=0))
        b = a.copy()
        b[2, 1] = 255
        self.assertEqual(rs.agreement(a, b), dict(identical=False, differing_pixels=1, max_abs_difference=246))

    def test_edit_area(self):
        a = rs.edit_area([[64, 64, 2], [10, 300, -2]], 200, 400)
        self.assertEqual(int(a.sum()), 128 * 128 + 74 * 128)
        self.assertTrue(a[0, 0] and a[127, 127] and not a[128, 0])


class Files(unittest.TestCase):
    def test_load_map(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "m.tif"
            Image.fromarray(np.full((3, 5), 7, np.uint8)).save(p, format="TIFF")
            self.assertEqual(rs.load_map(p, 3, 5).dtype, np.uint8)
            with self.assertRaises(rs.Invalid):
                rs.load_map(p, 5, 3)
            q = Path(d) / "rgb.tif"
            Image.fromarray(np.zeros((3, 5, 3), np.uint8)).save(q, format="TIFF")
            with self.assertRaises(rs.Invalid):
                rs.load_map(q, 3, 5)

    def test_cache_dir(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            body = bytes(rs._PAYLOAD)
            (root / "ab.f32").write_bytes(body + hashlib.sha256(b"ab" + body).digest())
            self.assertEqual(rs.check_cache_dir(root, rs.ENTRY)["entries"], 1)
            with self.assertRaises(rs.Invalid):
                rs.check_cache_dir(root, 2 * rs.ENTRY)
            (root / "cd.f32").write_bytes(body + bytes(32))
            with self.assertRaises(rs.Invalid):
                rs.check_cache_dir(root, 2 * rs.ENTRY)


if __name__ == "__main__":
    unittest.main()
