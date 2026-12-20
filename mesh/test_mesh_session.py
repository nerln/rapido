"""Synthetic CPU tests for mesh_session.py. Needs mesh_render.dylib (compile.sh) and rapido on PYTHONPATH.

    python -m unittest -v test_mesh_session
"""
import hashlib
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import mesh_session as ms

N = 20            # nodes per axis -> 400 x 400 px, 2 x 2 Rapido tiles
CT_SHAPE = (256, 256, 256)


def fake_forward(x):
    # Deterministic CPU stand-in for Reader V3: (1,1,17,384,384) -> (1,384,384).
    return torch.sigmoid(x.mean(dim=2) / 4)[:, 0]


def write_ct(root, skip_z1=False):
    arr = root / "ct"
    arr.mkdir()
    (arr / ".zarray").write_text(json.dumps(dict(
        zarr_format=2, shape=list(CT_SHAPE), chunks=[128] * 3, dtype="|u1", compressor=None,
        fill_value=0, filters=None, order="C", dimension_separator="/")))
    rng = np.random.default_rng(0)
    for z in range(2):
        for y in range(2):
            for x in range(2):
                data = rng.integers(1, 256, 128 ** 3, dtype=np.uint8)
                if skip_z1 and z == 1:
                    continue
                p = arr / f"{z}/{y}/{x}"
                p.parent.mkdir(parents=True, exist_ok=True)
                data.tofile(p)
    return arr


def base_xyz(z=60.0):
    i, j = np.mgrid[0:N, 0:N].astype(np.float32)
    return np.stack([20 + 10 * j, 20 + 10 * i, np.full_like(i, z)], -1).astype(np.float32)


def write_surface(folder, xyz, meta=None):
    folder.mkdir(parents=True, exist_ok=True)
    for k, name in enumerate("xyz"):
        Image.fromarray(np.ascontiguousarray(xyz[..., k], dtype=np.float32)).save(folder / f"{name}.tif")
    (folder / "meta.json").write_text(json.dumps(meta or {"format": "tifxyz", "scale": [0.05, 0.05]}))
    return folder


def bump(xyz, rows, cols, dz):
    out = xyz.copy()
    out[rows, cols, 2] += dz
    return out


def invalid(xyz, rows):
    out = xyz.copy()
    out[rows] = -1
    return out


def tree_hashes(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


def decoded(path):
    with Image.open(path) as im:
        return np.asarray(im).copy()


class SessionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name)
        cls.ct = write_ct(cls.root)
        b = base_xyz()
        cls.start = write_surface(cls.root / "s0", b)
        g1 = bump(b, slice(5, 9), slice(5, 9), 3.0)
        g2 = bump(g1, slice(12, 16), slice(12, 16), 90.0)   # patch moves into z chunk 1 (not yet mapped)
        g3 = invalid(g2, slice(2, 4))                        # two node rows become invalid
        cls.r1 = write_surface(cls.root / "r1", g1)
        cls.r2 = write_surface(cls.root / "r2", g2)
        cls.r3 = write_surface(cls.root / "r3", g3)
        cls.n = 0

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def out(self):
        type(self).n += 1
        return self.root / f"out{self.n}"

    def run_session(self, start, lines, out, *extra, ct=None):
        a = ms.parser().parse_args([str(start), str(ct or self.ct), "--checkpoint", "unused",
                                    "--out", str(out), *extra])
        with redirect_stdout(io.StringIO()) as o, redirect_stderr(io.StringIO()) as e:
            code = ms.serve(a, lines, lambda: fake_forward, "cpu")
        return code, o.getvalue(), e.getvalue()

    def report(self, out, i):
        return json.loads((out / f"{i:04d}" / "report.json").read_text())

    def test_three_revisions_checked(self):
        out = self.out()
        code, o, e = self.run_session(self.start, [f"{self.r1}\n", f"{self.r2}\n", f"{self.r3}\n"], out, "--check")
        self.assertEqual(code, 0, e)
        self.assertEqual(sorted(p.name for p in out.iterdir()), ["0000", "0001", "0002", "0003"])
        reps = [self.report(out, i) for i in range(4)]
        for i, r in enumerate(reps):
            self.assertTrue(r["ok"], r["checks"])
            self.assertTrue(r["checks"]["slab_equal"] and r["checks"]["map_equal"])
            self.assertEqual(r["index"], i)
            self.assertNotIn(str(self.root), json.dumps(r))     # no paths in reports
            if i:
                text = (out / f"{i - 1:04d}" / "report.json").read_bytes()
                self.assertEqual(r["previous"]["report_sha256"], hashlib.sha256(text).hexdigest())
            self.assertLessEqual(r["tiles"]["calls"], r["tiles"]["invalidated"])
        self.assertEqual(reps[0]["ct"]["chunks_mapped"], 4)           # not the whole 8-chunk CT
        self.assertGreater(reps[2]["ct"]["chunks_new"], 0)            # new chunks mapped on demand
        self.assertTrue(all(k.startswith("1/") for k in reps[2]["ct"]["new_chunk_keys"]))
        self.assertLess(reps[1]["cells"]["rerendered"], reps[1]["cells"]["total"])
        self.assertGreater(reps[1]["pixels"]["input_changed"], 0)
        self.assertGreater(reps[3]["cells"]["disappeared"], 0)
        self.assertIn("code_sha256", reps[0])

    def test_incremental_matches_fresh_session(self):
        out_a, out_b = self.out(), self.out()
        self.assertEqual(self.run_session(self.start, [str(self.r1), str(self.r2), str(self.r3)], out_a)[0], 0)
        self.assertEqual(self.run_session(self.r3, [], out_b)[0], 0)
        np.testing.assert_array_equal(decoded(out_a / "0003" / "map.tif"), decoded(out_b / "0000" / "map.tif"))
        self.assertEqual(self.report(out_a, 3)["checksums"], self.report(out_b, 0)["checksums"])

    def test_same_path_overwritten_no_stale_state(self):
        out, fresh = self.out(), self.out()
        p = write_surface(self.root / "moving", bump(base_xyz(), slice(3, 7), slice(3, 7), 2.0))
        new_geo = bump(base_xyz(), slice(10, 15), slice(2, 8), -4.0)

        def lines():
            yield str(p)
            before = tree_hashes(out / "0001")
            write_surface(p, new_geo)                                 # overwrite in place
            yield str(p)
            self.assertEqual(tree_hashes(out / "0001"), before)

        code, o, e = self.run_session(self.start, lines(), out, "--check")
        self.assertEqual(code, 0, e)
        r1, r2 = self.report(out, 1), self.report(out, 2)
        self.assertEqual(r2["input"]["same_path_as"], [1])
        self.assertTrue(r2["input"]["content_changed_since_last_use"])
        self.assertNotEqual(r1["input"]["files_sha256"], r2["input"]["files_sha256"])
        self.assertTrue(r2["checks"]["slab_equal"] and r2["checks"]["map_equal"])
        self.assertEqual(self.run_session(p, [], fresh)[0], 0)
        np.testing.assert_array_equal(decoded(out / "0002" / "map.tif"), decoded(fresh / "0000" / "map.tif"))

    def test_invalid_new_input_fails_closed(self):
        bad_grid = write_surface(self.root / "bad_grid", np.concatenate([base_xyz(), base_xyz()[:1]], 0))
        nan = base_xyz()
        nan[4, 4, 0] = np.nan
        bad_nan = write_surface(self.root / "bad_nan", nan)
        bad_meta = write_surface(self.root / "bad_meta", base_xyz(),
                                 {"format": "tifxyz", "scale": [0.05, 0.05], "volume": "other"})
        bad_scale = write_surface(self.root / "bad_scale", base_xyz(), {"format": "tifxyz", "scale": [0.1, 0.1]})
        outside = write_surface(self.root / "outside", bump(base_xyz(), slice(None), slice(None), 200.0))
        empty = write_surface(self.root / "empty", np.full((N, N, 3), -1, np.float32))
        cases = [bad_grid, bad_nan, bad_meta, bad_scale, outside, empty, self.root / "missing", "",
                 f" {self.r1}", "https://example.invalid/x", self.root / "s0" / "x.tif"]
        for bad in cases:
            with self.subTest(bad=str(bad)):
                out = self.out()
                code, o, e = self.run_session(self.start, [f"{self.r1}\n", f"{bad}\n", f"{self.r2}\n"], out)
                self.assertEqual(code, 2, e)
                self.assertIn("REFUSED", e)
                self.assertEqual(sorted(p.name for p in out.iterdir()), ["0000", "0001"])   # r2 never processed
                self.assertTrue(self.report(out, 1)["ok"])

    def test_missing_chunk_refused(self):
        root = self.root / "ct_missing"
        root.mkdir()
        ct = write_ct(root, skip_z1=True)
        out = self.out()
        code, o, e = self.run_session(self.start, [str(self.r1), str(self.r2)], out, ct=ct)
        self.assertEqual(code, 2, e)
        self.assertIn("missing", e)
        self.assertEqual(sorted(p.name for p in out.iterdir()), ["0000", "0001"])

    def test_ct_change_detected(self):
        root = self.root / "ct_changing"
        root.mkdir()
        ct = write_ct(root)
        out = self.out()

        def lines():
            yield str(self.r1)
            chunk = ct / "0/0/0"
            st = chunk.stat()
            os.utime(chunk, ns=(st.st_atime_ns, st.st_mtime_ns + 10 ** 9))
            yield str(self.r1)

        code, o, e = self.run_session(self.start, lines(), out, ct=ct)
        self.assertEqual(code, 2, e)
        self.assertIn("changed on disk", e)
        self.assertEqual(sorted(p.name for p in out.iterdir()), ["0000", "0001"])

    def test_conservative_limits(self):
        for extra, needle in ((["--max-memory-gb", "0.5"], "exceeds limit"), (["--max-chunks", "3"], "exceed the limit"),
                              (["--label", "a/b"], "--label")):
            with self.subTest(extra=extra):
                out = self.out()
                code, o, e = self.run_session(self.start, [str(self.r1)], out, *extra)
                self.assertEqual(code, 2, e)
                self.assertIn(needle, e)
                self.assertFalse(out.exists())

    def test_existing_output_untouched(self):
        out = self.out()
        out.mkdir()
        (out / "keep.txt").write_text("x")
        code, o, e = self.run_session(self.start, [], out)
        self.assertEqual(code, 2)
        self.assertEqual(tree_hashes(out), {"keep.txt": hashlib.sha256(b"x").hexdigest()})

    def test_identical_revision_changes_nothing(self):
        out = self.out()
        code, o, e = self.run_session(self.start, [str(self.start)], out)
        self.assertEqual(code, 0, e)
        r = self.report(out, 1)
        self.assertEqual((r["cells"]["rerendered"], r["tiles"]["calls"], r["pixels"]["input_changed"]), (0, 0, 0))
        self.assertEqual(r["input"]["same_path_as"], [0])
        self.assertFalse(r["input"]["content_changed_since_last_use"])


if __name__ == "__main__":
    unittest.main()
