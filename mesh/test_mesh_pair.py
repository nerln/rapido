"""Synthetic CPU tests for mesh_pair (fake arrays, fake forward, no real data, no GPU).

    cd mesh && PYTHONPATH=.. python -B -m unittest test_mesh_pair -v
"""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

import mesh_pair as mp

try:
    import torch
    from rapido import infer  # noqa: F401
except ImportError:  # pragma: no cover
    torch = None
try:
    import mesh_render  # noqa: F401  (loads the compiled kernel)
    KERNEL = True
except OSError:  # pragma: no cover
    KERNEL = False

H, W = 21, 22               # 420 x 440 px -> 4 Rapido tiles
CT = [256, 256, 256]        # 8 chunks of 128^3
SECRET = "zqx_private_seg"  # folder-name fragment that must never reach report.json


def grid():
    i, j = np.mgrid[0:H, 0:W].astype(np.float32)
    return np.stack([30 + 9 * j, 30 + 9 * i, 120 + 3 * np.sin(j / 3)], -1).astype(np.float32)


def revised():
    xyz = grid()
    xyz[5:9, 5:9, 2] += 2.0
    xyz[15, 15] = -1
    return xyz


def write_surface(d, xyz, meta={"format": "tifxyz", "scale": [0.05, 0.05]}):
    d.mkdir(parents=True)
    for k, n in enumerate("xyz"):
        Image.fromarray(np.ascontiguousarray(xyz[..., k], dtype=np.float32)).save(d / f"{n}.tif")
    if meta is not None:
        (d / "meta.json").write_text(json.dumps(meta))
    return d


def write_ct(d, **override):
    d.mkdir(parents=True)
    z = dict(zarr_format=2, shape=CT, chunks=[128] * 3, dtype="|u1", compressor=None, filters=None,
             fill_value=0, order="C", dimension_separator="/")
    z.update(override)
    (d / ".zarray").write_text(json.dumps(z))
    rng = np.random.default_rng(7)
    for a in range(2):
        for b in range(2):
            for c in range(2):
                p = d / str(a) / str(b) / str(c)
                p.parent.mkdir(parents=True, exist_ok=True)
                rng.integers(1, 256, mp.CHUNK_BYTES, dtype=np.uint8).tofile(p)
    return d


def fake_forward(x):
    """Depends on the whole tile and on position, like a real network would."""
    return torch.sigmoid(x[:, 0, 8] * .5 + x.mean() * 3)


@unittest.skipIf(torch is None, "rapido/torch not importable")
class Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.a = write_surface(self.tmp / f"{SECRET}_old", grid())
        self.b = write_surface(self.tmp / f"{SECRET}_new", revised())
        self.ct = write_ct(self.tmp / f"{SECRET}.zarr")

    def tearDown(self):
        self._tmp.cleanup()

    def plan(self, **kw):
        return mp.preflight(self.a, self.b, self.ct, **kw)


class TestSurface(Base):
    def test_invalid_and_partial(self):
        xyz = grid()
        xyz[2, 3] = -1
        xyz[4, 4, 1] = -1
        s = mp.load_surface(write_surface(self.tmp / "p", xyz))
        self.assertEqual(s.ids[2, 3], 0)
        self.assertEqual(s.ids[4, 4], 0)
        self.assertEqual(s.info["partial_invalid_nodes"], 1)
        self.assertEqual(s.info["valid_nodes"], H * W - 2)
        self.assertTrue((s.xyz[s.ids == 0] == 0).all())
        self.assertEqual(s.xyz.dtype, np.float32)

    def test_scale_rules(self):
        no_meta = write_surface(self.tmp / "n", grid(), meta=None)
        with self.assertRaisesRegex(mp.Refused, "assume-scale-20"):
            mp.load_surface(no_meta)
        self.assertEqual(mp.load_surface(no_meta, True).info["scale_source"], "user flag")
        wrong = write_surface(self.tmp / "w", grid(), meta={"scale": [0.1, 0.1]})
        with self.assertRaisesRegex(mp.Refused, "scale"):
            mp.load_surface(wrong, True)  # metadata contradiction beats the flag

    def test_bad_values(self):
        xyz = grid()
        xyz[1, 1, 0] = np.nan
        with self.assertRaisesRegex(mp.Refused, "non-finite"):
            mp.load_surface(write_surface(self.tmp / "nan", xyz))
        xyz = grid()
        xyz[1, 1, 0] = -3
        with self.assertRaisesRegex(mp.Refused, "negative"):
            mp.load_surface(write_surface(self.tmp / "neg", xyz))
        d = write_surface(self.tmp / "int", grid())
        Image.fromarray(np.zeros((H, W), np.uint16)).save(d / "x.tif")
        with self.assertRaisesRegex(mp.Refused, "float32"):
            mp.load_surface(d)
        with self.assertRaisesRegex(mp.Refused, "nodes per axis"):
            mp.load_surface(write_surface(self.tmp / "small", grid()[:19]))

    def test_sidecars_refused(self):
        d = write_surface(self.tmp / "side", grid())
        (d / "._x.tif").write_bytes(b"appledouble")     # filesystem metadata, ignored
        mp.load_surface(d)
        Image.fromarray(np.ones((H, W), np.uint8)).save(d / "mask.tif")
        with self.assertRaisesRegex(mp.Refused, "mask.tif"):
            mp.load_surface(d)
        (d / "mask.tif").unlink()
        Image.fromarray(np.ones((H, W), np.float32)).save(d / "normals.tif")
        with self.assertRaisesRegex(mp.Refused, "sidecars"):
            mp.load_surface(d)

    def test_zero_nodes_refused(self):
        xyz = grid()
        xyz[3, 3] = 0
        with self.assertRaisesRegex(mp.Refused, r"\(0, 0, 0\)"):
            mp.load_surface(write_surface(self.tmp / "zero", xyz))

    def test_output_pixel_bound(self):
        with mock.patch.object(mp, "MAX_OUTPUT_PIXELS", 1000), \
                self.assertRaisesRegex(mp.Refused, "output pixels"):
            mp.load_surface(self.a)


class TestCT(Base):
    def test_format_refusals(self):
        for name, kw, msg in [("c", dict(compressor={"id": "blosc"}), "compressed"),
                              ("s", dict(dimension_separator="."), "separator"),
                              ("k", dict(chunks=[64] * 3), "128"),
                              ("d", dict(dtype="<u2"), "uint8"),
                              ("v", dict(zarr_format=3), "v2")]:
            with self.subTest(name), self.assertRaisesRegex(mp.Refused, msg):
                mp.open_ct(write_ct(self.tmp / name, **kw))
        with self.assertRaisesRegex(mp.Refused, "local"):
            mp.open_ct("s3://bucket/volume.zarr")

    def test_group_level(self):
        g = self.tmp / "g.zarr"
        write_ct(g / "0")
        (g / ".zgroup").write_text('{"zarr_format": 2}')
        root, shape, _, level = mp.open_ct(g)
        self.assertEqual((root.name, shape, level), ("0", tuple(CT), "group child '0'"))
        write_ct(g / "1")
        with self.assertRaisesRegex(mp.Refused, "level 0"):
            mp.open_ct(g / "1")


class TestPreflight(Base):
    def test_ok_and_path_free(self):
        p = self.plan()
        self.assertEqual(p.keys, sorted(p.keys))
        self.assertTrue(p.keys and all(len(k.split("/")) == 3 for k in p.keys))
        r = p.report
        self.assertEqual(r["pixels_hw"], [20 * H, 20 * W])
        self.assertEqual(r["frame"]["nodes_only_before"], 1)
        self.assertGreater(r["frame"]["unchanged_nodes"], 0)
        self.assertEqual(r["frame"]["moved_nodes"], 16)
        self.assertEqual(r["volume_ids"], "absent")
        self.assertIn("geometry", r)
        text = json.dumps(r)
        self.assertNotIn(SECRET, text)
        self.assertNotIn(str(self.tmp), text)

    def test_volume_ids(self):
        meta = {"format": "tifxyz", "scale": [0.05, 0.05], "volume": SECRET + "_vol"}
        self.a = write_surface(self.tmp / "va", grid(), meta=meta)
        self.b = write_surface(self.tmp / "vb", revised(), meta=dict(meta, volume="other"))
        with self.assertRaisesRegex(mp.Refused, "different volumes"):
            self.plan()
        self.b = write_surface(self.tmp / "vc", revised(), meta=meta)
        r = self.plan().report
        self.assertEqual(r["volume_ids"], "equal")
        self.assertNotIn(SECRET, json.dumps(r))

    def test_missing_and_short_chunks(self):
        key = self.plan().keys[0]
        (self.ct / key).write_bytes(b"\0" * 10)
        with self.assertRaisesRegex(mp.Refused, "not 2097152 bytes"):
            self.plan()
        (self.ct / key).unlink()
        with self.assertRaisesRegex(mp.Refused, "missing"):
            self.plan()

    def test_grid_frame_memory_checkpoint(self):
        self.b = write_surface(self.tmp / "narrow", revised()[:, :-1])
        with self.assertRaisesRegex(mp.Refused, "grids differ"):
            self.plan()
        far = grid()
        far[..., 0] += 100
        self.b = write_surface(self.tmp / "far", far)
        with self.assertRaisesRegex(mp.Refused, "outside the CT"):
            self.plan()
        self.b = write_surface(self.tmp / "shift", grid() + np.float32(0.25))
        self.assertTrue(any("frame shift" in w for w in self.plan().warnings))
        with self.assertRaisesRegex(mp.Refused, "estimated peak"):
            self.plan(max_memory=1)
        fake = self.tmp / "v3.pt"
        fake.write_bytes(b"not weights")
        with self.assertRaisesRegex(mp.Refused, "pinned"):
            self.plan(checkpoint=fake)

    def test_cli_dry_run(self):
        out = self.tmp / "out"
        with redirect_stdout(io.StringIO()) as so:
            self.assertEqual(mp.main([str(self.a), str(self.b), str(self.ct), "--dry-run"]), 0)
        self.assertIn("not provable", so.getvalue())
        self.assertIn("runnable here:", so.getvalue())
        self.assertFalse(out.exists())
        err = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(err):
            self.assertEqual(mp.main([str(self.a), str(self.b), str(self.ct), "--out", str(out)]), 2)
            out.mkdir()
            self.assertEqual(mp.main([str(self.a), str(self.b), str(self.ct), "--out", str(out),
                                      "--checkpoint", str(self.ct / ".zarray")]), 2)
        self.assertIn("REFUSED", err.getvalue())
        self.assertEqual(list(out.iterdir()), [])

    def test_cli_out_inside_input(self):
        for root in (self.a, self.ct):
            err = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(err):
                self.assertEqual(mp.main([str(self.a), str(self.b), str(self.ct), "--checkpoint", "x",
                                          "--out", str(root / "run")]), 2)
            self.assertIn("inside an input", err.getvalue())
            self.assertFalse((root / "run").exists())
            self.assertFalse((root / "run.partial").exists())

    def test_runtime_problems_is_list(self):
        problems = mp.runtime_problems()
        self.assertTrue(all(isinstance(p, str) and str(self.tmp) not in p for p in problems))

    def test_operational_error_exit_3(self):
        fake = self.tmp / "v3.pt"
        fake.write_bytes(b"not weights")
        out = self.tmp / "run"
        boom = RuntimeError(f"failed at {self.a}")     # message holds a path; must not be stored
        with mock.patch.object(mp, "runtime_problems", return_value=[]), \
                mock.patch.object(mp, "V3_SHA256", mp.sha256_file(fake)), \
                mock.patch.object(mp, "load_forward", side_effect=boom), \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            rc = mp.main([str(self.a), str(self.b), str(self.ct), "--checkpoint", str(fake),
                          "--out", str(out)])
        self.assertEqual(rc, 3)
        self.assertFalse(out.exists())
        text = (self.tmp / "run.partial" / "error.json").read_text()
        err = json.loads(text)["error"]
        self.assertEqual((err["stage"], err["type"]), ("load model", "RuntimeError"))
        self.assertNotIn(SECRET, text)
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):  # partial blocks reuse
            self.assertEqual(mp.main([str(self.a), str(self.b), str(self.ct), "--checkpoint", str(fake),
                                      "--out", str(out)]), 2)


@unittest.skipUnless(KERNEL, "mesh_render kernel not loadable")
class TestExecute(Base):
    def run_pair(self, verify=True, name="out"):
        out = self.tmp / name
        out.mkdir()
        with redirect_stdout(io.StringIO()):
            rep, ok = mp.execute(self.plan(verify=verify), fake_forward, out, "cpu", verify, True, "test")
        return out, rep, ok

    def test_update_matches_full(self):
        out, rep, ok = self.run_pair()
        self.assertTrue(ok and rep["verified"], rep["checks"])
        self.assertEqual(rep["diff"]["slab_mismatch_bytes"], 0)
        self.assertEqual(rep["diff"]["map_mismatch_pixels"], 0)
        self.assertGreater(rep["diff"]["input_pixels"], 0)
        self.assertGreater(rep["diff"]["prediction_pixels"], 0)
        self.assertEqual(rep["cells"]["disappeared"], 4)
        self.assertGreater(rep["cells"]["rerendered"], 0)
        self.assertLess(rep["cells"]["rerendered"], rep["cells"]["total"])
        self.assertEqual(rep["inference"]["update"]["calls"], rep["expected"]["update"])
        self.assertEqual(rep["inference"]["full"]["total"], 4)
        self.assertIsNotNone(rep["ct"]["content_sha256"])
        code = rep["code_sha256"]
        for key in ("mesh/mesh_pair.py", "mesh/layout.py", "mesh/mesh_ink.py", "mesh/mesh_render.py",
                    "mesh/mesh_render.dylib", "mesh/compile.sh", "rapido/infer.py", "rapido/metal.py",
                    "rapido/normalize.py", "rapido/reader.py", "rapido/__init__.py"):
            self.assertIn(key, code)
        self.assertEqual(rep["versions"]["tiff_codec"], "Pillow")
        names = {p.name for p in out.iterdir()}
        self.assertEqual(names, {"before.tif", "after.tif", "ct_before_mid.tif", "ct_after_mid.tif",
                                 "changed_input.tif", "report.json"})
        text = (out / "report.json").read_text()
        self.assertNotIn(SECRET, text)
        self.assertNotIn(str(self.tmp), text)
        with Image.open(out / "after.tif") as im:
            self.assertEqual(mp.digest(np.asarray(im)), rep["checksums"]["update"]["image"])
        with self.assertRaises(FileExistsError):  # never overwrites
            mp.execute(self.plan(), fake_forward, out, "cpu")

    def test_identical_pair_no_verify(self):
        self.b = write_surface(self.tmp / "same", grid())
        _, rep, ok = self.run_pair(verify=False)
        self.assertTrue(ok)
        self.assertFalse(rep["verified"])
        self.assertNotIn("full", rep["timing"])
        self.assertEqual(rep["inference"]["update"]["calls"], 0)
        self.assertEqual(rep["diff"]["input_pixels"], 0)
        self.assertEqual(rep["diff"]["prediction_pixels"], 0)
        self.assertIn("no rendered input pixel changed", rep["warnings"])


if __name__ == "__main__":
    unittest.main()
