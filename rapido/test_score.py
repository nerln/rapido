"""Synthetic tests for rapido.score. Run from the repo root: python -m unittest rapido.test_score"""
import hashlib
import json
import io
from contextlib import redirect_stdout
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from . import score
from .benchmark import sequence

SPEC = dict(
    sha256="ab" * 32,
    surfaces=[dict(name="A", shape=[28, 400, 390], villa_roi=[10, 110, 20, 150]),
              dict(name="B", shape=[28, 400, 390], villa_roi=[0, 400, 0, 390])])


def h(b):
    return hashlib.sha256(b).hexdigest()


class Fixture:
    """Writes 12 consistent maps, receipts, wall files, manifests and Villa crops."""

    def __init__(self, root, ref_s=3.0, metal_s=2.0, ref_wall=10.0, metal_wall=9.0):
        self.root = Path(root)
        self.maps, self.man, self.villa = (self.root / d for d in ("maps", "man", "villa"))
        for d in (self.maps, self.man, self.villa):
            d.mkdir()
        self.proto = self.root / "protocol.json"
        self.proto.write_text(json.dumps(SPEC))
        rng = np.random.default_rng(0)
        self.base = {s["name"]: rng.integers(0, 256, s["shape"][1:], dtype=np.uint8) * (rng.random(s["shape"][1:]) > .3)
                     for s in SPEC["surfaces"]}
        self.base = {k: v.astype(np.uint8) for k, v in self.base.items()}
        self.secs = dict(reference=(ref_s, ref_wall), metal=(metal_s, metal_wall))
        for name, rnd, mode in sequence(SPEC):
            self.write_run(name, rnd, mode, self.base[name].copy())
        for s in SPEC["surfaces"]:
            y0, y1, x0, x1 = s["villa_roi"]
            self.write_villa(s["name"], self.base[s["name"]][y0:y1, x0:x1])

    def write_run(self, name, rnd, schedule_mode, img, **receipt_changes):
        mode = schedule_mode
        s = next(s for s in SPEC["surfaces"] if s["name"] == name)
        shape = s["shape"]
        key = f"{name}.{rnd}.{mode}"
        tif = self.maps / (key + ".tif")
        Image.fromarray(img).save(tif, format="TIFF", compression="raw")
        infer_s, wall_s = self.secs[mode]
        n = len(score.starts(shape[1])) * len(score.starts(shape[2]))
        rec = dict(mode=score.MODES[mode], seconds_zarr_to_tiff=infer_s, seconds_total=infer_s + .5, tiles_total=n,
                   tiles_computed=n - 1, peak_rss_bytes=12345, tiff_sha256=h(tif.read_bytes()),
                   tiff_file_bytes=tif.stat().st_size, decoded_sha256=h(img.tobytes()), decoded_bytes=img.nbytes,
                   checkpoint_sha256=SPEC["sha256"], dtype="float32", batch=1, device="mps",
                   dimensions=dict(volume_zyx=shape, slab_z=[6, 23], output_yx=shape[1:], tile=384, stride=192))
        rec.update(receipt_changes)
        rp = Path(str(tif) + ".json")
        rp.write_text(json.dumps(rec))
        wp = self.maps / (key + ".wall.json")
        wp.write_text(json.dumps(dict(seconds=wall_s, hashes={tif.name: h(tif.read_bytes()), rp.name: h(rp.read_bytes())})))
        tick = (list(sequence(SPEC)).index((name, rnd, mode)) + 1) * 10**9  # mtime encodes schedule position
        os.utime(wp, ns=(tick, tick))

    def write_villa(self, name, img):
        p = self.villa / (name + ".tif")
        Image.fromarray(img).save(p, format="TIFF", compression="raw")
        (self.man / (name + ".json")).write_text(json.dumps(dict(reference_sha256=h(p.read_bytes()))))

    def run(self, villa=True, out="out.json"):
        argv = [str(self.maps), str(self.man), str(self.root / out), "--protocol", str(self.proto)]
        with redirect_stdout(io.StringIO()):
            return score.main(argv + (["--villa", str(self.villa)] if villa else []))


class Boundaries(unittest.TestCase):
    def test_equality_threshold_is_exact_integer(self):
        a = np.zeros(1000, np.uint8)
        for differing, ok in ((0, True), (1, True), (2, False)):
            b = a.copy()
            b[:differing] = 1
            self.assertEqual(score.accepts(score.metrics(a, b)), ok, differing)

    def test_max_abs_boundary(self):
        a = np.full(100000, 5, np.uint8)
        for delta, ok in ((1, True), (2, False)):
            b = a.copy()
            b[0] += delta
            self.assertEqual(score.accepts(score.metrics(a, b)), ok, delta)

    def test_metrics_and_union(self):
        a = np.array([0, 0, 127, 200, 0], np.uint8)
        b = np.array([0, 5, 128, 100, 0], np.uint8)
        full, nz = score.both(a, b)
        self.assertEqual((full["pixels"], full["differing"], full["max_abs"], full["sum_abs"]), (5, 3, 100, 106))
        self.assertEqual(full["threshold_flips"], 2)
        self.assertEqual((nz["pixels"], nz["differing"], nz["mean_abs"]), (3, 3, 106 / 3))


class EndToEnd(unittest.TestCase):
    def fx(self, **kw):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        return Fixture(d.name, **kw)

    def test_pass_at_exact_speed_boundary(self):
        f = self.fx()  # 3.0 / 2.0 == 1.5 exactly
        r = f.run()
        self.assertEqual(r["verdict"], "PASS")
        self.assertEqual(len(r["runs"]), 12)
        self.assertEqual(len(r["pairs"]), 6)
        self.assertEqual(len(r["vs_villa"]), 12)
        self.assertEqual(r["median_ratio_reference_over_metal"]["A"], 1.5)
        self.assertEqual(json.loads((f.root / "out.json").read_text())["verdict"], "PASS")

    def test_speed_just_below_boundary_stops(self):
        r = self.fx(metal_s=2.0000001).run()
        self.assertEqual(r["verdict"], "STOP")
        self.assertIn("A.speedup>=1.5", r["failed_checks"])

    def test_equal_median_wall_stops(self):
        r = self.fx(metal_wall=10.0).run()
        self.assertEqual(r["verdict"], "STOP")
        self.assertIn("B.median_wall_shorter", r["failed_checks"])

    def test_unverified_without_villa(self):
        r = self.fx().run(villa=False)
        self.assertEqual((r["verdict"], r["vs_villa"]), ("UNVERIFIED", []))
        self.assertEqual(len(r["pairs"]), 6)

    def test_pixel_mismatch_stops_even_without_villa(self):
        f = self.fx()
        img = f.base["A"].copy()
        img[0, 0] = 0 if img[0, 0] >= 128 else 255  # one pixel, error >= 127: equality ok, max error not
        f.write_run("A", 2, "metal", img)
        r = f.run(villa=False)
        self.assertEqual(r["verdict"], "STOP")
        self.assertIn("A.2.metal_vs_reference", r["failed_checks"])

    def test_off_by_one_is_accepted(self):
        f = self.fx()
        img = f.base["A"].copy()
        img[0, 0] = img[0, 0] + 1 if img[0, 0] < 255 else 254
        f.write_run("A", 1, "metal", img)
        r = f.run()
        self.assertEqual(r["verdict"], "PASS")
        self.assertEqual(r["pairs"][0]["full"]["differing"], 1)

    def test_villa_mismatch_stops(self):
        f = self.fx()
        v = f.base["A"][10:110, 20:150].copy()
        v[0, 0] ^= 255
        v[:, :5] ^= 255  # many differing pixels
        f.write_villa("A", v)
        r = f.run()
        self.assertEqual(r["verdict"], "STOP")
        self.assertIn("A.1.metal_vs_villa", r["failed_checks"])

    def test_tile_count_difference_stops(self):
        f = self.fx()
        f.write_run("B", 1, "metal", f.base["B"].copy(), tiles_computed=1)
        r = f.run()
        self.assertEqual(r["verdict"], "STOP")
        self.assertIn("B.1.metal_vs_reference", r["failed_checks"])

    def test_invalid_inputs_raise(self):
        f = self.fx()
        tif = f.maps / "A.1.metal.tif"
        tif.write_bytes(tif.read_bytes() + b"x")
        with self.assertRaises(ValueError):
            f.run(out="a.json")
        f = self.fx()
        f.write_run("A", 1, "metal", f.base["A"], seconds_zarr_to_tiff=0)
        with self.assertRaises(ValueError):
            f.run()
        f = self.fx()
        f.write_run("A", 1, "metal", f.base["A"], checkpoint_sha256="00" * 32)
        with self.assertRaises(ValueError):
            f.run()
        f = self.fx()
        f.write_run("A", 1, "metal", f.base["A"], mode="reference")
        with self.assertRaises(ValueError):
            f.run()
        f = self.fx()
        (f.maps / "A.2.metal.wall.json").unlink()
        with self.assertRaises(ValueError):
            f.run()
        f = self.fx()
        f.write_villa("A", f.base["A"][10:110, 20:150])
        (f.man / "A.json").write_text(json.dumps(dict(reference_sha256="0" * 64)))
        with self.assertRaises(ValueError):
            f.run()

    def test_schedule_order_violation_raises(self):
        f = self.fx()
        os.utime(f.maps / "A.1.reference.wall.json", ns=(10**15, 10**15))
        with self.assertRaises(ValueError):
            f.run()

    def test_wrong_dimensions_raise(self):
        f = self.fx()
        f.write_run("B", 3, "reference", f.base["B"][:-1])
        with self.assertRaises(ValueError):
            f.run()

    def test_no_overwrite(self):
        f = self.fx()
        f.run()
        before = (f.root / "out.json").read_text()
        with self.assertRaises(ValueError):
            f.run()
        self.assertEqual((f.root / "out.json").read_text(), before)


if __name__ == "__main__":
    unittest.main()
