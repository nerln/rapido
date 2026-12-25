# SPDX-License-Identifier: MIT
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import tifffile

from mesh_session import read_surface
from place_sheet import main, place


class PlaceSheetTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        r, c = np.mgrid[:240, :200].astype(np.float32)
        self.x, self.y, self.z = 100 + 5 * c, 300 + 2 * c, 200 + 5 * r
        for a in (self.x, self.y, self.z):
            a[:40, :40] = 0                       # the published sheets mark missing nodes with 0 or less
        self.sheet = self.root / "s001"
        self.sheet.mkdir()
        for n, a in zip("xyz", (self.x, self.y, self.z)):
            tifffile.imwrite(self.sheet / f"{n}.tif", a)
        self.meta(uuid="PHerc0525-s001", scale=[0.2, 0.2], volume="old.zarr", voxel_um=8.139)

    def meta(self, **m):
        (self.sheet / "meta.json").write_text(json.dumps(m))

    def test_mirror_scale_and_step(self):
        x, y, z = place(self.x, self.y, self.z, (1000, 2000, 4000), (1010, 2004, 4004))
        self.assertEqual(x.shape, (60, 50))
        self.assertTrue((x[:10, :10] == -1).all() and (y[:10, :10] == -1).all() and (z[:10, :10] == -1).all())
        self.assertAlmostEqual(float(x[20, 30]), (100 + 5 * 120) * 4004 / 4000, places=3)
        self.assertAlmostEqual(float(y[20, 30]), 2003 - 2 - (300 + 2 * 120), places=3)
        self.assertAlmostEqual(float(z[20, 30]), (200 + 5 * 80) * 1010 / 1000, places=3)

    def test_the_mirror_keeps_the_centre_of_the_scan(self):
        middle = np.full((4, 4), (2000 - 1) / 2)
        _, y, _ = place(middle, middle, middle, (2000,) * 3, (2004,) * 3)
        self.assertAlmostEqual(float(y[0, 0]), (2004 - 1) / 2, places=3)

    def test_nodes_outside_the_new_scan_are_dropped(self):
        x, y, z = place(self.x, self.y, self.z, (1000, 2000, 4000), (1000, 2000, 500))
        self.assertTrue(((x >= 0) == (z >= 0)).all())
        self.assertLessEqual(float(x.max()), 499)

    def test_output_is_a_surface_that_focus_accepts(self):
        with contextlib.redirect_stdout(io.StringIO()) as text:
            main([str(self.sheet), str(self.root / "out")])
        surface, _ = read_surface(self.root / "out", False)
        self.assertEqual(surface.ids.shape, (60, 50))
        self.assertEqual(int(surface.ids.sum()), json.loads(text.getvalue())["valid"])
        self.assertAlmostEqual(surface.info["median_step_voxels"], 20, delta=2)

    def test_refusals(self):
        for m in (dict(uuid="PHerc1756p-s001", scale=[0.2, 0.2]), dict(uuid="PHerc0525-s001", scale=[0.05, 0.05])):
            self.meta(**m)
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main([str(self.sheet), str(self.root / "never")])
            self.assertFalse((self.root / "never").exists())
        self.meta(uuid="PHerc0525-s001", scale=[0.2, 0.2])
        (self.root / "taken").mkdir()
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main([str(self.sheet), str(self.root / "taken")])


if __name__ == "__main__":
    unittest.main()
