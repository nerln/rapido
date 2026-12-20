"""Synthetic tests for probe.py: vectorised reference built on layout.py, plus
analytic ramps for orientation/axis order, chunk boundaries and corruption."""
import json, sys, tempfile, unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import layout, probe

lerp = probe.lerp


def write_ct(root, vol):
    root = Path(root)
    root.mkdir(exist_ok=True,parents=True)
    Z, Y, X = vol.shape
    (root / '.zarray').write_text(json.dumps(dict(
        zarr_format=2, shape=[Z, Y, X], chunks=[128] * 3, dtype='|u1', compressor=None,
        fill_value=0, filters=None, order='C', dimension_separator='/')))
    n = [-(-s // 128) for s in vol.shape]
    pad = np.zeros([128 * k for k in n], np.uint8)
    pad[:Z, :Y, :X] = vol
    for cz in range(n[0]):
        for cy in range(n[1]):
            for cx in range(n[2]):
                p = root / str(cz) / str(cy) / str(cx)
                p.parent.mkdir(parents=True, exist_ok=True)
                pad[128 * cz:128 * cz + 128, 128 * cy:128 * cy + 128, 128 * cx:128 * cx + 128].tofile(p)
    return root


def tri(V, P):
    """Vectorised trilinear of XYZ points P [N,3] on ZYX uint8 V, lerp X,Y,Z."""
    x0, y0, z0 = (np.floor(P[:, a]).astype(np.int64) for a in range(3))
    fx, fy, fz = P[:, 0] - x0, P[:, 1] - y0, P[:, 2] - z0
    g = lambda dz, dy, dx: V[z0 + dz, y0 + dy, x0 + dx].astype(np.float64)
    r = lambda dz, dy: lerp(g(dz, dy, 0), g(dz, dy, 1), fx)
    return lerp(lerp(r(0, 0), r(0, 1), fy), lerp(r(1, 0), r(1, 1), fy), fz)


def render(xyz, ids, vol):
    """Full reference slab via layout.layout; returns (slab, pixel mask)."""
    c, nc, valid = layout.layout(xyz, ids)
    H, W = ids.shape
    v, u = (np.arange(20 * H) + .5) / 20, (np.arange(20 * W) + .5) / 20
    i, j = np.floor(v).astype(int), np.floor(u).astype(int)
    ty, tx = v - i, u - j
    ic, jc = np.minimum(i, H - 2)[:, None], np.minimum(j, W - 2)[None, :]
    ok = valid[ic, jc] & (i < H - 1)[:, None] & (j < W - 1)[None, :]
    cell, TX, TY = c[ic, jc], tx[None, :, None], ty[:, None, None]
    pos = lerp(lerp(cell[..., 0, :], cell[..., 1, :], TX), lerp(cell[..., 2, :], cell[..., 3, :], TX), TY)
    q = 2 * (ty >= .5)[:, None] + (tx >= .5)[None, :]
    n = np.take_along_axis(nc[ic, jc], q[..., None, None], axis=2)[..., 0, :]
    ok &= np.any(n != 0, axis=-1)
    out = np.zeros((17, 20 * H, 20 * W), np.uint8)
    for d, k in enumerate(probe.DEPTHS):
        out[d][ok] = np.floor(tri(vol, (pos + (k - 13.5) * n)[ok]) + .5).astype(np.uint8)
    return out, ok


def surface():
    H = W = 20
    i, j = np.mgrid[0:H, 0:W].astype(np.float64)
    xyz = np.stack((110 + 2.3 * j + .4 * np.sin(.7 * i), 115 + 1.9 * i + .3 * np.cos(.5 * j),
                    124 + 6 * np.sin(.3 * j + .2 * i)), -1).astype(np.float32)
    xyz[9, 10] = xyz[7, 10]                     # zero normal at vertex (8,10)
    ids = np.ones((H, W), np.uint8)
    ids[12:, :10] = 2                           # second chart
    ids[3:6, 14:17] = 0                         # hole
    xyz[ids == 0] = -1                          # never read
    return xyz, ids


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()


class TestRandom(Base):
    """Random CT (2x2x2 chunks), curved two-chart surface crossing 128 in X, Y, Z."""

    def setUp(self):
        super().setUp()
        self.vol = np.random.default_rng(0).integers(0, 256, (160, 200, 200), dtype=np.uint8)
        self.ct = write_ct(self.dir / 'ct', self.vol)
        self.xyz, self.ids = surface()
        self.slab, self.ok = render(self.xyz, self.ids, self.vol)
        self.dense = dict(start=3, stride=7, count=10 ** 6)

    def run_(self, slab=None, ct=None, **kw):
        return probe.verify(self.xyz, self.ids, self.slab if slab is None else slab, ct or self.ct, **kw)

    def test_matches_reference_and_counts(self):
        res = self.run_(**self.dense, cache=2)
        json.dumps(res)
        rows = cols = list(range(3, 400, 7))
        self.assertEqual(res['grid'], [len(rows), len(cols)])
        self.assertEqual(res['probes'], 17 * len(rows) * len(cols))
        self.assertEqual(res['valid_points'], 17 * int(self.ok[np.ix_(rows, cols)].sum()))
        self.assertTrue(0 < res['valid_points'] < res['probes'])
        self.assertEqual((res['mismatches'], res['max_abs'], res['examples']), (0, 0, []))
        self.assertGreater(res['chunk_reads'], 8)  # LRU of 2 evicted across the 8 chunks

    def test_default_grid(self):
        res = self.run_()
        self.assertEqual(res['grid'], [6, 6])     # 32..352 on a 400 px image
        self.assertEqual(res['probes'], 6 * 6 * 17)
        self.assertEqual(res['valid_points'], 17 * int(self.ok[np.ix_(range(32, 400, 64), range(32, 400, 64))].sum()))
        self.assertEqual(res['mismatches'], 0)

    def test_detects_corrupted_slab_byte(self):
        rows = list(range(32, 400, 64))
        rr, cc = np.meshgrid(rows, rows, indexing='ij')
        good, bad = self.ok[rr, cc], ~self.ok[rr, cc]
        r, c = rr[good][0], cc[good][0]
        s = self.slab.copy(); s[5, r, c] ^= 1
        res = self.run_(s)
        self.assertEqual((res['mismatches'], res['max_abs']), (1, 1))
        self.assertEqual(res['examples'][0]['row'], r)
        r, c = rr[bad][0], cc[bad][0]
        s = self.slab.copy(); s[16, r, c] = 7    # invalid pixel must be black
        res = self.run_(s)
        self.assertEqual((res['mismatches'], res['max_abs']), (1, 7))
        s = self.slab.copy(); s[:, 33, 33] = 255  # off-grid pixel is not probed
        self.assertEqual(self.run_(s)['mismatches'], 0)

    def test_detects_corrupted_ct(self):
        vol = self.vol.copy(); vol[:128, :128, 128:] ^= 0x80
        res = self.run_(ct=write_ct(self.dir / 'bad', vol), **self.dense)
        self.assertGreater(res['mismatches'], 0)

    def test_support_against_layout(self):
        m = probe.Mesh(self.xyz, self.ids)
        _, nc, _ = layout.layout(self.xyz, self.ids)
        for r, c in [(165, 205),   # nearest vertex (8,10) degenerate
                     (225, 105),   # cell spans charts 1/2
                     (245, 105),   # chart 2 cell, nearest vertex on chart edge
                     (5, 105),     # nearest vertex on grid border
                     (385, 105),   # beyond last cell row
                     (85, 305)]:   # hole
            self.assertIsNone(m.frame(r, c), (r, c))
        self.assertTrue((nc[8, 10, 0] == 0).all())
        pos, n = m.frame(255, 105)  # chart 2, nearest vertex (13,5)
        np.testing.assert_allclose(n, nc[12, 5, 2], rtol=0, atol=1e-15)
        self.assertAlmostEqual(sum(a * a for a in n), 1, places=14)

    def test_chunk_boundaries_and_errors(self):
        ct = probe.CT(self.ct, cache=1)
        P = np.array([[127.5, 127.25, 127.75], [127.0, 128.0, 126.9], [128.3, 127.9, 127.1],
                      [0.0, 0.0, 0.0], [198.5, 198.5, 158.5]])
        for p, want in zip(P, tri(self.vol, P)):
            self.assertEqual(ct.trilinear(*map(float, p)), want)
        for bad in [(199.0, 5.0, 5.0), (5.0, -0.5, 5.0), (5.0, 5.0, 159.2)]:
            self.assertRaises(ValueError, ct.trilinear, *bad)
        (self.ct / '1' / '1' / '1').rename(self.ct / 'missing_synthetic_chunk')
        self.assertRaises(FileNotFoundError, probe.CT(self.ct).trilinear, 150.0, 150.0, 150.0)
        meta = json.loads((self.ct / '.zarray').read_text())
        (self.ct / '.zarray').write_text(json.dumps({**meta, 'compressor': {'id': 'blosc'}}))
        self.assertRaises(ValueError, probe.CT, self.ct)
        self.assertRaises(ValueError, probe.verify, self.xyz, self.ids, self.slab[:, :-1], self.ct)


class TestRamps(Base):
    """Flat plane on analytic ramps: normal sign follows grid order, XYZ axis order."""

    def setUp(self):
        super().setUp()
        H = W = 8
        i, j = np.mgrid[0:H, 0:W]
        self.xyz = np.stack((120 + 2 * j, 120 + 2 * i, np.full((H, W), 130)), -1).astype(np.float32)
        self.ids = np.ones((H, W), np.uint8)
        px = np.arange(160)
        cell, near = px // 20, px // 20 + (px % 20 >= 10)
        inside = (cell < 7) & (near >= 1) & (near <= 6)
        self.mask = inside[:, None] & inside[None, :]
        self.kw = dict(start=1, stride=3, count=10 ** 6)
        self.z = np.broadcast_to(np.arange(160, dtype=np.uint8)[:, None, None], (160,) * 3)

    def slab(self, per_depth):
        out = np.zeros((17, 160, 160), np.uint8)
        for d, k in enumerate(probe.DEPTHS):
            out[d][self.mask] = np.broadcast_to(per_depth(k), (160, 160))[self.mask]
        return out

    def test_z_ramp_orientation(self):
        ct = write_ct(self.dir / 'z', self.z)
        up = self.slab(lambda k: 117 + k)        # 130+(k-13.5) -> half-up
        down = self.slab(lambda k: 144 - k)      # rows reversed: normal -Z
        flip = (self.xyz[::-1].copy(), self.ids[::-1].copy())
        n = 17 * int(self.mask[1::3, 1::3].sum())
        res = probe.verify(self.xyz, self.ids, up, ct, **self.kw)
        self.assertEqual((res['mismatches'], res['valid_points']), (0, n))
        self.assertEqual(probe.verify(*flip, down, ct, **self.kw)['mismatches'], 0)
        bad = probe.verify(*flip, up, ct, **self.kw)
        self.assertEqual((bad['mismatches'], bad['max_abs']), (n, 17))  # |2k-27| >= 1, max at k=22

    def test_x_ramp_axis_order(self):
        x = np.ascontiguousarray(self.z.transpose(2, 1, 0))  # value = x
        ct = write_ct(self.dir / 'x', x)
        c = np.arange(160)
        val = 120 + 2 * (c // 20) + np.where(c % 20 <= 4, 0, np.where(c % 20 <= 14, 1, 2))
        res = probe.verify(self.xyz, self.ids, self.slab(lambda k: val[None, :]), ct, **self.kw)
        self.assertEqual(res['mismatches'], 0)
        wrong = probe.verify(self.xyz, self.ids, self.slab(lambda k: val[:, None]), ct, **self.kw)
        self.assertGreater(wrong['mismatches'], 0)


if __name__ == '__main__':
    unittest.main()
