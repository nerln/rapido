"""Independent slow probe of a rendered CT slab (METHOD.md), from raw arrays only.

Scalar float64 re-derivation of the render contract; does not use layout.py or
the compiled kernel.
  pixel (r,c): node coords v=(r+.5)/20 along rows, u=(c+.5)/20 along columns,
    cell (i,j)=(floor v, floor u), fractions ty=v-i, tx=u-j.
  cell must lie inside the grid with four corners on one nonzero chart.
  position: bilinear, lerp across columns then rows; lerp(a,b,t)=a+(b-a)*t.
  normal: nearest vertex (fraction >= .5 rounds up; never a tie at these
    centres); cross(d/dcol, d/drow) of central differences, interior vertex
    with all four neighbours on its chart, length sqrt(nx*nx+ny*ny+nz*nz)
    > 1e-10, divided by length. No support -> pixel is 0 at every depth.
  planes k=6..22 sample position+(k-13.5)*normal, trilinear lerp in X, then
    Y, then Z on the ZYX level-0 volume, floor(v+0.5) to uint8.
"""
import json, math
from collections import OrderedDict
from pathlib import Path
import numpy as np

SCALE, CHUNK, DEPTHS = 20, 128, tuple(range(6, 23))


def lerp(a, b, t):
    return a + (b - a) * t


class CT:
    """Raw zarr v2 uint8 level, uncompressed C-order 128^3 chunks at z/y/x.
    Missing or short chunk files are fatal. Small LRU of whole chunks."""

    def __init__(self, root, cache=48):
        self.root = Path(root)
        m = json.loads((self.root / '.zarray').read_text())
        if (m.get('zarr_format', 2) != 2 or np.dtype(m['dtype']) != np.uint8
                or list(m['chunks']) != [CHUNK] * 3 or m.get('compressor') is not None
                or m.get('filters') or m.get('order', 'C') != 'C'
                or m.get('dimension_separator', '/') != '/' or len(m['shape']) != 3):
            raise ValueError(f'unsupported .zarray: {m}')
        self.shape = tuple(int(s) for s in m['shape'])  # Z, Y, X
        self.cache, self.size, self.reads = OrderedDict(), max(1, int(cache)), 0

    def chunk(self, key):
        a = self.cache.get(key)
        if a is not None:
            self.cache.move_to_end(key)
            return a
        path = self.root.joinpath(*map(str, key))
        a = np.fromfile(path, dtype=np.uint8)
        if a.size != CHUNK ** 3:
            raise ValueError(f'chunk {path}: {a.size} bytes')
        a = a.reshape((CHUNK,) * 3)
        self.reads += 1
        self.cache[key] = a
        if len(self.cache) > self.size:
            self.cache.popitem(last=False)
        return a

    def voxel(self, z, y, x):
        return float(self.chunk((z // CHUNK, y // CHUNK, x // CHUNK))[z % CHUNK, y % CHUNK, x % CHUNK])

    def trilinear(self, x, y, z):
        x0, y0, z0 = math.floor(x), math.floor(y), math.floor(z)
        Z, Y, X = self.shape
        if not (0 <= x0 < X - 1 and 0 <= y0 < Y - 1 and 0 <= z0 < Z - 1):
            raise ValueError(f'sample outside scan: {(x, y, z)}')
        fx, fy, fz = x - x0, y - y0, z - z0
        v = self.voxel
        row = lambda zz, yy: lerp(v(zz, yy, x0), v(zz, yy, x0 + 1), fx)
        return lerp(lerp(row(z0, y0), row(z0, y0 + 1), fy),
                    lerp(row(z0 + 1, y0), row(z0 + 1, y0 + 1), fy), fz)


class Mesh:
    def __init__(self, xyz, ids):
        if not (isinstance(xyz, np.ndarray) and isinstance(ids, np.ndarray)
                and xyz.dtype == np.float32 and ids.dtype == np.uint8
                and ids.ndim == 2 and xyz.shape == (*ids.shape, 3)):
            raise ValueError('expected float32 XYZ [H,W,3] and uint8 ids [H,W]')
        used = xyz[ids != 0]
        if not np.isfinite(used).all() or (used < 0).any():
            raise ValueError('invalid coordinates on charted vertices')
        self.xyz, self.ids, (self.H, self.W) = xyz, ids, ids.shape
        self._n = {}

    def p(self, i, j):
        return tuple(float(a) for a in self.xyz[i, j])

    def normal(self, i, j):
        if (i, j) not in self._n:
            self._n[(i, j)] = self._normal(i, j)
        return self._n[(i, j)]

    def _normal(self, i, j):
        ids, cid = self.ids, int(self.ids[i, j])
        if cid == 0 or not (0 < i < self.H - 1 and 0 < j < self.W - 1):
            return None
        if any(int(ids[a, b]) != cid for a, b in ((i, j - 1), (i, j + 1), (i - 1, j), (i + 1, j))):
            return None
        ax, ay, az = (r - l for r, l in zip(self.p(i, j + 1), self.p(i, j - 1)))
        bx, by, bz = (d - u for d, u in zip(self.p(i + 1, j), self.p(i - 1, j)))
        nx, ny, nz = ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx
        n = math.sqrt(nx * nx + ny * ny + nz * nz)
        return (nx / n, ny / n, nz / n) if n > 1e-10 else None

    def frame(self, r, c):
        """(position, unit normal) of image pixel (r, c), or None if black."""
        v, u = (r + 0.5) / SCALE, (c + 0.5) / SCALE
        i, j = math.floor(v), math.floor(u)
        ty, tx = ((r % SCALE)+0.5)/SCALE, ((c % SCALE)+0.5)/SCALE
        if not (0 <= i < self.H - 1 and 0 <= j < self.W - 1):
            return None
        cid = int(self.ids[i, j])
        if cid == 0 or any(int(self.ids[a, b]) != cid for a, b in ((i, j + 1), (i + 1, j), (i + 1, j + 1))):
            return None
        n = self.normal(i + (ty >= 0.5), j + (tx >= 0.5))
        if n is None:
            return None
        p00, p01, p10, p11 = self.p(i, j), self.p(i, j + 1), self.p(i + 1, j), self.p(i + 1, j + 1)
        pos = tuple(lerp(lerp(a, b, tx), lerp(c_, d, tx), ty) for a, b, c_, d in zip(p00, p01, p10, p11))
        return pos, n


def half_up(v):
    return int(math.floor(v + 0.5))


def grid(n, start=32, stride=64, count=64):
    return [start + stride * k for k in range(count) if start + stride * k < n]


def verify(xyz, ids, slab, ctroot, *, start=32, stride=64, count=64, cache=48, examples=10):
    """Check slab [17,20H,20W] uint8 at pixels start+stride*k (k<count) per axis, all depths."""
    mesh, ct = Mesh(xyz, ids), CT(ctroot, cache)
    shape = (len(DEPTHS), SCALE * mesh.H, SCALE * mesh.W)
    if not isinstance(slab, np.ndarray) or slab.dtype != np.uint8 or slab.shape != shape:
        raise ValueError(f'expected uint8 slab {shape}')
    rows, cols = grid(shape[1], start, stride, count), grid(shape[2], start, stride, count)
    probes = mism = valid = max_abs = 0
    ex = []
    for r in rows:
        for c in cols:
            f = mesh.frame(r, c)
            got = [int(g) for g in slab[:, r, c]]
            for d, k in enumerate(DEPTHS):
                exp = 0
                if f:
                    s = k - 13.5
                    exp = half_up(ct.trilinear(*(p + s * n for p, n in zip(*f))))
                    valid += 1
                probes += 1
                diff = abs(got[d] - exp)
                if diff:
                    mism += 1
                    max_abs = max(max_abs, diff)
                    if len(ex) < examples:
                        ex.append(dict(depth=k, row=r, col=c, expected=exp, got=got[d]))
    return dict(probes=probes, mismatches=mism, valid_points=valid, max_abs=max_abs,
                grid=[len(rows), len(cols)], chunk_reads=ct.reads, examples=ex)
