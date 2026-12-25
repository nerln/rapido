"""Reader V3 ink preview of one window on a large registered mesh.

Only the mesh cells under uncached Rapido tiles that intersect the window are
rendered, into one local slab per read, with node normals equal to the global
layout. Cached and fresh tile predictions are then blended in global tile order,
so the window is bit-identical to Volume.full(mesh) followed by
rapido.infer.blend. No global slab, map or volume is allocated.
CT chunk keys are plain "z/y/x" strings. Windows are (x, y, w, h) in pixels.
"""
from collections import OrderedDict
from numbers import Integral

import numpy as np
import torch

from layout import chunk_keys, layout
from mesh_render import Volume
from rapido import infer

TILE = infer.TILE
PLANES = infer.Z1 - infer.Z0    # 17 rendered planes
PIXELS = 20                     # rendered pixels per mesh cell (mesh_render)
MID = 8                         # center plane
MAX_SIDE = 1536
MAX_NODES = 50001               # mesh_render accepts at most 50000 cells per axis
CHUNK = 128


def _frozen(a):
    a.flags.writeable = False
    return a


def _integer(v):
    return isinstance(v, Integral) and not isinstance(v, bool)


def _device(device):
    try:
        d = torch.device(device)
    except (RuntimeError, TypeError, ValueError):
        raise ValueError(f"invalid device {device!r}") from None
    available = {"cpu": True, "mps": torch.backends.mps.is_available(), "cuda": torch.cuda.is_available()}
    if not available.get(d.type, False):
        raise ValueError(f"device {device!r} is not available")
    return d


class Focus:
    """Window reads over one immutable mesh snapshot, CT provider and forward.

    The cache maps a global tile origin (row, col) to (prediction, center plane),
    or None for an all-zero tile, in least recently used order.
    """

    def __init__(self, mesh, shape, fetch, forward, device="cpu", cache_tiles=128):
        xyz, ids = mesh
        if (not isinstance(xyz, np.ndarray) or not isinstance(ids, np.ndarray) or xyz.dtype != np.float32
                or ids.dtype != np.uint8 or ids.ndim != 2 or xyz.shape != (*ids.shape, 3)):
            raise ValueError("expected float32 XYZ [H,W,3] and uint8 chart ids [H,W]")
        if PIXELS * min(ids.shape) < TILE or max(ids.shape) > MAX_NODES:
            raise ValueError(f"mesh must render at least {TILE}x{TILE} pixels and have at most {MAX_NODES} nodes per axis")
        if not np.isfinite(xyz).all() or (xyz[ids != 0] < 0).any():
            raise ValueError("invalid coordinates")
        if len(shape) != 3 or not all(map(_integer, shape)):
            raise ValueError("CT shape must be three integers (ZYX)")
        if not callable(fetch) or not callable(forward):
            raise ValueError("fetch and forward must be callable")
        if not _integer(cache_tiles) or cache_tiles < 0:
            raise ValueError("cache_tiles must be a non-negative integer")
        self._xyz, self._ids = _frozen(xyz.copy()), _frozen(ids.copy())
        self._shape = Volume(shape, []).shape       # validates the CT shape
        self._fetch, self._forward = fetch, forward
        self._cube = getattr(fetch, "cube", None)   # finer blocks this provider can read on their own
        self._device, self._capacity = _device(device), int(cache_tiles)
        self.height, self.width = PIXELS * ids.shape[0], PIXELS * ids.shape[1]
        self._weight = infer.hann_weight()
        self._cache = OrderedDict()

    def plan(self, x, y, w, h):
        """Tiles in blend order, CT keys for a cold window, keys for the uncached tiles. No side effects."""
        _, tiles = self._tiles(x, y, w, h)
        missing = [t for t in tiles if t not in self._cache]
        support, rest = self._support(tiles), self._support(missing) if missing else None
        plan = dict(tiles=[list(t) for t in tiles], keys=support[3], needed=rest[3] if rest else [],
                    missing=[list(t) for t in missing])
        if self._cube:
            plan.update(cubes=support[4], needed_cubes=rest[4] if rest else [])
        return plan

    @torch.inference_mode()
    def read(self, x, y, w, h):
        """Return (uint8 [h,w] ink, uint8 [h,w] center CT plane, stats).

        stats: tiles, calls (forward calls), hits (cached tiles), empty (all-zero tiles, cached or fresh),
        keys (fetched CT keys) and fresh_empty_origins, the [global_y, global_x] origins of the tiles
        found empty by this read, in blend order (cached empty hits excluded), so that
        tiles == calls + hits + len(fresh_empty_origins). A provider with a `cube` attribute also gets
        cubes, the finer blocks that were asked of it.
        """
        window, tiles = self._tiles(x, y, w, h)
        entries = {t: self._cache[t] for t in tiles if t in self._cache}
        missing = [t for t in tiles if t not in entries]
        keys, cubes, calls, fresh_empty = [], [], 0, []
        if missing:
            fresh, keys, cubes, calls = self._compute(missing)
            entries.update(fresh)
            fresh_empty = [[int(ty), int(tx)] for ty, tx in missing if fresh[ty, tx] is None]
        ink, center = self._compose(window, tiles, entries)
        for t in tiles:                              # commit only after success, evict after composing
            self._cache[t] = entries[t]
            self._cache.move_to_end(t)
        while len(self._cache) > self._capacity:
            self._cache.popitem(last=False)
        stats = dict(tiles=len(tiles), calls=calls, hits=len(tiles) - len(missing),
                     empty=sum(entries[t] is None for t in tiles), keys=keys,
                     fresh_empty_origins=fresh_empty)
        if self._cube:
            stats["cubes"] = cubes
        return ink, center, stats

    def _tiles(self, x, y, w, h):
        if not all(map(_integer, (x, y, w, h))):
            raise ValueError("window coordinates must be integers")
        x, y, w, h = map(int, (x, y, w, h))
        if not (1 <= w <= MAX_SIDE and 1 <= h <= MAX_SIDE and x >= 0 and y >= 0
                and x + w <= self.width and y + h <= self.height):
            raise ValueError(f"window outside {self.width}x{self.height} or side outside 1..{MAX_SIDE}")
        rows = [t for t in infer.starts(self.height) if t < y + h and t + TILE > y]
        cols = [t for t in infer.starts(self.width) if t < x + w and t + TILE > x]
        return (x, y, w, h), [(r, c) for r in rows for c in cols]

    def _support(self, tiles):
        """Local layout over the bounding node box of the tiles, cells under them, pixel origin, CT keys."""
        n = self._ids.shape
        # Per tile and axis, the half-open range of cells whose pixels it covers.
        spans = [[(t // PIXELS, min((t + TILE - 1) // PIXELS, n[a] - 2) + 1) for a, t in enumerate(tile)]
                 for tile in tiles]
        # One more node on each side, so central-difference normals match the global layout.
        lo = [max(0, min(s[a][0] for s in spans) - 1) for a in (0, 1)]
        hi = [min(n[a], max(s[a][1] for s in spans) + 2) for a in (0, 1)]
        crop = np.s_[lo[0]:hi[0], lo[1]:hi[1]]
        geo = layout(self._xyz[crop], self._ids[crop])
        selected = np.zeros(geo[2].shape, bool)
        for (r0, r1), (c0, c1) in spans:
            selected[r0 - lo[0]:r1 - lo[0], c0 - lo[1]:c1 - lo[1]] = True
        cells = selected & geo[2]
        surface = [(geo[0], geo[1], cells)]
        keys = sorted(chunk_keys(surface, self._shape)) if cells.any() else []
        fine = chunk_keys(surface, self._shape, self._cube) if self._cube and cells.any() else []
        return geo, selected, (PIXELS * lo[0], PIXELS * lo[1]), keys, fine

    def _compute(self, tiles):
        geo, selected, (py, px), keys, fine = self._support(tiles)
        data = {} if not keys else self._fetch(list(keys), fine) if self._cube else self._fetch(list(keys))
        chunks = self._chunks(keys, data)
        slab = np.zeros((PLANES, *(PIXELS * (k + 1) for k in selected.shape)), np.uint8)
        Volume(self._shape, chunks)._render(geo, selected, slab)
        fresh, calls = {}, 0
        for ty, tx in tiles:
            y, x = ty - py, tx - px
            tile = infer.prepare(slab, y, x)
            if tile is None:
                fresh[ty, tx] = None
                continue
            fresh[ty, tx] = (self._predict(tile), _frozen(slab[MID, y:y + TILE, x:x + TILE].copy()))
            calls += 1
        return fresh, keys, fine, calls

    @staticmethod
    def _chunks(keys, data):
        if not isinstance(data, dict) or set(data) != set(keys):
            raise ValueError("fetch must return a dict with exactly the requested keys")
        out = []
        for k in keys:
            a = data[k]
            if (not isinstance(a, np.ndarray) or a.dtype != np.uint8 or a.shape not in ((CHUNK ** 3,), (CHUNK,) * 3)
                    or not a.flags.c_contiguous):
                raise ValueError(f"CT chunk {k} is not a contiguous uint8 128^3 block")
            out.append((tuple(map(int, k.split("/"))), a))
        return out

    def _predict(self, tile):
        out = self._forward(tile.to(self._device))
        if not isinstance(out, torch.Tensor) or tuple(out.shape) != (1, TILE, TILE) or not out.is_floating_point():
            raise ValueError(f"forward must return a floating tensor [1,{TILE},{TILE}]")
        p = out.float().cpu().numpy()[0].copy()
        if not np.isfinite(p).all():
            raise ValueError("non-finite prediction")
        return _frozen(p)

    def _compose(self, window, tiles, entries):
        """rapido.infer.blend restricted to the window: same tile order, float32 and truncation."""
        x, y, w, h = window
        total = np.zeros((h, w), np.float32)
        norm = np.zeros_like(total)
        center = np.zeros((h, w), np.uint8)
        for ty, tx in tiles:
            entry = entries[ty, tx]
            if entry is None:
                continue
            p, c = entry
            y0, y1, x0, x1 = max(ty, y), min(ty + TILE, y + h), max(tx, x), min(tx + TILE, x + w)
            win, part = np.s_[y0 - y:y1 - y, x0 - x:x1 - x], np.s_[y0 - ty:y1 - ty, x0 - tx:x1 - tx]
            center[win] = c[part]
            weight = self._weight[part]
            total[win] += weight * p[part]
            norm[win] += weight
        out = np.zeros_like(total)
        np.divide(total, norm, out=out, where=norm > 0)
        return (np.clip(out, 0, 1) * 255).astype("u1"), center
