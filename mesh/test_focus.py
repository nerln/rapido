"""Synthetic tests for focus.Focus against an independent full render and blend.

    cd core && PYTHONPATH=.:mesh python -m unittest mesh/test_focus.py -v

No real data, files or network. The CT, meshes and the nonlinear CPU torch
forward are deterministic and synthetic. References use Volume.full(mesh) and
rapido.infer.blend unchanged.
"""
import unittest
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from focus import Focus
from layout import chunk_keys
from mesh_render import Volume
from rapido import infer

TILE = infer.TILE


def make_ct(shape, seed):
    """Smooth oriented structure plus noise, with a zeroed corner block."""
    rng = np.random.default_rng(seed)
    nz, ny, nx = shape
    yy, xx = np.mgrid[:ny, :nx]
    ct = np.empty(shape, np.uint8)
    for k in range(nz):
        v = (100 + 55 * np.sin(xx / 9.0 + k / 5.0) * np.cos(yy / 13.0)
             + 35 * np.sin((xx + 2 * yy) / 31.0 - k / 7.0) + rng.normal(0, 12, (ny, nx)))
        ct[k] = np.clip(np.rint(v), 0, 255)
    ct[:, :40, :60] = 0
    return ct


def to_chunks(ct):
    """Raw zero-padded 128^3 blocks, read-only, alternately flat and 3-D."""
    full = np.pad(ct, [(0, -n % 128) for n in ct.shape])
    chunks = {}
    for idx in np.ndindex(*(n // 128 for n in full.shape)):
        block = np.ascontiguousarray(full[tuple(slice(i * 128, (i + 1) * 128) for i in idx)])
        if sum(idx) % 2:
            block = block.reshape(-1)
        block.flags.writeable = False
        chunks["/".join(map(str, idx))] = block
    return chunks


def wavy_mesh():
    """50x61 nodes (1000x1220 px): two charts, a large corner hole and a small interior hole."""
    i, j = np.mgrid[:50, :61].astype(np.float64)
    xyz = np.stack([30 + 6 * j + 1.5 * np.sin(i / 5), 30 + 6 * i + 1.5 * np.cos(j / 7),
                    128.37 + 14 * np.sin(j / 9) * np.cos(i / 11)], -1).astype(np.float32)
    ids = np.ones(i.shape, np.uint8)
    ids[:, 45:] = 2
    ids[28:, :24] = 0
    ids[10:13, 30:33] = 0
    xyz[ids == 0] = 0
    return xyz, ids


def thin_mesh():
    """20x90 nodes (400x1800 px): the minimum height, flush row tile at 16."""
    i, j = np.mgrid[:20, :90].astype(np.float64)
    xyz = np.stack([20 + 3 * j, 20 + 3 * i, 40 + 3 * np.sin(j / 6) + 0.2 * np.cos(i / 3)], -1).astype(np.float32)
    return xyz, np.ones(i.shape, np.uint8)


class Toy(torch.nn.Module):
    """Nonlinear: 17-plane conv, tanh, 1x1 conv, a tile-global term, sigmoid."""

    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(7)
        self.a = torch.nn.Conv2d(17, 4, 5, padding=2)
        self.b = torch.nn.Conv2d(4, 1, 1)
        with torch.no_grad():
            for p in self.parameters():
                p.copy_(torch.randn(p.shape, generator=g) * 0.2)

    def forward(self, x):
        h = torch.tanh(self.a(x[:, 0]))
        return torch.sigmoid(2 * (self.b(h)[:, 0] + 0.5 * h.mean()))


class Provider:
    """Immutable chunk store that records calls and can return corrupt data."""

    def __init__(self, chunks):
        self.chunks, self.calls, self.mode = chunks, [], None

    def __call__(self, keys):
        self.calls.append(list(keys))
        out = {k: self.chunks[k] for k in keys}
        first = keys[0]
        if self.mode == "missing":
            del out[first]
        elif self.mode == "extra":
            out["9/9/9"] = out[first]
        elif self.mode == "dtype":
            out[first] = out[first].astype(np.int16)
        elif self.mode == "strided":
            out[first] = np.repeat(out[first].ravel(), 2)[::2]
        elif self.mode == "size":
            out[first] = out[first].ravel()[:-1]
        elif self.mode == "shape":
            out[first] = out[first].reshape(128 * 128, 128)
        elif self.mode == "list":
            out = list(out.values())
        return out


class Forward:
    """Counting wrapper around the toy model with optional invalid outputs."""

    def __init__(self, model):
        self.model, self.calls, self.mode = model, 0, None

    def __call__(self, x):
        self.calls += 1
        y = self.model(x)
        if self.mode == "nan":
            y = y.clone()
            y[0, 5, 5] = float("nan")
        elif self.mode == "inf":
            y = y.clone()
            y[0, -1, -1] = float("inf")
        elif self.mode == "shape":
            y = y[0]
        elif self.mode == "big":
            y = torch.zeros(1, TILE + 1, TILE)
        elif self.mode == "int":
            y = (y * 255).to(torch.uint8)
        elif self.mode == "numpy":
            y = y.numpy()
        return y


class Case:
    """Synthetic scene and its independent full reference."""

    def __init__(self, mesh, shape, seed):
        self.mesh, self.shape = mesh, shape
        self.chunks = to_chunks(make_ct(shape, seed))
        self.model = Toy()
        volume = Volume(shape, [(tuple(map(int, k.split("/"))), a) for k, a in self.chunks.items()])
        self.geo, self.slab = volume.full(mesh)
        with ThreadPoolExecutor(max_workers=1) as pool:
            self.map, self.total, self.computed = infer.blend(self.slab, self.model, pool, "cpu")
        self.h, self.w = self.slab.shape[1:]

    def focus(self, cache_tiles=128, device="cpu", mesh=None):
        provider, forward = Provider(self.chunks), Forward(self.model)
        f = Focus(self.mesh if mesh is None else mesh, self.shape, provider, forward, device, cache_tiles)
        return f, provider, forward

    def tiles(self, x, y, w, h):
        return [(r, c) for r in infer.starts(self.h) for c in infer.starts(self.w)
                if r < y + h and r + TILE > y and c < x + w and c + TILE > x]

    def keys(self, tiles):
        """Chunk keys of valid cells under the tiles, from the global layout."""
        c, nc, ok = self.geo
        sel = np.zeros_like(ok)
        for r, col in tiles:
            sel[r // 20:(r + TILE + 19) // 20, col // 20:(col + TILE + 19) // 20] = True
        cells = sel & ok
        return sorted(chunk_keys([(c, nc, cells)], self.shape)) if cells.any() else []

    def empty(self, tiles):
        return len(self.empty_origins(tiles))

    def empty_origins(self, tiles):
        """[y, x] of the all-zero tiles of the reference slab, in the given (blend) order."""
        return [[r, c] for r, c in tiles if not self.slab[:, r:r + TILE, c:c + TILE].any()]


WAVY = THIN = None


def setUpModule():
    global WAVY, THIN
    WAVY = Case(wavy_mesh(), (200, 360, 430), seed=11)
    THIN = Case(thin_mesh(), (64, 100, 300), seed=12)


class Base(unittest.TestCase):
    def check(self, case, focus, window):
        x, y, w, h = window
        missing = [tuple(t) for t in focus.plan(*window)["missing"]]     # cache state before the read (plan is pure)
        ink, center, stats = focus.read(*window)
        self.assertEqual((ink.dtype, center.dtype, ink.shape, center.shape), (np.uint8, np.uint8, (h, w), (h, w)))
        np.testing.assert_array_equal(ink, case.map[y:y + h, x:x + w], err_msg=f"ink {window}")
        np.testing.assert_array_equal(center, case.slab[8, y:y + h, x:x + w], err_msg=f"center {window}")
        tiles = case.tiles(*window)
        self.assertEqual(missing, [t for t in tiles if t in set(missing)])  # subset, in blend order
        self.assertEqual(stats["tiles"], len(tiles))
        self.assertEqual(stats["empty"], case.empty(tiles))
        self.assertEqual(set(stats), {"tiles", "calls", "hits", "empty", "keys", "fresh_empty_origins"})
        self.assertEqual(stats["keys"], sorted(set(stats["keys"])))
        # Fresh empties: exactly the previously uncached tiles that are all-zero in the reference slab.
        fresh = stats["fresh_empty_origins"]
        self.assertEqual(fresh, case.empty_origins(missing))
        self.assertTrue(type(fresh) is list and all(type(o) is list and len(o) == 2 for o in fresh))
        self.assertTrue(all(type(v) is int for o in fresh for v in o))   # plain python ints
        self.assertEqual(stats["hits"], len(tiles) - len(missing))
        self.assertEqual(stats["calls"], len(missing) - len(fresh))
        self.assertEqual(stats["tiles"], stats["calls"] + stats["hits"] + len(fresh))
        self.assertLessEqual(len(fresh), stats["empty"])                 # cached empty hits are excluded
        return stats


class FixtureSanity(unittest.TestCase):
    def test_fixture_is_nontrivial(self):
        c = WAVY
        # Corrected expectation: h = 50 nodes * 20 px = 1000, and infer.starts(1000) is
        # [*range(0, 1000 - 384, 192), 1000 - 384] = [0, 192, 384, 576] + [616]. The old value
        # [0, 192, 384, 616] dropped the 576 row (and total 24 assumed 4 rows instead of 5).
        self.assertEqual((c.h, c.w), (1000, 1220))
        self.assertEqual(infer.starts(c.h), [*range(0, c.h - TILE, infer.STRIDE), c.h - TILE])
        self.assertEqual(infer.starts(c.h), [0, 192, 384, 576, 616])
        self.assertEqual(infer.starts(c.w), [0, 192, 384, 576, 768, 836])
        self.assertEqual(c.total, 5 * 6)
        self.assertTrue(0 < c.computed < c.total)                    # some empty tiles
        # Node hole ids[28:, :24] == 0 leaves pixels y >= 540, x < 480 unrendered, so both
        # row tiles 576 and 616 at column 0 are empty.
        self.assertFalse(c.slab[:, 576:, :384].any())                # hole tiles (576, 0) and (616, 0)
        self.assertEqual(c.empty_origins([(576, 0), (616, 0)]), [[576, 0], [616, 0]])
        self.assertTrue(c.slab[:, 576:960, 192:576].any())           # neighbour (576, 192) is not empty
        self.assertFalse(c.slab[:, -20:].any() or c.slab[:, :, -20:].any())   # trailing strips
        self.assertGreater(len(np.unique(c.map)), 20)
        self.assertGreater(len(np.unique(c.slab[8])), 50)
        self.assertEqual(infer.starts(THIN.h), [0, 16])


class Exactness(Base):
    def test_full_window_cold(self):
        c = WAVY
        f, provider, forward = c.focus()
        window = (0, 0, c.w, c.h)
        plan = f.plan(*window)
        self.assertEqual(plan["keys"], plan["needed"])
        self.assertEqual(plan["keys"], sorted(chunk_keys([c.geo], c.shape)))
        stats = self.check(c, f, window)
        fresh = c.empty_origins(c.tiles(*window))
        self.assertEqual(len(fresh), c.total - c.computed)
        self.assertIn([616, 0], fresh)
        self.assertIn([576, 0], fresh)
        self.assertEqual(stats, dict(tiles=c.total, calls=c.computed, hits=0,
                                     empty=c.total - c.computed, keys=plan["keys"], fresh_empty_origins=fresh))
        self.assertEqual(provider.calls, [plan["keys"]])
        self.assertEqual(forward.calls, c.computed)

    def test_tiled_windows_warm(self):
        c = WAVY
        for tw, th in ((333, 257), (384, 384), (191, 613), (1220, 7)):
            f, provider, forward = c.focus()
            calls = 0
            for y in range(0, c.h, th):
                for x in range(0, c.w, tw):
                    window = (x, y, min(tw, c.w - x), min(th, c.h - y))
                    needed = f.plan(*window)["needed"]
                    stats = self.check(c, f, window)
                    self.assertEqual(stats["keys"], needed)
                    calls += stats["calls"]
            self.assertEqual(calls, c.computed)       # every nonempty tile inferred exactly once
            self.assertEqual(forward.calls, c.computed)
            self.assertTrue(all(provider.calls))      # never called with no keys

    def test_edge_windows_cold_and_warm(self):
        c = WAVY
        W, H = c.w, c.h
        windows = [(0, 0, 1, 1), (W - 1, H - 1, 1, 1), (W - 1, 0, 1, H), (0, H - 1, W, 1),
                   (W - 20, H - 20, 20, 20), (W - 21, H - 21, 21, 21), (W - 384, H - 384, 384, 384),
                   (835, 615, 2, 2), (575, 383, 2, 2), (191, 191, 2, 2), (383, 0, 455, 1000),
                   (0, 0, 384, 384), (1, 1, 383, 383), (W - 400, 0, 400, 30), (0, 560, 500, 440)]
        rng = np.random.default_rng(5)
        for _ in range(10):
            w, h = int(rng.integers(1, W + 1)), int(rng.integers(1, H + 1))
            windows.append((int(rng.integers(0, W - w + 1)), int(rng.integers(0, H - h + 1)), w, h))
        warm, _, _ = c.focus()
        for window in windows:
            f, provider, forward = c.focus()
            plan = f.plan(*window)
            tiles = c.tiles(*window)
            self.assertEqual(plan["tiles"], [list(t) for t in tiles])
            self.assertEqual(plan["keys"], c.keys(tiles))
            self.assertEqual(plan["needed"], plan["keys"])
            stats = self.check(c, f, window)
            self.assertEqual(stats["hits"], 0)
            self.assertEqual(stats["calls"], len(tiles) - c.empty(tiles))
            self.assertEqual(stats["fresh_empty_origins"], c.empty_origins(tiles))   # cold: every empty is fresh
            self.assertEqual(stats["keys"], plan["keys"])
            self.assertEqual(provider.calls, [plan["keys"]] if plan["keys"] else [])
            self.check(c, warm, window)

    def test_zero_tile_window(self):
        c = WAVY
        f, provider, forward = c.focus()
        window = (0, 800, 150, 200)
        # Corrected expectation: rows of infer.starts(1000) = [0, 192, 384, 576, 616] meeting
        # y in [800, 1000) are 576 (576 + 384 = 960 > 800) and 616; only column 0 meets x < 150.
        # Both tiles lie in the node hole, so they are empty and need no CT keys.
        hole = [[576, 0], [616, 0]]
        self.assertEqual(c.tiles(*window), [tuple(t) for t in hole])
        self.assertEqual(c.empty_origins(c.tiles(*window)), hole)
        self.assertEqual(f.plan(*window), dict(tiles=hole, keys=[], needed=[], missing=hole))
        ink, center, stats = f.read(*window)
        self.assertEqual(stats, dict(tiles=2, calls=0, hits=0, empty=2, keys=[], fresh_empty_origins=hole))
        self.assertFalse(ink.any() or center.any())
        self.assertEqual((provider.calls, forward.calls), ([], 0))
        self.assertEqual(f.plan(*window)["missing"], [])                 # both empties were cached
        _, _, stats = f.read(*window)                                    # cached empty entries
        self.assertEqual(stats, dict(tiles=2, calls=0, hits=2, empty=2, keys=[], fresh_empty_origins=[]))
        big = (0, 600, 500, 400)                                         # cached empties plus fresh tiles
        tiles = c.tiles(*big)
        self.assertEqual(f.plan(*big)["missing"], [list(t) for t in tiles if list(t) not in hole])
        stats = self.check(c, f, big)
        self.assertEqual(stats["empty"], c.empty(tiles))
        self.assertEqual(stats["hits"], 2)
        fresh_expected = [o for o in c.empty_origins(tiles) if o not in hole]
        self.assertEqual(stats["fresh_empty_origins"], fresh_expected)  # reused hole hits excluded
        self.assertEqual(stats["empty"], len(fresh_expected) + 2)
        self.assertEqual(len(provider.calls), 1)                         # one fetch, for the fresh tiles only
        self.assertEqual(forward.calls, stats["calls"])

    def test_thin_mesh_limits(self):
        c = THIN
        f, _, _ = c.focus(device=torch.device("cpu"))
        for window in ((0, 0, 1536, 400), (264, 0, 1536, 400), (1799, 399, 1, 1), (0, 0, 1536, 1),
                       (1000, 10, 800, 380), (0, 383, 1800 - 264, 17)):
            self.check(c, f, window)
            self.check(c, c.focus()[0], window)
        for bad in ((0, 0, 1537, 1), (265, 0, 1536, 1), (0, 0, 1, 401), (0, 1, 1, 400)):
            self.assertRaises(ValueError, f.read, *bad)


class Cache(Base):
    def test_overlap_hits_and_needed(self):
        c = WAVY
        f, provider, forward = c.focus()
        a, b = (100, 100, 500, 400), (400, 300, 700, 600)
        self.check(c, f, a)
        plan = f.plan(*b)
        ta, tb = set(c.tiles(*a)), c.tiles(*b)
        missing = [t for t in tb if t not in ta]
        self.assertEqual(plan["missing"], [list(t) for t in missing])
        self.assertEqual(plan["needed"], c.keys(missing))
        self.assertTrue(set(plan["needed"]) <= set(plan["keys"]))
        stats = self.check(c, f, b)
        self.assertEqual(stats["hits"], len(ta & set(tb)))
        self.assertEqual(stats["calls"], len(missing) - c.empty(missing))
        self.assertEqual(stats["keys"], plan["needed"])
        self.assertEqual(provider.calls[-1], plan["needed"])
        n_fetch, n_fwd = len(provider.calls), forward.calls
        stats = self.check(c, f, a)
        self.assertEqual((stats["calls"], stats["hits"], stats["keys"]), (0, len(ta), []))
        self.assertEqual(stats["fresh_empty_origins"], [])
        self.assertEqual((len(provider.calls), forward.calls), (n_fetch, n_fwd))
        self.assertEqual(f.plan(*a)["needed"], [])

    def test_sparse_misses_fetch_only_their_chunks(self):
        c = WAVY
        f, provider, _ = c.focus()
        for window in ((384, 0, 836, 10), (0, 400, 1220, 200), (0, 800, 836, 200)):
            self.check(c, f, window)
        full = (0, 0, c.w, c.h)
        plan = f.plan(*full)
        self.assertEqual(plan["missing"], [[0, 0], [616, 836]])
        self.assertEqual(plan["needed"], c.keys([(0, 0), (616, 836)]))
        self.assertLess(set(plan["needed"]), set(plan["keys"]))        # strictly fewer than the bounding box
        stats = self.check(c, f, full)
        self.assertEqual((stats["hits"], stats["keys"]), (c.total - 2, plan["needed"]))
        self.assertEqual(stats["fresh_empty_origins"], c.empty_origins([(0, 0), (616, 836)]))
        self.assertEqual(provider.calls[-1], plan["needed"])

    def test_lru_eviction_after_composing(self):
        c = WAVY
        f, _, _ = c.focus(cache_tiles=3)
        a = (180, 180, 30, 30)
        stats = self.check(c, f, a)                                      # 4 tiles composed with capacity 3
        self.assertEqual((stats["tiles"], stats["hits"]), (4, 0))
        self.assertEqual(f.plan(*a)["missing"], [[0, 0]])
        stats = self.check(c, f, (0, 0, 10, 10))
        self.assertEqual((stats["tiles"], stats["hits"]), (1, 0))
        self.assertEqual(f.plan(*a)["missing"], [[0, 192]])
        stats = self.check(c, f, (200, 0, 10, 10))                       # (0,0) hit and refreshed
        self.assertEqual((stats["tiles"], stats["hits"]), (2, 1))
        self.assertEqual(f.plan(*a)["missing"], [[192, 0]])
        stats = self.check(c, f, a)
        self.assertEqual(stats["hits"], 3)

    def test_zero_capacity(self):
        c = WAVY
        f, _, forward = c.focus(cache_tiles=0)
        window = (500, 500, 300, 300)
        first = self.check(c, f, window)
        second = self.check(c, f, window)
        self.assertEqual(first, second)
        self.assertEqual(second["hits"], 0)
        self.assertEqual(second["fresh_empty_origins"], c.empty_origins(c.tiles(*window)))  # nothing reused
        self.assertEqual(forward.calls, 2 * first["calls"])

    def test_plan_is_pure(self):
        c = WAVY
        f, provider, forward = c.focus(cache_tiles=2)
        self.check(c, f, (0, 0, 10, 10))
        n_fetch, n_fwd = len(provider.calls), forward.calls
        window = (150, 150, 700, 500)
        p1, p2 = f.plan(*window), f.plan(*window)
        self.assertEqual(p1, p2)
        self.assertEqual(p1["keys"], sorted(p1["keys"]))
        self.assertEqual(p1["needed"], sorted(p1["needed"]))
        self.assertEqual(p1["tiles"], sorted(p1["tiles"]))               # y-major blend order
        self.assertNotIn([0, 0], p1["missing"])
        self.assertEqual((len(provider.calls), forward.calls), (n_fetch, n_fwd))
        stats = self.check(c, f, window)
        self.assertEqual(stats["keys"], p1["needed"])


class Errors(Base):
    def test_bad_windows(self):
        f, provider, _ = WAVY.focus()
        W, H = WAVY.w, WAVY.h
        for bad in ((-1, 0, 10, 10), (0, -1, 10, 10), (0, 0, 0, 10), (0, 0, 10, 0), (0, 0, 1537, 10),
                    (0, 0, 10, 1537), (W - 9, 0, 10, 10), (0, H - 9, 10, 10), (W, 0, 1, 1),
                    (0.0, 0, 10, 10), (0, 0, 10.5, 10), (True, 0, 10, 10), ("0", 0, 10, 10), (0, 0, None, 10)):
            self.assertRaises(ValueError, f.plan, *bad)
            self.assertRaises(ValueError, f.read, *bad)
        self.assertEqual(provider.calls, [])
        self.check(WAVY, f, (np.int64(3), np.int32(4), 50, 60))

    def test_bad_construction(self):
        xyz, ids = WAVY.mesh
        ok = dict(shape=WAVY.shape, fetch=Provider(WAVY.chunks), forward=Forward(WAVY.model))

        def make(mesh=(xyz, ids), **kw):
            return Focus(mesh, **{**ok, **kw})

        bad_meshes = [(xyz.astype(np.float64), ids), (xyz, ids.astype(np.int32)), (xyz[:, :-1], ids),
                      (xyz[:19], ids[:19]), (xyz[:, :19], ids[:, :19]), (xyz.tolist(), ids)]
        nan = xyz.copy()
        nan[5, 5, 0] = np.nan
        neg = xyz.copy()
        neg[5, 5, 2] = -1
        bad_meshes += [(nan, ids), (neg, ids)]
        for mesh in bad_meshes:
            self.assertRaises(ValueError, make, mesh)
        unavailable = ["tpu", "nonsense", "cuda:x"]
        if not torch.cuda.is_available():
            unavailable.append("cuda")
        if not torch.backends.mps.is_available():
            unavailable.append("mps")
        for device in unavailable:
            self.assertRaises(ValueError, make, device=device)
        for cache in (-1, 1.5, True, "8"):
            self.assertRaises(ValueError, make, cache_tiles=cache)
        for shape in ((200, 360), (1, 360, 430), (200.0, 360, 430)):
            self.assertRaises(ValueError, make, shape=shape)
        self.assertRaises(ValueError, make, fetch=None)
        self.assertRaises(ValueError, make, forward=None)
        small = make(shape=(150, 360, 430))                              # mesh support beyond the CT
        self.assertRaises(ValueError, small.plan, 0, 0, 100, 100)
        self.assertRaises(ValueError, small.read, 0, 0, 100, 100)

    def test_bad_fetch_data(self):
        c = WAVY
        f, provider, forward = c.focus()
        self.check(c, f, (0, 0, 10, 10))
        window = (300, 300, 400, 300)
        before = f.plan(*window)
        for mode in ("missing", "extra", "dtype", "strided", "size", "shape", "list"):
            provider.mode = mode
            n_fwd = forward.calls
            with self.assertRaises(ValueError, msg=mode):
                f.read(*window)
            self.assertEqual(forward.calls, n_fwd, mode)                # rejected before rendering/inference
            self.assertEqual(f.plan(*window), before, mode)             # cache untouched
        provider.mode = None
        self.check(c, f, window)

    def test_bad_forward_output(self):
        c = WAVY
        f, provider, forward = c.focus()
        self.check(c, f, (0, 0, 10, 10))
        window = (300, 300, 400, 300)
        before = f.plan(*window)
        for mode in ("nan", "inf", "shape", "big", "int", "numpy"):
            forward.mode = mode
            with self.assertRaises(ValueError, msg=mode):
                f.read(*window)
            self.assertEqual(f.plan(*window), before, mode)
        forward.mode = None
        stats = self.check(c, f, window)
        self.assertEqual(stats["keys"], before["needed"])


class Immutability(Base):
    def test_no_mutation_of_mesh_model_or_chunks(self):
        c = WAVY
        xyz, ids = (a.copy() for a in c.mesh)
        state = {k: v.clone() for k, v in c.model.state_dict().items()}
        f, _, _ = c.focus(mesh=(xyz, ids))
        self.check(c, f, (100, 200, 700, 500))
        np.testing.assert_array_equal(xyz, c.mesh[0])
        np.testing.assert_array_equal(ids, c.mesh[1])
        self.assertTrue(xyz.flags.writeable and ids.flags.writeable)
        xyz += 7                                                         # caller edits after construction
        ids[:] = 0
        self.check(c, f, (600, 0, 620, 1000))
        for k, v in c.model.state_dict().items():
            self.assertTrue(torch.equal(v, state[k]), k)
        self.assertTrue(all(not a.flags.writeable for a in c.chunks.values()))


if __name__ == "__main__":
    unittest.main()
