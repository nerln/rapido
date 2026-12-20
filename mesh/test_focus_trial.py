"""CPU synthetic tests for focus_trial.py. No dylib, torch, model, network or real data.

Fakes: renderer (cell value from global geometry), tile blend (64/32 Hann, context-normalized forward),
a minimal Focus honouring INTERFACE stats and LocalCT reading sparse local block files.
Real: layout.py. Run from mesh/:  FOCUS_WORK=WORK python -m unittest test_focus_trial
The Audit tests score synthetic trial output with WORK/audit.py (skipped if it is not found).
"""
import contextlib
import functools
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
from PIL import Image

import focus_trial as ft
import layout as L

T, S, CELL, MID = 64, 32, 20, 8
NODES = (60, 80)                                  # 1200 x 1600 px
SHAPE = (128, 1280, 1664)
CHANGE = {"306": (20, 50, 40, 80), "343": (5, 30, 10, 40)}
PATCH = dict(VIEW=96, LETTERS=3, BOX306=CHANGE["306"])
LETTERS = {"frame": "raw", "letters": [
    {"id": 1, "box": [350.5, 250.0, 430.7, 320.2]},   # straddles the invalid corner
    {"id": 2, "box": [800, 600, 900.5, 700]},
    {"id": 3, "box": [1590, 1150, 1600, 1200]}]}      # clamped
w1 = np.hanning(T).astype("f")
WEIGHT = np.maximum(np.outer(w1, w1), np.float32(1e-3))


def starts(n):
    if n < T:
        raise ValueError("axis smaller than tile")
    return [*range(0, n - T, S), n - T]


def forward(raw):
    raw = np.asarray(raw)
    lo, hi = float(raw.min()), float(raw.max())
    return ((raw[MID].astype("f") - lo) / np.float32(hi - lo + 1)).astype("f")


def blend(vol, fwd, pool, device):
    h, w = vol.shape[1:]
    tiles = [(y, x) for y in starts(h) for x in starts(w)]
    total = np.zeros((h, w), "f")
    norm = np.zeros_like(total)
    n = 0
    for y, x in tiles:
        raw = vol[:, y:y + T, x:x + T]
        if not raw.any():
            continue
        total[y:y + T, x:x + T] += WEIGHT * fwd(raw)
        norm[y:y + T, x:x + T] += WEIGHT
        n += 1
    out = np.zeros_like(total)
    np.divide(total, norm, out=out, where=norm > 0)
    return (np.clip(out, 0, 1) * 255).astype("u1"), len(tiles), n


class FakeVolume:
    def __init__(self, shape, chunks):
        self.keys = {k for k, _ in chunks}

    def _render(self, geo, selected, img):
        pts, _, _ = geo
        sel = selected.astype(bool)
        for k in np.floor(pts[sel][:, 0, ::-1] / 128).astype(int):
            if tuple(k) not in self.keys:
                raise ValueError("missing chunk")
        base = ((pts[..., 0, 0] * 0.37 + pts[..., 0, 1] * 0.11).astype(int) % 200 + 30) * sel
        block = np.repeat(np.repeat(base, CELL, 0), CELL, 1)
        h, w = sel.shape
        for k in range(17):
            img[k, :CELL * h, :CELL * w] = np.where(block > 0, block + k, 0)
        return img


class FakeCT:
    def __init__(self, path):
        self.path = Path(path)
        self.meta = (self.path / ".zarray").read_bytes()
        self.shape = tuple(json.loads(self.meta)["shape"])
        self.used = {}

    def __call__(self, keys):
        out = {k: np.memmap(self.path / k, dtype="u1", mode="r") for k in keys}
        self.used.update({k: ft.digest(a) for k, a in out.items()})
        return out

    def report(self):
        return dict(chunks=len(self.used), raw_bytes=len(self.used) * 128 ** 3, network_bytes=0,
                    metadata_sha256=hashlib.sha256(self.meta).hexdigest(), content=dict(self.used))


class FakeFocus:
    """Minimal INTERFACE-shaped Focus: one bounding slab per read, LRU-free tile cache incl. empties."""

    def __init__(self, mesh, shape, fetch, fwd, device="cpu", cache_tiles=128, keep=True):
        self.geo, self.shape, self.fetch, self.fwd = L.layout(*mesh), tuple(shape), fetch, fwd
        self.H, self.W = (CELL * n for n in mesh[1].shape)
        self.cache, self.keep = {}, keep

    def _tiles(self, x, y, w, h):
        return [(r, c) for r in starts(self.H) if r < y + h and r + T > y
                for c in starts(self.W) if c < x + w and c + T > x]

    def _keys(self, tiles):
        return sorted(ft.crop(DEPS, self.geo, self.shape, *ft.support(DEPS, tiles))[3]) if tiles else []

    def plan(self, x, y, w, h):
        t = self._tiles(x, y, w, h)
        return dict(tiles=[list(v) for v in t], keys=self._keys(t),
                    needed=self._keys([v for v in t if v not in self.cache]))

    def read(self, x, y, w, h):
        tiles = self._tiles(x, y, w, h)
        miss = [t for t in tiles if t not in self.cache]
        keys, calls = self._keys(miss), 0
        if miss:
            by, bx, bh, bw = ft.support(DEPS, miss)
            slab = ft.render_box(DEPS, self.geo, self.shape, self.fetch, by, bx, bh, bw)
            for r, c in miss:
                raw = slab[:, r - by:r - by + T, c - bx:c - bx + T]
                p = None
                if raw.any():
                    p, calls = WEIGHT * self.fwd(raw), calls + 1
                self.cache[(r, c)] = (p, raw[MID].copy())
        total = np.zeros((h, w), "f")
        norm = np.zeros_like(total)
        center = np.zeros((h, w), "u1")
        for r, c in tiles:
            p, cen = self.cache[(r, c)]
            y0, y1, x0, x1 = max(r, y), min(r + T, y + h), max(c, x), min(c + T, x + w)
            dst, src = np.s_[y0 - y:y1 - y, x0 - x:x1 - x], np.s_[y0 - r:y1 - r, x0 - c:x1 - c]
            center[dst] = cen[src]
            if p is not None:
                total[dst] += p[src]
                norm[dst] += WEIGHT[src]
        out = np.zeros_like(total)
        np.divide(total, norm, out=out, where=norm > 0)
        stats = dict(tiles=len(tiles), calls=calls, hits=len(tiles) - len(miss), keys=keys,
                     empty=sum(self.cache[t][0] is None for t in tiles),
                     fresh_empty_origins=[list(t) for t in miss if self.cache[t][0] is None])
        if not self.keep:
            self.cache.clear()
        return (np.clip(out, 0, 1) * 255).astype("u1"), center, stats


class Lying(FakeFocus):
    """Reports a computed (nonempty) fresh tile as empty instead of a real one; counts stay consistent."""

    def read(self, x, y, w, h):
        miss = [list(t) for t in self._tiles(x, y, w, h) if t not in self.cache]
        pred, center, st = super().read(x, y, w, h)
        fe = st["fresh_empty_origins"]
        full = [t for t in miss if t not in fe]
        if fe and full:
            st["fresh_empty_origins"] = sorted([full[0]] + fe[1:], key=miss.index)
        return pred, center, st


class NoOrigins(FakeFocus):
    def read(self, *a):
        pred, center, st = super().read(*a)
        del st["fresh_empty_origins"]
        return pred, center, st


def mesh():
    i, j = np.mgrid[0:NODES[0], 0:NODES[1]].astype("f")
    xyz = np.stack([10 + 20 * j, 10 + 20 * i, 40 + (i + j) % 3], -1).astype("<f4")
    ids = np.ones(NODES, "u1")
    xyz[:15, :20], ids[:15, :20] = -1, 0
    return xyz, ids


def pair(key):
    new = mesh()
    old = (new[0].copy(), new[1].copy())
    y0, x0, y1, x1 = CHANGE[key]
    old[0][y0:y1, x0:x1, 2] += 1
    return old, new


def summary(key):
    return dict(shape=list(NODES), box_yxyx_exclusive=list(CHANGE[key]))


CODE = {"focus": "a" * 64, "focus_trial": "b" * 64, "mesh_render.dylib": "c" * 64, "rapido.infer": "d" * 64}
VERSIONS = dict(python="3.12.9", numpy="2.5.4", torch="2.15.0", pillow="13.0.0")
DEPS = SimpleNamespace(load_pair=lambda k, root: pair(k), summary=lambda k, root: summary(k), layout=L.layout,
                       chunk_keys=L.chunk_keys, Volume=FakeVolume, Focus=FakeFocus, LocalCT=FakeCT, blend=blend,
                       starts=starts, tile=T, code=lambda: dict(CODE), versions=lambda: dict(VERSIONS),
                       load_forward=lambda checkpoint, device: forward)


def audit_module():
    """WORK/audit.py (FOCUS_WORK, default: this folder), or None."""
    d = Path(os.environ.get("FOCUS_WORK", Path(__file__).resolve().parent)).resolve()
    if not ((d / "audit.py").is_file() and (d / "lock.py").is_file()):
        return None
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))
    import audit
    return audit


AU = audit_module()


def save_tiff(path, a):
    Image.fromarray(a).save(path, format="TIFF", compression="raw")


def build(base, tamper=None):
    root = base / "data"
    (root / "run").mkdir(parents=True)
    (root / "sources.json").write_text("[]")
    (base / "letters.json").write_text(json.dumps(LETTERS))
    (base / "ckpt.pth").write_bytes(b"synthetic weights")
    ck = hashlib.sha256(b"synthetic weights").hexdigest()
    zero = hashlib.sha256(bytes(128 ** 3)).hexdigest()
    reports = {}
    for key in ft.KEYS:
        p = pair(key)
        geo = L.layout(*p[1])
        img = np.zeros((17, CELL * NODES[0], CELL * NODES[1]), np.uint8)
        keys = L.chunk_keys([L.layout(*m) for m in p], SHAPE)
        FakeVolume(SHAPE, [(tuple(map(int, k.split("/"))), None) for k in keys])._render(geo, geo[2], img)
        ref, total, calls = blend(img, forward, None, "cpu")
        if tamper:
            tamper(key, ref)
        ct = root / "ct" / key
        ct.mkdir(parents=True)
        (ct / ".zarray").write_text(json.dumps(dict(zarr_format=2, shape=list(SHAPE), chunks=[128] * 3, dtype="|u1",
                                                    compressor=None, filters=None, fill_value=0, order="C",
                                                    dimension_separator="/")))
        rows = [dict(path="ct/999/0/0/0", bytes=1, sha256="x", zero_fill=True)]   # other prefix: ignored
        for k in keys:
            (ct / k).parent.mkdir(parents=True, exist_ok=True)
            with open(ct / k, "wb") as f:
                f.truncate(128 ** 3)                                                # sparse zero block
            rows.append(dict(path=f"ct/{key}/{k}", bytes=128 ** 3, sha256=zero, zero_fill=False, etag="e", url="u"))
        (root / f"{key}-ct.json").write_text(json.dumps(rows))
        tifs = {}
        for tag, a in (("after", ref), ("ct1", img[MID])):
            save_tiff(root / "run" / f"{key}.{tag}.tif", a)
            tifs[f"{key}.{tag}.tif"] = ft.sha_file(root / "run" / f"{key}.{tag}.tif")
        rep = dict(key=key, name=ft.NAMES[key], freeze_sha256="f" * 64, checkpoint=ck, tiffs=tifs,
                   pixel_shape=list(ref.shape), geometry=summary(key), checksums=dict(full=dict(image=ft.digest(ref))),
                   full=dict(calls=calls, total=total), expected=dict(full=calls, total=total))
        (root / "run" / f"{key}.json").write_text(json.dumps(rep))
        reports[f"{key}.json"] = ft.sha_file(root / "run" / f"{key}.json")
    (root / "run" / "score.json").write_text(json.dumps(dict(verdict="PASS", freeze_sha256="f" * 64, reports=reports)))
    return root


def argv(base, out="out", extra=()):
    return ["--data", str(base / "data"), "--checkpoint", str(base / "ckpt.pth"),
            "--letters", str(base / "letters.json"), "--out", str(base / out), *extra]


def call(args, deps=DEPS):
    buf, err = io.StringIO(), io.StringIO()
    with mock.patch.multiple(ft, **PATCH), contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
        code = ft.main(args, deps=deps)
    return code, buf.getvalue()


def load(path):
    return json.loads(Path(path).read_text())


def tree(root):
    return sorted((str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in root.rglob("*"))


class Windows(unittest.TestCase):
    def test_plan_constants(self):
        self.assertEqual([(x, y) for _, x, y in ft.box_views(ft.BOX306, 4900, 7780)],
                         [(5110, 2240), (6050, 2240), (6990, 2240), (6990, 2800), (6050, 2800), (5110, 2800)])
        doc = json.loads('{"frame":"raw","letters":[{"id":1,"box":[4992.5,684.0,5441.7,1054.8]}]}',
                         parse_float=ft.Decimal)
        with mock.patch.object(ft, "LETTERS", 1):
            self.assertEqual(ft.letter_views(doc, 2560, 6720), [("letter:1", 4897, 549)])
            for bad in ({"frame": "rotated", "letters": doc["letters"]},
                        {"frame": "raw", "letters": [{"id": 2, "box": [1, 1, 2, 2]}]},
                        {"frame": "raw", "letters": [{"id": 1, "box": [5, 1, 2, 2]}]}):
                self.assertRaises(ft.Refused, ft.letter_views, bad, 2560, 6720)

    def test_synthetic_windows_and_tiles(self):
        with mock.patch.multiple(ft, **PATCH):
            doc = json.loads(json.dumps(LETTERS), parse_float=ft.Decimal)
            self.assertEqual([(x, y) for _, x, y in ft.letter_views(doc, 1200, 1600)],
                             [(342, 237), (802, 602), (1504, 1104)])
            self.assertEqual([(x, y) for _, x, y in ft.box_views(ft.BOX306, 1200, 1600)],
                             [(1052, 452), (1252, 452), (1452, 452), (1452, 652), (1252, 652), (1052, 652)])
        tiles = ft.tiles_of(DEPS, 342, 237, 96, 96, 1200, 1600)
        self.assertEqual(len(tiles), 25)
        self.assertEqual(ft.support(DEPS, tiles), (192, 288, 192, 192))


class Units(unittest.TestCase):
    def test_inventory(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "inv.json"
            good = dict(path="ct/306/1/2/3", bytes=128 ** 3, sha256="a" * 64, zero_fill=False)
            p.write_text(json.dumps([good, dict(good, path="ct/343/0/0/0")]))
            self.assertEqual(ft.inventory(p, "306"), {"1/2/3": "a" * 64})
            for bad in (dict(good, zero_fill=True), dict(good, path="ct/306/01/2/3"), dict(good, bytes=1),
                        dict(good, sha256="A" * 64)):
                p.write_text(json.dumps([bad]))
                self.assertRaises(ft.Refused, ft.inventory, p, "306")
            p.write_text(json.dumps([good, good]))
            self.assertRaises(ft.Refused, ft.inventory, p, "306")

    def test_reader(self):
        block = np.zeros(128 ** 3, np.uint8)
        r = ft.Reader(lambda keys: {k: block for k in keys}, {"0/0/0": ft.digest(block), "0/0/1": "0" * 64})
        self.assertEqual(set(r(["0/0/0"])), {"0/0/0"})
        self.assertRaises(ft.Refused, r, ["9/9/9"])          # outside inventory
        self.assertRaises(ft.Refused, r, ["0/0/1"])          # content hash
        self.assertRaises(ft.Refused, r, ["0/0/0", "0/0/0"])
        self.assertEqual((r.unique, r.reads, r.invocations), ({"0/0/0"}, 1, 1))

    def test_weights_only(self):
        fake = SimpleNamespace(load=lambda *a, **k: k)
        real = fake.load
        with ft.weights_only(fake) as used:
            self.assertEqual(fake.load("x"), {"weights_only": True})
            self.assertRaises(ft.Refused, fake.load, "x", weights_only=False)
        self.assertEqual(len(used), 1)
        self.assertIs(fake.load, real)


class Trial(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.base = Path(cls.tmp.name)
        build(cls.base)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_preflight_writes_nothing(self):
        before = tree(self.base)
        never = SimpleNamespace(**vars(DEPS))
        never.load_forward = never.blend = never.Volume = None   # would fail if touched
        code, out = call(argv(self.base, "pre", ["--preflight"]), never)
        self.assertEqual(code, 0)
        self.assertEqual(tree(self.base), before)
        info = json.loads(out)["subjects"]
        self.assertEqual([(v["x"], v["y"]) for v in info["306"]["views"]][:2], [(1052, 452), (1252, 452)])
        self.assertNotIn(str(self.base), out)

    def test_pass(self):
        code, _ = call(argv(self.base, "ok"))
        out = self.base / "ok"
        v = load(out / "verdict.json")
        self.assertEqual((code, v["verdict"]), (0, "PASS"), v["subjects"].get("343", {}).get("checks"))
        for key, n in (("343", 3), ("306", 6)):
            s, rec = v["subjects"][key], load(out / f"records_{key}.json")
            self.assertEqual(ft.sha_file(out / f"records_{key}.json"), s["records_sha256"])
            self.assertEqual(len(rec["rows"]), n + 1)
            self.assertTrue(all(s["checks"].values()))
            self.assertEqual(s["returned"]["calls"] + s["returned"]["keys"], 0)
            self.assertGreater(s["first"]["blocks"], 0)
            self.assertEqual(s["ablation"]["views"], n)
            self.assertEqual(len(list((out / "png").glob(f"{key}_*.png"))), 4 * n + 3)
            row = rec["rows"][0]
            for k in ("x", "y", "w", "h", "tiles", "fetched", "plan_keys"):
                self.assertIn(k, row)
            self.assertEqual(rec["revised_blocks"], s["full"]["blocks"])
            self.assertEqual(len(rec["revised_keys"]), s["full"]["blocks"])
            for r in rec["rows"]:
                f = r["focus"]
                self.assertEqual(f["tiles"], f["calls"] + len(f["fresh_empty_origins"]) + f["hits"])
                self.assertEqual(f["fresh_empty_origins"], r["audit"]["fresh_empty"])
            with Image.open(out / "png" / f"{key}_00_focus.png") as im:
                self.assertEqual((im.mode, ft.digest(np.asarray(im))), ("L", row["sha"]["focus"]))
        self.assertGreater(v["subjects"]["343"]["first"]["calls"], 0)       # first view is partly valid
        first = load(out / "records_343.json")["rows"][0]["focus"]
        self.assertGreater(first["empty"], 0)
        self.assertEqual(len(first["fresh_empty_origins"]), first["empty"])
        self.assertGreater(v["subjects"]["343"]["ablation"]["map_pixels"], 0)
        for f in out.glob("*.json"):
            self.assertNotIn(str(self.base), f.read_text())
            self.assertNotIn(str(Path.home()), f.read_text())

    def test_no_cache_stops(self):
        deps = SimpleNamespace(**vars(DEPS))
        deps.Focus = functools.partial(FakeFocus, keep=False)
        code, _ = call(argv(self.base, "nocache"), deps)
        v = load(self.base / "nocache" / "verdict.json")
        self.assertEqual((code, v["verdict"]), (1, "STOP"))
        self.assertFalse(v["subjects"]["343"]["checks"]["return_free"])
        self.assertFalse(v["subjects"]["343"]["checks"]["hits"])            # LRU replay disagrees
        self.assertTrue(v["subjects"]["343"]["checks"]["maps_exact"])

    def test_lying_empty_origins_stop(self):
        deps = SimpleNamespace(**vars(DEPS))
        deps.Focus = Lying
        code, _ = call(argv(self.base, "lying"), deps)
        c = load(self.base / "lying" / "verdict.json")["subjects"]["343"]["checks"]
        self.assertEqual(code, 1)
        self.assertFalse(c["fresh_empty"])                                  # ct1 not zero there
        self.assertFalse(c["empty"])                                        # audit render disagrees
        self.assertTrue(c["maps_exact"] and c["hits"] and c["calls"])

    def test_missing_empty_origins_stops(self):
        deps = SimpleNamespace(**vars(DEPS))
        deps.Focus = NoOrigins
        code, _ = call(argv(self.base, "noorigins"), deps)
        v = load(self.base / "noorigins" / "verdict.json")
        self.assertEqual((code, v["verdict"], v["error"]["check"]), (1, "STOP", "Focus stats"))

    def test_technical_failure_stops(self):
        class Broken(FakeFocus):
            def read(self, *a):
                if self.cache:
                    raise RuntimeError("boom")
                return super().read(*a)
        deps = SimpleNamespace(**vars(DEPS))
        deps.Focus = Broken
        code, _ = call(argv(self.base, "broken"), deps)
        v = load(self.base / "broken" / "verdict.json")
        self.assertEqual((code, v["verdict"], v["error"]), (1, "STOP", {"stage": "343 focus", "type": "RuntimeError"}))

    def test_refusals(self):
        (self.base / "exists").mkdir()
        self.assertEqual(call(argv(self.base, "exists"))[0], 2)
        bad = self.base / "bad_letters.json"
        bad.write_text(json.dumps(dict(LETTERS, frame="rotated")))
        args = argv(self.base, "never")
        args[args.index("--letters") + 1] = str(bad)
        self.assertEqual(call(args)[0], 2)
        wrong = self.base / "wrong.pth"
        wrong.write_bytes(b"other")
        args = argv(self.base, "never")
        args[args.index("--checkpoint") + 1] = str(wrong)
        self.assertEqual(call(args)[0], 2)
        self.assertFalse((self.base / "never").exists())


class Mismatch(unittest.TestCase):
    def test_reference_mismatch_stops(self):
        def tamper(key, ref):
            if key == "306":
                ref[462, 1062] ^= 1
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            build(base, tamper)
            code, _ = call(argv(base, "out"))
            v = load(base / "out" / "verdict.json")
            self.assertEqual((code, v["verdict"]), (1, "STOP"))
            self.assertTrue(v["subjects"]["343"]["passed"])
            self.assertFalse(v["subjects"]["306"]["checks"]["maps_exact"])
            self.assertEqual(v["subjects"]["306"]["focus"]["map_mismatch"], 1)

    def test_tampered_block_refused(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            root = build(base)
            for k in (root / "ct" / "343").rglob("*"):
                if k.is_file() and k.name != ".zarray":
                    with open(k, "r+b") as f:
                        f.write(b"\x01")                         # size unchanged, content not pinned
            code, _ = call(argv(base, "out"))
            v = load(base / "out" / "verdict.json")
            self.assertEqual((code, v["verdict"]), (1, "STOP"))
            self.assertEqual(v["error"]["check"], "CT block SHA-256")


def frozen(base, v):
    """A lock.py-shaped frozen record for the synthetic fixture (hits by an independent cache replay)."""
    root, subjects = base / "data", {}
    H, W = CELL * NODES[0], CELL * NODES[1]
    doc = json.loads(json.dumps(LETTERS), parse_float=ft.Decimal)
    for key in ft.KEYS:
        with mock.patch.multiple(ft, **PATCH):
            views = ft.box_views(CHANGE["306"], H, W) if key == "306" else ft.letter_views(doc, H, W)
            ff, reads = FakeFocus(pair(key)[1], SHAPE, None, None), []
            for i, (_, x, y) in enumerate(views + views[:1]):
                p = ff.plan(x, y, ft.VIEW, ft.VIEW)
                reads.append(dict(x=x, y=y, ret=i == len(views), tiles=p["tiles"],
                                  hits=sum(tuple(t) in ff.cache for t in p["tiles"]),
                                  needed_sha256=AU.lock.list_sha(p["needed"])))
                ff.cache.update({tuple(t): None for t in p["tiles"]})
        revised = L.chunk_keys([L.layout(*pair(key)[1])], SHAPE)
        rep = load(root / "run" / f"{key}.json")
        subjects[key] = dict(pixel_hw=[H, W], reads=reads, revised_keys=len(revised),
                             revised_sha256=AU.lock.list_sha(revised), forecast=dict(full_calls=rep["full"]["calls"]),
                             **{f"{t}_decoded_sha256": ft.digest(ft.read_image(root / "run" / f"{key}.{t}.tif", "TIFF"))
                                for t in ("after", "ct1")})
    return dict(protocol="PLAN.md", work={"letters343.json": v["inputs"]["letters"]},
                checkpoint=dict(sha256=v["inputs"]["checkpoint"]), versions=dict(VERSIONS),
                fixtures={f"DATA/{n}": h for n, h in v["inputs"].items() if n not in ("letters", "checkpoint")},
                code={AU.code_name(n): h for n, h in CODE.items()}, subjects=subjects)


@unittest.skipIf(AU is None, "WORK/audit.py not found (set FOCUS_WORK)")
class Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.base = Path(cls.tmp.name)
        build(cls.base)
        assert call(argv(cls.base, "out"))[0] == 0
        lying = SimpleNamespace(**vars(DEPS))
        lying.Focus = Lying
        assert call(argv(cls.base, "lying"), lying)[0] == 1
        cls.fz = frozen(cls.base, load(cls.base / "out" / "verdict.json"))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def score(self, fz=None, exit_code="0", out="out"):
        with mock.patch.multiple(AU, T=T, VIEW=PATCH["VIEW"]):
            return AU.score(fz or self.fz, self.base / "data", self.base / out, exit_code)

    def copy(self):
        return json.loads(json.dumps(self.fz))

    def test_pass(self):
        r = self.score()
        self.assertEqual(r["verdict"], "PASS", r["gates"])
        json.dumps(r, allow_nan=False)
        for key in ft.KEYS:
            s = r["subjects"][key]
            self.assertTrue(all(r["gates"][key].values()), r["gates"][key])
            self.assertEqual(s["forecast"]["reads_agreeing"], s["forecast"]["reads"])
            self.assertEqual(s["mismatch"], dict(map=0, center=0))
        self.assertGreater(r["subjects"]["343"]["totals"]["fresh_empty"], 0)

    def test_frozen_disagreement_stops(self):
        fz = self.copy()
        fz["subjects"]["306"]["reads"][-1]["hits"] -= 1
        r = self.score(fz)
        self.assertEqual(r["verdict"], "STOP")
        self.assertFalse(r["subjects"]["306"]["checks"]["hits"])
        self.assertTrue(r["gates"]["343"]["count_checks"])
        fz = self.copy()
        fz["subjects"]["343"]["reads"][0]["tiles"].pop()
        self.assertFalse(self.score(fz)["gates"]["343"]["count_checks"])

    def test_lying_origins_detected_independently(self):
        r = self.score(exit_code="1", out="lying")
        self.assertEqual((r["verdict"], r["trial"]["verdict"]), ("STOP", "STOP"))
        self.assertFalse(r["subjects"]["343"]["checks"]["fresh_empty"])
        self.assertTrue(r["gates"]["343"]["maps_exact"])

    def test_fails_closed(self):
        self.assertRaises(AU.Fail, self.score, exit_code="2")              # trial refused or crashed
        self.assertRaises(AU.Fail, self.score, exit_code="1")              # exit code vs PASS verdict
        fz = self.copy()
        fz["fixtures"]["DATA/run/score.json"] = "0" * 64
        self.assertRaises(AU.Fail, self.score, fz)                         # trial inputs vs freeze
        fz = self.copy()
        fz["code"]["REPO/mesh/focus.py"] = "0" * 64
        self.assertRaises(AU.Fail, self.score, fz)                         # trial code vs freeze
        fz = self.copy()
        fz["subjects"]["343"]["revised_sha256"] = "0" * 64
        self.assertRaises(AU.Fail, self.score, fz)                         # baseline vs freeze
        shutil.copytree(self.base / "out", self.base / "tampered")
        with open(self.base / "tampered" / "records_306.json", "ab") as f:
            f.write(b" ")
        self.assertRaises(AU.Fail, self.score, out="tampered")             # records digest
        with self.assertRaises(AU.Fail):
            AU.score(self.fz, self.base / "data", self.base / "missing", "0")


if __name__ == "__main__":
    unittest.main()
