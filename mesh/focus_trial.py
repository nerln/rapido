"""Rapido Focus bounded-reading trial (PLAN.md): both subjects, one process, one verdict.

    python focus_trial.py --data ROOT --checkpoint PATH --letters PATH --out NEWDIR [--preflight]

Exit codes: 0 PASS, 1 STOP (records kept in NEWDIR), 2 refused before start (nothing written).
NEWDIR: records_343.json, records_306.json (compact per-view rows), then verdict.json, png/*.png.
Rows carry the tile list, fresh_empty_origins, fetched and planned key lists for audit.py; the record
head carries the revised-surface key list (layout.chunk_keys order, as hashed by lock.py).

Decisions where PLAN / INTERFACE / CONTRACT leave room:
 D1  Letter boxes are [x0, y0, x1, y1] in output pixels of the final joined 343 surface (frame "raw",
     ids 1..18 in order). Decimals are parsed exactly (Decimal), then floor(midpoint) - VIEW/2, clamped.
 D2  The 306 box (nodes) comes from mesh_inputs.summary, which must equal the saved report geometry
     and PLAN. Centre = 20 * (lo + f * (hi - lo)) in exact fractions.
 D3  The reference is run/{key}.after.tif and run/{key}.ct1.tif. They are used only if their SHA-256
     match the report, the report SHA-256 matches score.json (only its 'reports' and 'freeze_sha256'
     are read; prior verdicts, gates, timings are not), and the decoded map matches
     checksums.full.image. Copies at ROOT, if present, must be byte-identical to run/.
 D4  CT .zarray must be uncompressed, so the pinned file SHA-256 equals the decoded content SHA-256.
     The pinned inventory is the {key}-ct.json rows with path prefix ct/{key}/. It must equal
     layout.chunk_keys of both surfaces as built. Every block returned to any reader is
     hashed against it, and LocalCT receipts must agree. The full-map baseline is
     layout.chunk_keys(final surface only) and the saved full nonempty tile calls.
 D5  Each subject gets three LocalCT instances: Focus, audit and ablation. The audit renders the
     tile support of every view with mesh_render to count empty tiles, the expected fresh calls and
     fresh empty origins (simulated cache without eviction; capacity is checked) and also checks the
     centre plane. Every fresh empty origin must also have an all-zero region in ct1 (necessary only).
 D6  Crops are rendered by Volume._render on the cell crop of the global layout (global normals).
     Pixel r belongs to cell r // 20, so crops are translation-exact. Centre equality checks this.
 D7  Model: mesh_pair.load_forward (rapido.infer.load_v3 + make_forward(model, False) + warm-up) with
     torch.load forced to weights_only=True. It loads before NEWDIR exists: start = mkdir NEWDIR.
 D8  Preflight hashes pinned files and the checkpoint, decodes the reference TIFFs, builds geometry,
     plans with Focus(device='cpu') and stats CT block files. It never reads CT contents, loads
     the model, renders or writes.
 D9  Strict thresholds: 4 * first < full and total < full. Totals exclude the return view, but its
     map and centre must match too. Per read: fetched keys = plan['needed'] (fetch-wrapper key reads =
     len(keys)), fetched <= plan['keys'] <= revised-surface keys; 'hits' equals an independent LRU
     replay (capacity CACHE, every requested tile cached, empty or not) and
     tiles = calls + len(fresh_empty_origins) + hits.
 D10 Order is 343 then 306. If an ablation centre mismatches, that view gets no blend and the trial STOPs. Any
     exception after start writes verdict STOP with only the stage and exception type (no message, no paths).
"""
import argparse
import contextlib
import hashlib
import io
import json
import math
import re
import sys
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from fractions import Fraction as F
from pathlib import Path
from types import SimpleNamespace

import numpy as np

KEYS = ("343", "306")
NAMES = {"343": "PHerc0343", "306": "PHerc0306B"}
VIEW, CACHE, DEVICE = 640, 512, "mps"
CELL, CHUNK, PLANES, MID, LEVELS = 20, 128, 17, 8, 8
LETTERS = 18
BOX306 = (114, 248, 170, 389)            # changed nodes y0, x0, y1, x1 (exclusive), PLAN
ROWS306 = (("top", F(1, 4), (F(1, 6), F(3, 6), F(5, 6))),
           ("bottom", F(3, 4), (F(5, 6), F(3, 6), F(1, 6))))
OKS = ("tiles", "keys", "calls", "empty", "fresh_empty", "hits", "audit_center", "ablation_center",
       "ablation_counts")
STATS = {"tiles", "calls", "hits", "empty", "keys", "fresh_empty_origins"}
KEY = re.compile(r"(0|[1-9][0-9]*)/(0|[1-9][0-9]*)/(0|[1-9][0-9]*)")
HEX = re.compile(r"[0-9a-f]{64}")
STAGE = ["preflight"]


class Refused(Exception):
    """A precondition or an integrity check failed."""


def need(ok, msg):
    if not ok:
        raise Refused(msg)


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).data).hexdigest()


def keys_sha(keys):
    return sha_bytes("\n".join(sorted(keys)).encode())


def compact(obj):
    return json.dumps(obj, separators=(",", ":"), sort_keys=True, allow_nan=False)


def write_new(path, data):
    with open(path, "xb") as f:
        f.write(data)


def read_image(path, fmt):
    from PIL import Image
    with Image.open(path) as im:
        need(im.format == fmt and im.mode == "L" and getattr(im, "n_frames", 1) == 1, "image format")
        return np.array(im)


def save_png(path, img):
    from PIL import Image
    need(img.dtype == np.uint8 and img.ndim == 2, "PNG input")
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(img)).save(buf, format="PNG")
    write_new(path, buf.getvalue())
    need(np.array_equal(read_image(path, "PNG"), img), "PNG round trip")
    return sha_bytes(buf.getvalue())


def diff(a, b):
    d = np.abs(a.astype(np.int16) - b)
    return dict(pixels=int(np.count_nonzero(d)), ge8=int(np.count_nonzero(d >= LEVELS)), max_abs=int(d.max()))


# ------------------------------------------------------------------ windows and geometry

def clamp(c, n):
    return min(max(c - VIEW // 2, 0), n - VIEW)


def letter_views(doc, H, W):
    need(doc.get("frame") == "raw", "letters frame is not raw")
    rows = doc.get("letters")
    need(isinstance(rows, list) and [r.get("id") for r in rows] == list(range(1, LETTERS + 1)), "letter ids")
    views = []
    for r in rows:
        box = r.get("box")
        need(isinstance(box, list) and len(box) == 4 and
             all(isinstance(v, (int, Decimal)) and not isinstance(v, bool) for v in box), "letter box")
        x0, y0, x1, y1 = map(Decimal, box)
        need(0 <= x0 < x1 <= W and 0 <= y0 < y1 <= H, "letter box bounds")
        views.append((f"letter:{r['id']}", clamp(math.floor((x0 + x1) / 2), W), clamp(math.floor((y0 + y1) / 2), H)))
    return views


def box_views(box, H, W):
    y0, x0, y1, x1 = box
    return [(f"{name}:x={fx}", clamp(math.floor(CELL * (x0 + fx * (x1 - x0))), W),
             clamp(math.floor(CELL * (y0 + fy * (y1 - y0))), H)) for name, fy, fxs in ROWS306 for fx in fxs]


def tiles_of(deps, x, y, w, h, H, W):
    t = deps.tile
    return [[r, c] for r in deps.starts(H) if r < y + h and r + t > y for c in deps.starts(W) if c < x + w and c + t > x]


def support(deps, tiles):
    """Pixel box (y, x, h, w) covering all tiles."""
    rs, cs = [t[0] for t in tiles], [t[1] for t in tiles]
    return min(rs), min(cs), max(rs) + deps.tile - min(rs), max(cs) + deps.tile - min(cs)


def crop(deps, geo, shape, y, x, h, w):
    """Cells under a pixel box of the global layout -> (sub geometry or None, row0, col0, CT keys)."""
    r0, c0 = y // CELL, x // CELL
    r1, c1 = (min(-(-(a + n) // CELL), m) for a, n, m in ((y, h, geo[2].shape[0]), (x, w, geo[2].shape[1])))
    if r1 <= r0 or c1 <= c0:
        return None, r0, c0, []
    sub = tuple(np.ascontiguousarray(a[r0:r1, c0:c1]) for a in geo)
    return sub, r0, c0, (deps.chunk_keys([sub], shape) if sub[2].any() else [])


def render_box(deps, geo, shape, reader, y, x, h, w):
    """17 x h x w slab of exactly the pixel box, same kernel and global geometry as Volume.full."""
    sub, r0, c0, keys = crop(deps, geo, shape, y, x, h, w)
    out = np.zeros((PLANES, h, w), np.uint8)
    if keys:
        blocks = reader(keys)
        vol = deps.Volume(shape, [(tuple(map(int, k.split("/"))), blocks[k]) for k in keys])
        img = np.zeros((PLANES, CELL * (sub[2].shape[0] + 1), CELL * (sub[2].shape[1] + 1)), np.uint8)
        vol._render(sub, sub[2], img)
        oy, ox = y - CELL * r0, x - CELL * c0
        out[:] = img[:, oy:oy + h, ox:ox + w]
    return out


# ------------------------------------------------------------------ independent wrappers

class Reader:
    """Fetch wrapper: pinned-inventory gate, SHA-256 of every returned block, independent counters."""

    def __init__(self, source, inventory):
        self.source, self.inventory, self.lock = source, inventory, threading.Lock()
        self.invocations, self.reads, self.unique = 0, 0, set()
        self.begin()

    def begin(self):
        self.now, self.now_invocations, self.now_reads = set(), 0, 0

    def __call__(self, keys):
        keys = list(keys)
        need(all(isinstance(k, str) for k in keys) and len(set(keys)) == len(keys), "fetch keys")
        need(set(keys) <= self.inventory.keys(), "key outside pinned inventory")
        got = self.source(keys)
        need(isinstance(got, dict) and set(got) == set(keys), "fetch result keys")
        for k in keys:
            a = got[k]
            need(isinstance(a, np.ndarray) and a.dtype == np.uint8 and a.size == CHUNK ** 3
                 and a.flags.c_contiguous, "CT block layout")
            need(digest(a) == self.inventory[k], "CT block SHA-256")
        with self.lock:
            self.invocations += 1
            self.now_invocations += 1
            self.reads += len(keys)
            self.now_reads += len(keys)
            self.now.update(keys)
            self.unique.update(keys)
        return got

    def receipt(self):
        r = self.source.report()
        content = r.get("content")
        ok = (isinstance(content, dict) and set(content) == self.unique
              and all(content[k] == self.inventory[k] for k in self.unique)
              and r.get("chunks") == len(self.unique) and r.get("raw_bytes") == len(self.unique) * CHUNK ** 3
              and r.get("network_bytes") == 0 and "url" not in r)
        meta = r.get("metadata_sha256")
        return dict(ok=bool(ok), chunks=len(self.unique), raw_bytes=len(self.unique) * CHUNK ** 3,
                    network_bytes=r.get("network_bytes"), metadata_sha256=meta if isinstance(meta, str) else None,
                    invocations=self.invocations, key_reads=self.reads, keys=sorted(self.unique))


class Counted:
    """Forward wrapper counting actual model calls."""

    def __init__(self, fn):
        self.fn, self.calls, self.lock = fn, 0, threading.Lock()

    def __call__(self, x):
        with self.lock:
            self.calls += 1
        return self.fn(x)


@contextlib.contextmanager
def weights_only(torch):
    """Force torch.load(weights_only=True) while the pinned loader runs; yields a list of uses."""
    real, used = torch.load, []

    def load(*a, **k):
        need(k.get("weights_only", True) is True, "checkpoint load without weights_only")
        used.append(1)
        return real(*a, **dict(k, weights_only=True))
    torch.load = load
    try:
        yield used
    finally:
        torch.load = real


def _never(*_):
    raise Refused("preflight must not fetch CT or run the model")


# ------------------------------------------------------------------ preflight (read-only)

def inventory(path, key):
    prefix, inv = f"ct/{key}/", {}
    for row in json.loads(path.read_bytes()):
        need(isinstance(row, dict), "CT inventory row")
        p = row.get("path")
        if not (isinstance(p, str) and p.startswith(prefix)):
            continue
        k = p[len(prefix):]
        need(KEY.fullmatch(k) and k not in inv and row.get("bytes") == CHUNK ** 3 and row.get("zero_fill") is False
             and isinstance(row.get("sha256"), str) and HEX.fullmatch(row["sha256"]), "CT inventory row")
        inv[k] = row["sha256"]
    need(inv, "empty CT inventory")
    return inv


def pinned(root, letters, checkpoint):
    names = ["sources.json", "run/score.json"] + [n for k in KEYS for n in (
        f"run/{k}.json", f"run/{k}.after.tif", f"run/{k}.ct1.tif", f"{k}-ct.json", f"ct/{k}/.zarray")]
    paths = {n: root / n for n in names}
    paths.update(letters=Path(letters), checkpoint=Path(checkpoint))
    need(all(p.is_file() for p in paths.values()), "missing pinned input")
    return paths


def hash_all(paths):
    return {n: sha_file(p) for n, p in sorted(paths.items())}


def subject(deps, root, key, score, letters, sums):
    run = root / "run"
    rep = json.loads((run / f"{key}.json").read_bytes())
    need(score["reports"][f"{key}.json"] == sums[f"run/{key}.json"], "report SHA-256 vs score.json")
    need(rep["key"] == key and rep["name"] == NAMES[key] and rep["freeze_sha256"] == score["freeze_sha256"]
         and rep["checkpoint"] == sums["checkpoint"], "report identity or checkpoint")
    for tag in ("after", "ct1"):
        need(rep["tiffs"][f"{key}.{tag}.tif"] == sums[f"run/{key}.{tag}.tif"], "reference TIFF SHA-256")
    ref, ct1 = (read_image(run / f"{key}.{t}.tif", "TIFF") for t in ("after", "ct1"))
    H, W = rep["pixel_shape"]
    need(ref.shape == ct1.shape == (H, W) and digest(ref) == rep["checksums"]["full"]["image"], "reference arrays")
    need(deps.summary(key, root) == rep["geometry"], "geometry vs report")
    pair = deps.load_pair(key, root)
    final = pair[1]
    need(H % CELL == 0 and W % CELL == 0 and final[1].shape == (H // CELL, W // CELL), "grid vs reference")
    box = tuple(rep["geometry"]["box_yxyx_exclusive"])
    if key == "306":
        need(box == BOX306, "306 changed box vs PLAN")
        views = box_views(box, H, W)
    else:
        views = letter_views(letters, H, W)

    z = json.loads((root / "ct" / key / ".zarray").read_bytes())
    shape = tuple(z["shape"])
    need(z.get("compressor") is None and len(shape) == 3 and all(isinstance(n, int) and n > 0 for n in shape),
         "CT metadata (uncompressed 3-D required)")
    need(tuple(deps.LocalCT(root / "ct" / key).shape) == shape, "LocalCT shape")
    inv = inventory(root / f"{key}-ct.json", key)
    geos = [deps.layout(*m) for m in pair]
    geo = geos[1]
    need(set(inv) == set(deps.chunk_keys(geos, shape)), "inventory vs layout.chunk_keys")
    revised = [str(k) for k in deps.chunk_keys([geo], shape)]   # baseline: revised surface only
    full_blocks = len(revised)
    full_tiles = len(deps.starts(H)) * len(deps.starts(W))
    need(rep["full"]["calls"] == rep["expected"]["full"] and rep["full"]["total"] == rep["expected"]["total"]
         == full_tiles, "saved full counts")

    planner = deps.Focus(final, shape, _never, _never, device="cpu", cache_tiles=CACHE)
    planned, first = set(), None
    for _, x, y in views:
        tiles = tiles_of(deps, x, y, VIEW, VIEW, H, W)
        p = planner.plan(x, y, VIEW, VIEW)
        need(isinstance(p, dict) and [[int(a), int(b)] for a, b in p["tiles"]] == tiles
             and set(p["needed"]) <= set(p["keys"]), "Focus plan")
        first = first or dict(tiles=len(tiles), planned_keys=len(p["keys"]))
        planned |= set(p["keys"]) | set(crop(deps, geo, shape, y, x, VIEW, VIEW)[3])
        planned |= set(crop(deps, geo, shape, *support(deps, tiles))[3])
    need(planned <= inv.keys(), "planned keys outside pinned inventory")
    for k in sorted(planned):
        f = root / "ct" / key / k
        need(f.is_file() and f.stat().st_size == CHUNK ** 3, "CT block file")
    info = dict(name=NAMES[key], pixel_hw=[H, W], views=[dict(site=s, x=x, y=y) for s, x, y in views],
                full=dict(calls=rep["full"]["calls"], blocks=full_blocks, tiles=full_tiles),
                inventory=len(inv), first=first, planned_keys=len(planned))
    return SimpleNamespace(key=key, name=NAMES[key], H=H, W=W, ref=ref, ct1=ct1, final=final, geo=geo, shape=shape,
                           inv=inv, views=views, full_calls=rep["full"]["calls"], full_blocks=full_blocks,
                           revised=revised,
                           full_tiles=full_tiles, ct=root / "ct" / key, info=info)


def preflight(deps, data, letters, checkpoint, out):
    root, out = Path(data), Path(out)
    need(not out.exists() and out.parent.is_dir(), "--out must be a new directory in an existing parent")
    paths = pinned(root, letters, checkpoint)
    sums = hash_all(paths)
    for name in ("306.json", "343.json", "score.json"):
        if (root / name).exists():
            need((root / name).read_bytes() == (root / "run" / name).read_bytes(), "ROOT copy differs from run/")
    score = json.loads((root / "run" / "score.json").read_bytes())
    doc = json.loads(Path(letters).read_bytes(), parse_float=Decimal)
    code = deps.code()
    subjects = {k: subject(deps, root, k, score, doc, sums) for k in KEYS}
    return SimpleNamespace(out=out, paths=paths, sums=sums, code=code, subjects=subjects)


# ------------------------------------------------------------------ trial passes

def window(a, x, y):
    return a[y:y + VIEW, x:x + VIEW]


def focus_pass(deps, s, forward, png):
    reader, counted = Reader(deps.LocalCT(s.ct), s.inv), Counted(forward)
    focus = deps.Focus(s.final, s.shape, reader, counted, device=DEVICE, cache_tiles=CACHE)
    revised, lru, T = set(s.revised), OrderedDict(), deps.tile
    rows, fetched = [], []
    for i, (site, x, y, role) in enumerate([(*v, "request") for v in s.views] + [(*s.views[0], "return")]):
        tiles = tiles_of(deps, x, y, VIEW, VIEW, s.H, s.W)
        missing = [t for t in tiles if tuple(t) not in lru]      # independent LRU replay
        for t in tiles:
            lru[tuple(t)] = True
            lru.move_to_end(tuple(t))
        while len(lru) > CACHE:
            lru.popitem(last=False)
        plan = focus.plan(x, y, VIEW, VIEW)
        reader.begin()
        known, n0 = set(reader.unique), counted.calls
        pred, center, st = focus.read(x, y, VIEW, VIEW)
        for a in (pred, center):
            need(isinstance(a, np.ndarray) and a.dtype == np.uint8 and a.shape == (VIEW, VIEW), "Focus output")
        need(isinstance(st, dict) and STATS <= st.keys(), "Focus stats")
        fe = st["fresh_empty_origins"]
        need(isinstance(fe, list) and all(isinstance(o, (list, tuple)) and len(o) == 2 for o in fe),
             "fresh_empty_origins")
        fe = [[int(a), int(b)] for a, b in fe]
        got = [str(k) for k in st["keys"]]
        planned = sorted(str(k) for k in plan["keys"])
        ref, ref_ct = window(s.ref, x, y), window(s.ct1, x, y)
        f = dict(tiles=int(st["tiles"]), calls=int(st["calls"]), counted_calls=counted.calls - n0,
                 hits=int(st["hits"]), empty=int(st["empty"]), fresh_empty_origins=fe,
                 keys=len(got), new_keys=len(reader.now - known),
                 fetches=reader.now_invocations, key_reads=reader.now_reads, keys_sha256=keys_sha(got),
                 plan_tiles=len(plan["tiles"]), plan_keys=len(plan["keys"]), plan_needed=len(plan["needed"]),
                 nonzero=int(np.count_nonzero(pred)))
        rows.append(dict(
            i=i, role=role, site=site, x=x, y=y, w=VIEW, h=VIEW, focus=f, tiles=tiles,
            fetched=sorted(reader.now), plan_keys=planned,
            diff=dict(map=diff(pred, ref), center=diff(center, ref_ct)),
            sha=dict(focus=digest(pred), reference=digest(ref), ct=digest(center), reference_ct=digest(ref_ct)),
            png={k: save_png(png / f"{s.key}_{i:02d}_{k}.png", a)
                 for k, a in (("focus", pred), ("reference", ref), ("ct", center))},
            ok=dict(tiles=[[int(a), int(b)] for a, b in plan["tiles"]] == tiles and f["tiles"] == len(tiles),
                    hits=f["hits"] == len(tiles) - len(missing),
                    fresh_empty=fe == [t for t in missing if t in fe]          # unique, fresh, blend order
                    and f["tiles"] == f["calls"] + len(fe) + f["hits"]
                    and all(not s.ct1[a:a + T, b:b + T].any() for a, b in fe),  # necessary, not sufficient
                    keys=len(set(got)) == len(got) == reader.now_reads and set(got) == reader.now == set(plan["needed"])
                    and reader.now <= set(planned) <= revised)))
        fetched.append(set(reader.now))
    return rows, fetched, reader.receipt()


def audit_pass(deps, s, rows):
    """Independent empty-tile and fresh-call expectations from a separate render of each tile support."""
    reader, seen_full, seen = Reader(deps.LocalCT(s.ct), s.inv), set(), set()
    for row in rows:
        x, y, f, T = row["x"], row["y"], row["focus"], deps.tile
        tiles = [tuple(t) for t in tiles_of(deps, x, y, VIEW, VIEW, s.H, s.W)]
        by, bx, bh, bw = support(deps, tiles)
        slab = render_box(deps, s.geo, s.shape, reader, by, bx, bh, bw)
        empty = {t for t in tiles if not slab[:, t[0] - by:t[0] - by + T, t[1] - bx:t[1] - bx + T].any()}
        exp = dict(calls=sum(t not in empty and t not in seen_full for t in tiles), empty=len(empty),
                   fresh_empty=[list(t) for t in tiles if t in empty and t not in seen],
                   center=diff(slab[MID, y - by:y - by + VIEW, x - bx:x - bx + VIEW], window(s.ct1, x, y))["pixels"])
        seen_full |= set(tiles) - empty
        seen |= set(tiles)
        row["audit"] = exp
        row["ok"].update(calls=f["calls"] == f["counted_calls"] == exp["calls"],
                         empty=f["empty"] == exp["empty"] and f["fresh_empty_origins"] == exp["fresh_empty"],
                         audit_center=exp["center"] == 0)
    return len(seen) <= CACHE, reader.receipt()


def ablation_pass(deps, s, rows, forward, png):
    """New VIEW x VIEW grid per request: render only the visible field, plain rapido.infer.blend."""
    reader, counted = Reader(deps.LocalCT(s.ct), s.inv), Counted(forward)
    with ThreadPoolExecutor(max_workers=1) as pool:
        for row in rows:
            if row["role"] != "request":
                continue
            x, y = row["x"], row["y"]
            reader.begin()
            slab = render_box(deps, s.geo, s.shape, reader, y, x, VIEW, VIEW)
            a = dict(keys=len(reader.now), keys_sha256=keys_sha(reader.now), center=diff(slab[MID], window(s.ct1, x, y)))
            ok = False
            if a["center"]["pixels"] == 0:
                n0 = counted.calls
                pred, total, calls = deps.blend(slab, counted, pool, DEVICE)
                need(pred.dtype == np.uint8 and pred.shape == (VIEW, VIEW), "ablation output")
                a.update(tiles=int(total), calls=int(calls), counted_calls=counted.calls - n0,
                         map=diff(pred, window(s.ref, x, y)), sha=digest(pred),
                         png=save_png(png / f"{s.key}_{row['i']:02d}_ablation.png", pred))
                ok = a["tiles"] == len(deps.starts(VIEW)) ** 2 and a["calls"] == a["counted_calls"]
            row["ablation"] = a
            row["ok"].update(ablation_center=a["center"]["pixels"] == 0, ablation_counts=ok)
    return reader.receipt()


def summarize(s, rows, fetched, receipts, capacity):
    req, ret = rows[:-1], rows[-1]
    unique = set().union(*fetched[:-1])
    cover = np.zeros((s.H, s.W), bool)
    for r in req:
        cover[r["y"]:r["y"] + VIEW, r["x"]:r["x"] + VIEW] = True
    abl = [r["ablation"] for r in req if "map" in r["ablation"]]
    first = req[0]["focus"]
    focus = {k: sum(r["focus"][k] for r in req) for k in ("tiles", "calls", "hits", "empty", "fetches", "key_reads", "nonzero")}
    focus.update(unique_blocks=len(unique), raw_bytes=len(unique) * CHUNK ** 3,
                 map_mismatch=sum(r["diff"]["map"]["pixels"] for r in req),
                 center_mismatch=sum(r["diff"]["center"]["pixels"] for r in req))
    agg = dict(
        requests=len(req), coverage_pixels=int(cover.sum()), focus=focus,
        full=dict(calls=s.full_calls, blocks=s.full_blocks, tiles=s.full_tiles),
        thresholds=dict(first_calls_lt=s.full_calls / 4, first_blocks_lt=s.full_blocks / 4,
                        total_calls_lt=s.full_calls, total_blocks_lt=s.full_blocks),
        first=dict(site=req[0]["site"], x=req[0]["x"], y=req[0]["y"], calls=first["calls"], blocks=len(fetched[0])),
        returned=dict(ret["focus"], map_mismatch=ret["diff"]["map"]["pixels"],
                      center_mismatch=ret["diff"]["center"]["pixels"]),
        ablation=dict(views=len(abl), calls=sum(a["calls"] for a in abl), tiles=sum(a["tiles"] for a in abl),
                      unique_blocks=receipts["ablation"]["chunks"], key_reads=receipts["ablation"]["key_reads"],
                      map_pixels=sum(a["map"]["pixels"] for a in abl), map_ge8=sum(a["map"]["ge8"] for a in abl),
                      max_abs=max((a["map"]["max_abs"] for a in abl), default=0),
                      center_mismatch=sum(r["ablation"]["center"]["pixels"] for r in req)),
        receipts={n: {k: v for k, v in rc.items() if k != "keys"} for n, rc in receipts.items()})
    checks = dict(
        maps_exact=all(r["diff"]["map"]["pixels"] == 0 for r in rows),
        centers_exact=all(r["diff"]["center"]["pixels"] == 0 for r in rows),
        **{k: all(r["ok"][k] for r in rows if k in r["ok"]) for k in OKS},
        cache_capacity=capacity,
        ct_receipts=all(rc["ok"] for rc in receipts.values())
        and len({rc["metadata_sha256"] for rc in receipts.values()}) == 1,
        first_view_below_quarter=4 * first["calls"] < s.full_calls and 4 * len(fetched[0]) < s.full_blocks,
        fewer_after_requests=focus["calls"] < s.full_calls and len(unique) < s.full_blocks,
        nonempty_prediction=focus["nonzero"] > 0,
        return_free=ret["focus"]["calls"] == ret["focus"]["counted_calls"] == 0 and not fetched[-1]
        and ret["focus"]["keys"] == 0)
    return agg, checks


def run(deps, ctx, forward):
    """Called after NEWDIR (and png/) exist. Writes records first, then verdict.json once."""
    out, subjects = ctx.out, {}
    try:
        for key in KEYS:
            s = ctx.subjects[key]
            STAGE[0] = f"{key} focus"
            rows, fetched, rf = focus_pass(deps, s, forward, out / "png")
            STAGE[0] = f"{key} audit"
            capacity, ra = audit_pass(deps, s, rows)
            STAGE[0] = f"{key} ablation"
            rb = ablation_pass(deps, s, rows, forward, out / "png")
            STAGE[0] = f"{key} records"
            receipts = dict(focus=rf, audit=ra, ablation=rb)
            agg, checks = summarize(s, rows, fetched, receipts, capacity)
            head = dict(key=key, name=s.name, view=VIEW, cache_tiles=CACHE, device=DEVICE, pixel_hw=[s.H, s.W],
                        ct_shape=list(s.shape), inventory_blocks=len(s.inv), inventory_sha256=keys_sha(s.inv),
                        revised_blocks=len(s.revised), revised_keys=s.revised, receipts=receipts)
            data = compact(dict(head, rows=rows)).encode()
            write_new(out / f"records_{key}.json", data)
            subjects[key] = dict(agg, checks=checks, passed=all(checks.values()), records_sha256=sha_bytes(data))
        STAGE[0] = "score"
        same = dict(inputs_unchanged=hash_all(ctx.paths) == ctx.sums, code_unchanged=deps.code() == ctx.code)
        ok = all(same.values()) and all(v["passed"] for v in subjects.values())
        result = dict(verdict="PASS" if ok else "STOP", checks=same)
    except Exception as e:  # technical failure after start is STOP
        err = dict(stage=STAGE[0], type=type(e).__name__)
        if isinstance(e, Refused):
            err["check"] = str(e)   # own fixed messages only, never paths
        result = dict(verdict="STOP", error=err)
    result.update(subjects=subjects, inputs=ctx.sums, code=ctx.code, versions=deps.versions(),
                  plan=dict(view=VIEW, cache_tiles=CACHE, device=DEVICE, ge_levels=LEVELS, order=list(KEYS)))
    write_new(out / "verdict.json", compact(result).encode())
    return result["verdict"]


# ------------------------------------------------------------------ runtime wiring

def real_deps():
    import platform
    import PIL
    import torch
    import focus
    import focus_ct
    import layout
    import mesh_inputs
    import mesh_pair
    import mesh_render
    from rapido import infer, metal, reader
    need((infer.TILE, infer.STRIDE, infer.Z1 - infer.Z0) == (384, 192, PLANES), "rapido tile constants")
    mods = (focus, focus_ct, layout, mesh_inputs, mesh_pair, mesh_render, infer, metal, reader)

    def code():
        out = {m.__name__: sha_file(m.__file__) for m in mods}
        out.update(focus_trial=sha_file(__file__), **{"mesh_render.dylib": sha_file(mesh_render.KERNEL)})
        return out

    def load_forward(checkpoint, device):
        with weights_only(torch) as used:
            forward = mesh_pair.load_forward(str(checkpoint), device)
        need(used, "checkpoint not loaded through torch.load(weights_only=True)")
        return forward

    return SimpleNamespace(
        load_pair=mesh_inputs.load_pair, summary=mesh_inputs.summary, layout=layout.layout,
        chunk_keys=layout.chunk_keys, Volume=mesh_render.Volume, Focus=focus.Focus, LocalCT=focus_ct.LocalCT,
        blend=infer.blend, starts=infer.starts, tile=infer.TILE, code=code, load_forward=load_forward,
        versions=lambda: dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__,
                              pillow=PIL.__version__))


def main(argv=None, deps=None):
    ap = argparse.ArgumentParser(prog="focus_trial.py", description="Rapido Focus bounded-reading trial")
    for name in ("--data", "--checkpoint", "--letters", "--out"):
        ap.add_argument(name, required=True)
    ap.add_argument("--preflight", action="store_true", help="metadata only: no render, no model, no writing")
    a = ap.parse_args(argv)
    STAGE[0] = "preflight"
    try:
        deps = deps or real_deps()
        ctx = preflight(deps, a.data, a.letters, a.checkpoint, a.out)
        if a.preflight:
            print(json.dumps(dict(inputs=ctx.sums, code=ctx.code,
                                  subjects={k: s.info for k, s in ctx.subjects.items()}), indent=1, sort_keys=True))
            return 0
        STAGE[0] = "model"
        forward = deps.load_forward(Path(a.checkpoint), DEVICE)
        ctx.out.mkdir()
        (ctx.out / "png").mkdir()
    except Exception as e:
        print(f"REFUSED in {STAGE[0]} ({type(e).__name__}): {e}", file=sys.stderr)
        return 2
    verdict = run(deps, ctx, forward)
    print(verdict)
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
