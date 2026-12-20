#!/usr/bin/env python3
"""Build a self-contained offline HTML inspection page for the paired-surface benchmark.

Usage:  python inspect_mesh.py DATA DEST

DATA must contain score.json, 306.json, 343.json and, for each key K in (306, 343),
K.before.tif, K.after.tif, K.ct0.tif, K.ct1.tif, K.input.tif as written by bench_mesh.py
(report schema in bench_mesh.py, function bench) and score_mesh.py.
The page is written to DEST/index.html. Nothing is ever overwritten. The run aborts if
DEST/index.html (or a stale partial file) already exists.

Verification performed before anything is published:
  * SHA-256 of the raw bytes of 306.json / 343.json against score.json "reports"
  * freeze_sha256, run order and speedup of each report against score.json
  * SHA-256 of every TIFF file against the "tiffs" map of its report
  * TIFF structure, single page, 8-bit greyscale ("L"), size equal to pixel_shape
  * decoded before/after bytes against checksums.initial.image and checksums.update.image
  * input mask strictly binary 0/255
  * diff.input_pixels recomputed from pixels. diff.changed_pixels and diff.outside_pixels are
    recomputed only when diff.map_mismatch == 0, because after.tif is the incremental-update
    map while the report compares the initial map with the fresh full-run map.
The verdict and gates are displayed exactly as recorded. They are never recomputed.

Dependencies: Python 3.12 standard library, numpy, Pillow (default image size limit kept).
Memory. While after.tif is decoded, before, Pillow's decoded image and the array copy are
resident, roughly 3-4 x H x W bytes (about 150 MB for a 4900 x 7780 map). Change masks are
bit-packed (1/8 byte per pixel). The finished page holds base64 PNGs and can reach tens of MB.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import html
import io
import json
import math
import os
import platform
import re
import sys
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

# ---------------------------------------------------------------------------
# Fixed presentation parameters (decided before looking at any data).
TILE = 512            # detail grid cell size, full-resolution pixels
OVERVIEW_MAX = 1600   # longest side of overview images, pixels
MAX_DETAIL = 24       # at most this many 1:1 regions per scroll (systematic sample)
THUMB_FACTOR = 4      # 512 px region -> 128 px thumbnail (box mean)
BAND = 1024           # rows processed per band in full-resolution passes
GOLD = (212, 160, 23)
BLUE = (37, 116, 230)

SCROLLS = (("306", "PHerc0306B"), ("343", "PHerc0343"))
KINDS = ("before", "after", "ct0", "ct1", "input")
DIFF_INT_KEYS = ("input_pixels", "changed_pixels", "outside_pixels", "slab_mismatch", "map_mismatch")
RUN_ORDER = {"306": ("update", "full"), "343": ("full", "update")}
RUNS = ("initial", "update", "full")
RUN_LABELS = {"initial": "Initial map", "update": "Incremental update", "full": "Full revised run"}
EXPECTED_KEYS = ("initial", "full", "update", "invalidated", "total")
FIELD_LABELS = {
    "render_s": "Geometry to slab (s)",
    "ink_s": "Slab to complete map, inference and recomposition (s)",
    "total_s": "Combined (s)",
    "calls": "Reader V3 calls (tiles)",
    "invalidated": "Invalidated tiles",
    "total": "Total tiles",
    "cache_bytes": "Retained cache (bytes)",
}
GATE_LABELS = {
    "probe": "Slow probe agrees",
    "counts": "Tile counts match independent check",
    "exact_slab": "Update slab equals full slab",
    "exact_map": "Update map equals full map",
    "nontrivial": "Input and output changed",
    "at_least_2x": "Update at least 2× faster",
}

CITE_URL = "https://scrollprize.org/data#how-to-cite"
LICENSE_URL = "https://creativecommons.org/licenses/by-nc/4.0/"
READER_V3_URL = "https://huggingface.co/domenicor046/reader-v3"
GEOMETRY_SOURCES = {
    "306": ("SirProdigle/pherc0306b-first-letters", "https://github.com/SirProdigle/pherc0306b-first-letters"),
    "343": ("Nieuwlaar/pherc343-first-letters", "https://github.com/Nieuwlaar/pherc343-first-letters"),
}
CASES = {
    "306": (
        "V0, reconstructed as it was before ARAP flattening, on the shared carrier",
        "V5R_rightend, reconstructed as it was before ARAP flattening, on the same shared carrier",
    ),
    "343": (
        "Separate charts placed rigidly, before seam work. Where charts overlap, valid vertices of w048 take precedence",
        "The published joined grid",
    ),
}

HEX64 = re.compile(r"[0-9a-fA-F]{64}")


class InspectError(Exception):
    """Any verification or safety failure. Nothing is published when raised."""


# ---------------------------------------------------------------------------
# Small helpers

def esc(s) -> str:
    return html.escape(str(s), quote=True)


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v) -> bool:
    return (_is_int(v) or isinstance(v, float)) and math.isfinite(v)


def _is_hex(v) -> bool:
    return isinstance(v, str) and HEX64.fullmatch(v) is not None


def fmt_val(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if _is_int(v):
        return f"{v:,}"
    if isinstance(v, float):
        if v == 0 or abs(v) >= 0.001:
            return f"{v:,.3f}"
        return f"{v:.3g}"
    if isinstance(v, str):
        return v
    return json.dumps(v, ensure_ascii=False, sort_keys=True)


def fmt_ratio(r: float) -> str:
    """Rounded down to 3 decimals, so a ratio just below 2 never prints as 2.000."""
    return f"{math.floor(round(r * 1000, 6)) / 1000:,.3f}×"


def fmt_bytes(v: int) -> str:
    return f"{v:,} bytes · {v / 2**30:.2f} GiB"


def pct(n: int, total: int) -> str:
    return f"{100.0 * n / total:.4f} %" if total else "–"


def _no_dupes(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise InspectError(f"duplicate JSON key {k!r}")
        d[k] = v
    return d


def _bad_const(name):
    raise InspectError(f"non-finite JSON number {name}")


def parse_json(raw: bytes, label: str):
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=_no_dupes, parse_constant=_bad_const)
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise InspectError(f"{label}: invalid JSON ({e})") from None


def sha256_file(path: str):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        st = os.fstat(f.fileno())
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest(), (st.st_size, st.st_mtime_ns, st.st_ino)


def _check_sig(path: str, sig) -> None:
    st = os.stat(path)
    if (st.st_size, st.st_mtime_ns, st.st_ino) != sig:
        raise InspectError(f"{path}: file changed after its hash was verified")


def png_url(im: Image.Image, **kw) -> str:
    buf = io.BytesIO()
    im.save(buf, format="PNG", compress_level=6, **kw)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def gray_image(a: np.ndarray) -> Image.Image:
    a = np.ascontiguousarray(a, dtype=np.uint8)
    return Image.frombytes("L", (a.shape[1], a.shape[0]), a.tobytes())


def gray_png(a: np.ndarray) -> str:
    return png_url(gray_image(a))


def rgb_png(a: np.ndarray) -> str:
    a = np.ascontiguousarray(a, dtype=np.uint8)
    return png_url(Image.frombytes("RGB", (a.shape[1], a.shape[0]), a.tobytes()))


def mask_png(mask: np.ndarray, color) -> str:
    """Exact 1:1 mask as a 2-colour palette PNG. Index 0 is fully transparent, index 1 is color."""
    m = np.ascontiguousarray(mask, dtype=np.uint8)
    if m.size and m.max() > 1:
        raise ValueError("mask must be boolean")
    im = Image.frombytes("P", (m.shape[1], m.shape[0]), m.tobytes())
    im.putpalette([0, 0, 0, *color])
    return png_url(im, transparency=0)


# ---------------------------------------------------------------------------
# Input verification

def load_reports(data: str):
    score_raw = _read(os.path.join(data, "score.json"))
    score = parse_json(score_raw, "score.json")
    if not isinstance(score, dict):
        raise InspectError("score.json: top level must be an object")
    verdict = score.get("verdict")
    if verdict not in ("PASS", "STOP"):
        raise InspectError(f"score.json: verdict must be 'PASS' or 'STOP', got {verdict!r}")
    reports = score.get("reports")
    want = {f"{k}.json" for k, _ in SCROLLS}
    if not isinstance(reports, dict) or set(reports) != want:
        raise InspectError(f"score.json: 'reports' must have exactly the keys {sorted(want)}")
    keys = {k for k, _ in SCROLLS}
    pin = score.get("freeze_sha256")
    if not _is_hex(pin):
        raise InspectError("score.json: freeze_sha256 is not a SHA-256 hex digest")
    speedup, gates = score.get("speedup"), score.get("gates")
    if not isinstance(speedup, dict) or set(speedup) != keys or not all(_is_num(v) for v in speedup.values()):
        raise InspectError(f"score.json: 'speedup' must map exactly {sorted(keys)} to numbers")
    if not isinstance(gates, dict) or set(gates) != keys or not all(
            isinstance(g, dict) and g and all(isinstance(v, bool) for v in g.values()) for g in gates.values()):
        raise InspectError(f"score.json: 'gates' must map exactly {sorted(keys)} to objects of true/false values")
    records, raws = {}, {}
    for key, expected_name in SCROLLS:
        fn = f"{key}.json"
        h = reports[fn]
        if not _is_hex(h):
            raise InspectError(f"score.json: reports[{fn!r}] is not a SHA-256 hex digest")
        raw = _read(os.path.join(data, fn))
        got = hashlib.sha256(raw).hexdigest()
        if got != h.lower():
            raise InspectError(f"{fn}: SHA-256 {got} does not match score.json ({h.lower()})")
        rec = parse_json(raw, fn)
        validate_record(rec, key, expected_name)
        if rec["freeze_sha256"] != pin:
            raise InspectError(f"{fn}: freeze_sha256 differs from score.json")
        ratio = rec["full"]["total_s"] / rec["update"]["total_s"]
        if abs(speedup[key] - ratio) > 1e-10:
            raise InspectError(f"{fn}: full/update ratio {ratio!r} differs from score.json speedup {speedup[key]!r}")
        records[key], raws[key] = rec, raw
    return score, records, raws


def _read(path: str) -> bytes:
    try:
        with open(path, "rb") as f:
            return f.read()
    except OSError as e:
        raise InspectError(f"cannot read {path}: {e}") from None


def validate_record(rec, key: str, expected_name: str) -> None:
    fn = f"{key}.json"
    if not isinstance(rec, dict):
        raise InspectError(f"{fn}: top level must be an object")
    if rec.get("key") != key:
        raise InspectError(f"{fn}: key must be {key!r}, got {rec.get('key')!r}")
    if rec.get("name") != expected_name:
        raise InspectError(f"{fn}: name must be {expected_name!r}, got {rec.get('name')!r}")
    if not _is_hex(rec.get("freeze_sha256")):
        raise InspectError(f"{fn}: freeze_sha256 is not a SHA-256 hex digest")
    if rec.get("order") != list(RUN_ORDER[key]):
        raise InspectError(f"{fn}: order must be {list(RUN_ORDER[key])}, got {rec.get('order')!r}")
    ps = rec.get("pixel_shape")
    if not (isinstance(ps, list) and len(ps) == 2 and all(_is_int(v) and v > 0 for v in ps)):
        raise InspectError(f"{fn}: pixel_shape must be [H, W] with positive integers")
    tiffs = rec.get("tiffs")
    want = {f"{key}.{k}.tif" for k in KINDS}
    if not isinstance(tiffs, dict) or set(tiffs) != want:
        raise InspectError(f"{fn}: 'tiffs' must have exactly the keys {sorted(want)}")
    for t, h in tiffs.items():
        if not _is_hex(h):
            raise InspectError(f"{fn}: tiffs[{t!r}] is not a SHA-256 hex digest")
    for run in RUNS:
        r = rec.get(run)
        if not isinstance(r, dict):
            raise InspectError(f"{fn}: '{run}' must be an object")
        for k in ("render_s", "ink_s", "total_s"):
            if not _is_num(r.get(k)) or r[k] <= 0:
                raise InspectError(f"{fn}: {run}.{k} must be a positive finite number")
        for k in ("calls", "total"):
            if not _is_int(r.get(k)) or r[k] < 0:
                raise InspectError(f"{fn}: {run}.{k} must be a non-negative integer")
    cs = rec.get("checksums")
    for run in RUNS:
        c = cs.get(run) if isinstance(cs, dict) else None
        if not isinstance(c, dict) or not (_is_hex(c.get("slab")) and _is_hex(c.get("image"))):
            raise InspectError(f"{fn}: checksums.{run} must hold slab and image SHA-256 digests")
    e = rec.get("expected")
    if not isinstance(e, dict) or not all(_is_int(e.get(k)) and e[k] >= 0 for k in EXPECTED_KEYS):
        raise InspectError(f"{fn}: expected must hold non-negative integers {list(EXPECTED_KEYS)}")
    for k in ("rss_before_checks", "rss_process_peak"):
        if not _is_int(rec.get(k)) or rec[k] < 0:
            raise InspectError(f"{fn}: {k} must be a non-negative integer")
    d = rec.get("diff")
    if not isinstance(d, dict):
        raise InspectError(f"{fn}: 'diff' must be an object")
    for k in DIFF_INT_KEYS:
        if not _is_int(d.get(k)) or d[k] < 0:
            raise InspectError(f"{fn}: diff.{k} must be a non-negative integer")


def _check_header(im: Image.Image, path: str) -> None:
    if im.format != "TIFF":
        raise InspectError(f"{path}: not a TIFF (format {im.format})")
    if im.mode != "L":
        raise InspectError(f"{path}: expected 8-bit single-channel (mode L), got mode {im.mode}")
    if getattr(im, "n_frames", 1) != 1:
        raise InspectError(f"{path}: expected a single page")


def verify_tiffs(data: str, key: str, rec) -> tuple[dict, dict, tuple[int, int]]:
    paths, sigs = {}, {}
    shape = tuple(rec["pixel_shape"])
    for kind in KINDS:
        fn = f"{key}.{kind}.tif"
        p = os.path.join(data, fn)
        if not os.path.isfile(p):
            raise InspectError(f"missing {fn}")
        digest, sig = sha256_file(p)
        if digest != rec["tiffs"][fn].lower():
            raise InspectError(f"{fn}: SHA-256 {digest} does not match {key}.json")
        try:
            with Image.open(p) as im:
                _check_header(im, fn)
                hw = (im.height, im.width)
        except InspectError:
            raise
        except Exception as e:  # Pillow raises assorted types on corrupt or oversized files
            raise InspectError(f"{fn}: unreadable TIFF ({e})") from None
        if hw != shape:
            raise InspectError(f"{fn}: size {hw[1]}x{hw[0]} differs from pixel_shape {shape[1]}x{shape[0]}")
        paths[kind], sigs[kind] = p, sig
    return paths, sigs, shape


def load_gray(path: str, sig, shape, f: int | None):
    """Decode one verified TIFF. Returns (array, overview array or None)."""
    with Image.open(path) as im:
        _check_header(im, path)
        if (im.height, im.width) != shape:
            raise InspectError(f"{path}: size changed")
        im.load()
        ov = None
        if f is not None:
            ov = np.asarray(im.reduce(f) if f > 1 else im.copy())
        arr = np.asarray(im)
    _check_sig(path, sig)
    if arr.dtype != np.uint8 or arr.shape != shape:
        raise InspectError(f"{path}: unexpected decoded layout {arr.dtype} {arr.shape}")
    if ov is not None and ov.shape != (-(-shape[0] // f), -(-shape[1] // f)):
        raise InspectError(f"{path}: unexpected overview size {ov.shape}")
    return arr, ov


def check_digest(arr: np.ndarray, want: str, fn: str, field_name: str) -> None:
    """Identify a decoded map by content, as bench_mesh.digest does."""
    if hashlib.sha256(np.ascontiguousarray(arr).data).hexdigest() != want.lower():
        raise InspectError(f"{fn}: decoded pixels do not match {field_name}")


# ---------------------------------------------------------------------------
# Pixel analysis (banded, bit-packed masks)

def analyse_input(arr: np.ndarray, band: int = BAND):
    H, W = arr.shape
    packed = np.empty((H, (W + 7) // 8), np.uint8)
    count = 0
    for r0 in range(0, H, band):
        b = arr[r0:r0 + band]
        nz = b != 0
        bad = int(np.count_nonzero(nz & (b != 255)))
        if bad:
            raise InspectError(f"input mask is not binary 0/255 ({bad} pixels with other values from row {r0})")
        count += int(np.count_nonzero(nz))
        packed[r0:r0 + band] = np.packbits(nz, axis=1)
    return packed, count


def analyse_maps(before: np.ndarray, after: np.ndarray, inp_packed: np.ndarray, band: int = BAND):
    H, W = before.shape
    chg = np.empty_like(inp_packed)
    changed = up = outside = 0
    for r0 in range(0, H, band):
        b, a = before[r0:r0 + band], after[r0:r0 + band]
        ne = b != a
        changed += int(np.count_nonzero(ne))
        up += int(np.count_nonzero(a > b))
        chg[r0:r0 + band] = np.packbits(ne, axis=1)
        inp = np.unpackbits(inp_packed[r0:r0 + band], axis=1, count=W).view(bool)
        outside += int(np.count_nonzero(ne & ~inp))
    return chg, {"changed": changed, "up": up, "down": changed - up, "outside": outside}


def bbox_packed(packed: np.ndarray, W: int):
    """(y0, x0, y1, x1), half-open, of set bits. None if empty."""
    rows = np.flatnonzero(packed.any(axis=1))
    if rows.size == 0:
        return None
    colbits = np.bitwise_or.reduce(packed, axis=0)
    cols = np.flatnonzero(np.unpackbits(colbits, count=W))
    return int(rows[0]), int(cols[0]), int(rows[-1]) + 1, int(cols[-1]) + 1


@dataclass
class Tile:
    index: int      # 1-based scanline position among non-empty grid cells
    row: int        # 0-based grid row
    col: int        # 0-based grid column
    y: int
    x: int
    h: int
    w: int
    input_px: int
    output_px: int
    outside_px: int
    up: int = 0
    down: int = 0
    urls: dict = field(default_factory=dict)


def grid_tiles(inp_packed: np.ndarray, chg_packed: np.ndarray, H: int, W: int, tile: int = TILE):
    """Fixed grid anchored at the top-left of the bounding box of changed input or output pixels.

    Cells are tile x tile (clipped to the image), cover the bounding box, never overlap and
    are numbered in scanline order. A cell is dropped only if it contains neither a changed
    input pixel nor a changed output pixel. Returns (bbox, (ny, nx), tiles)."""
    bb = bbox_packed(inp_packed | chg_packed, W)
    if bb is None:
        return None, (0, 0), []
    y0, x0, y1, x1 = bb
    ny, nx = -(-(y1 - y0) // tile), -(-(x1 - x0) // tile)
    xend = min(x0 + nx * tile, W)
    starts = np.arange(0, xend - x0, tile)
    tiles: list[Tile] = []
    for i in range(ny):
        ty = y0 + i * tile
        th = min(tile, H - ty)
        inp = np.unpackbits(inp_packed[ty:ty + th], axis=1, count=W)[:, x0:xend]
        chg = np.unpackbits(chg_packed[ty:ty + th], axis=1, count=W)[:, x0:xend]
        in_c = np.add.reduceat(inp.sum(axis=0, dtype=np.int64), starts)
        ch_c = np.add.reduceat(chg.sum(axis=0, dtype=np.int64), starts)
        out_c = np.add.reduceat((chg > inp).sum(axis=0, dtype=np.int64), starts)
        for j in range(nx):
            if in_c[j] == 0 and ch_c[j] == 0:
                continue
            tx = x0 + j * tile
            tiles.append(Tile(len(tiles) + 1, i, j, ty, tx, th, min(tile, W - tx),
                              int(in_c[j]), int(ch_c[j]), int(out_c[j])))
    return bb, (ny, nx), tiles


def systematic_selection(n: int, m: int = MAX_DETAIL) -> list[int]:
    """Content-blind, evenly spaced positions in scanline order, floor(i*(n-1)/(m-1))."""
    if n <= m:
        return list(range(n))
    if m <= 1:
        return [0] if m == 1 else []
    return [(i * (n - 1)) // (m - 1) for i in range(m)]


def pool_any(packed: np.ndarray, H: int, W: int, f: int) -> np.ndarray:
    """Boolean (ceil(H/f), ceil(W/f)). True if any full-resolution bit in the f x f block is set."""
    oh, ow = -(-H // f), -(-W // f)
    out = np.zeros((oh, ow), bool)
    row = np.zeros(ow * f, bool)
    for i in range(oh):
        blk = packed[i * f:min((i + 1) * f, H)]
        if not blk.any():
            continue
        row[:] = False
        row[:W] = np.unpackbits(np.bitwise_or.reduce(blk, axis=0), count=W).view(bool)
        out[i] = row.reshape(ow, f).any(axis=1)
    return out


def unpack_region(packed: np.ndarray, W: int, y: int, x: int, h: int, w: int) -> np.ndarray:
    return np.unpackbits(packed[y:y + h], axis=1, count=W)[:, x:x + w].view(bool)


def overview_factor(H: int, W: int, maxside: int = OVERVIEW_MAX) -> int:
    return max(1, -(-max(H, W) // maxside))


# ---------------------------------------------------------------------------
# Per-scroll processing

@dataclass
class ScrollResult:
    key: str
    H: int
    W: int
    f: int
    tile: int
    n_input: int
    stats: dict
    bbox: tuple | None
    grid: tuple
    tiles: list
    selected: list
    ov: dict
    outside_cells: int = 0   # output-changed pixels outside every grid cell
    not_shown: int = 0       # output-changed pixels outside every 1:1 crop


def process_scroll(key: str, rec, paths, sigs, shape, tile: int, max_detail: int, overview_max: int) -> ScrollResult:
    H, W = shape
    f = overview_factor(H, W, overview_max)

    arr, _ = load_gray(paths["input"], sigs["input"], shape, None)
    inp_packed, n_input = analyse_input(arr)
    del arr

    cs = rec["checksums"]
    before, ov_before = load_gray(paths["before"], sigs["before"], shape, f)
    check_digest(before, cs["initial"]["image"], f"{key}.before.tif", "checksums.initial.image")
    after, ov_after = load_gray(paths["after"], sigs["after"], shape, f)
    check_digest(after, cs["update"]["image"], f"{key}.after.tif", "checksums.update.image")
    chg_packed, stats = analyse_maps(before, after, inp_packed)

    d = rec["diff"]
    checks = [("input_pixels", n_input)]
    if d["map_mismatch"] == 0:   # otherwise the report compares with the full run, not after.tif
        checks += [("changed_pixels", stats["changed"]), ("outside_pixels", stats["outside"])]
    for name, got in checks:
        if d[name] != got:
            raise InspectError(f"{key}.json: diff.{name} = {d[name]} but the TIFFs give {got}")

    bbox, grid, tiles = grid_tiles(inp_packed, chg_packed, H, W, tile)
    selected = [tiles[i] for i in systematic_selection(len(tiles), max_detail)]

    ov = {"before": gray_png(ov_before), "after": gray_png(ov_after)}
    for t in selected:
        sl = (slice(t.y, t.y + t.h), slice(t.x, t.x + t.w))
        b, a = before[sl], after[sl]
        t.up = int(np.count_nonzero(a > b))
        t.down = int(np.count_nonzero(a < b))
        t.urls["before"] = gray_png(b)
        t.urls["after"] = gray_png(a)
        t.urls["thumb_before"] = png_url(gray_image(b).reduce(THUMB_FACTOR))
        t.urls["thumb_after"] = png_url(gray_image(a).reduce(THUMB_FACTOR))
    del before, after

    for kind in ("ct0", "ct1"):
        ct, ov_ct = load_gray(paths[kind], sigs[kind], shape, f)
        ov[kind] = gray_png(ov_ct)
        for t in selected:
            t.urls[kind] = gray_png(ct[t.y:t.y + t.h, t.x:t.x + t.w])
        del ct, ov_ct

    for t in selected:
        t.urls["mask_out"] = mask_png(unpack_region(chg_packed, W, t.y, t.x, t.h, t.w), GOLD)
        t.urls["mask_in"] = mask_png(unpack_region(inp_packed, W, t.y, t.x, t.h, t.w), BLUE)

    in_pool = pool_any(inp_packed, H, W, f)
    out_pool = pool_any(chg_packed, H, W, f)
    base = (ov_after.astype(np.uint16) * 35 // 100).astype(np.uint8)
    rgb = np.repeat(base[..., None], 3, axis=2)
    rgb[in_pool] = BLUE
    rgb[out_pool] = GOLD
    ov["change"] = rgb_png(rgb)
    del in_pool, out_pool, rgb, base, inp_packed, chg_packed

    return ScrollResult(key, H, W, f, tile, n_input, stats, bbox, grid, tiles, selected, ov,
                        outside_cells=stats["changed"] - sum(t.output_px for t in tiles),
                        not_shown=stats["changed"] - sum(t.output_px for t in selected))


# ---------------------------------------------------------------------------
# HTML

CSS = """
:root{--gold:#d4a017;--blue:#2574e6;--ink:#1c1c1e;--muted:#5d5d63;--rule:#dcdce0;--bg:#fbfbfa;--z:1}
*{box-sizing:border-box}
html{background:var(--bg)}
body{margin:0;color:var(--ink);font:16px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif}
main{max-width:1120px;margin:0 auto;padding:1.5rem 1.25rem 4rem}
h1{font-size:1.65rem;line-height:1.25;margin:.4rem 0 .5rem;font-weight:650}
h2{font-size:1.35rem;margin:3rem 0 .6rem;padding-top:1.2rem;border-top:1px solid var(--rule)}
h3{font-size:1.08rem;margin:2rem 0 .5rem}
h4{font-size:1rem;margin:0 0 .3rem}
p,li{max-width:48em}
a{color:#1f5fb4}
code{font:.88em/1.4 ui-monospace,SFMono-Regular,Menlo,monospace}
.muted{color:var(--muted)}
.small{font-size:.88rem}
table{border-collapse:collapse;margin:.6rem 0 1.1rem;font-variant-numeric:tabular-nums}
th,td{border-bottom:1px solid var(--rule);padding:.32rem .7rem;text-align:left;vertical-align:top}
th{font-weight:600;background:#f1f1ef}
td.n,th.n{text-align:right;white-space:nowrap}
tr.ratio td{border-bottom:2px solid var(--rule);color:var(--muted)}
.verdict{display:inline-block;padding:.05rem .5rem;border:1.5px solid currentColor;border-radius:3px;font-weight:650;letter-spacing:.03em}
.v-pass{color:#1d6b35}.v-stop{color:#a12a1f}
.box{border:1px solid var(--rule);background:#fff;padding:.8rem 1rem;margin:1rem 0;max-width:52em}
.orient{display:block;width:100%;max-width:730px;height:auto;font-size:13px;margin:.4rem 0}
figure{margin:0 0 1rem}
figcaption{font-size:.86rem;color:var(--muted);margin-top:.3rem;line-height:1.4}
.pair.side{display:grid;grid-template-columns:1fr 1fr;gap:1rem}
.ov{position:relative;line-height:0;background:#000}
.ov img{width:100%;height:auto;display:block}
.mk{position:absolute;border:1px dashed rgba(255,255,255,.6)}
.mk.bb{border:1px dotted rgba(255,255,255,.85)}
a.mk.sel{border:2px solid #fff;box-shadow:0 0 0 1px #000}
a.mk.sel span{position:absolute;left:-2px;top:-2px;transform:translateY(-100%);background:#000;color:#fff;font:600 11px/1.3 -apple-system,Helvetica,Arial,sans-serif;padding:0 3px;border-radius:2px}
a.mk.sel.nl span{display:none}
.legend{display:flex;flex-wrap:wrap;gap:.4rem 1.4rem;font-size:.86rem;margin:.4rem 0 1rem}
.sw{display:inline-block;width:.9em;height:.9em;vertical-align:-.1em;margin-right:.35em;border:1px solid rgba(0,0,0,.35)}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:.8rem;margin:.6rem 0 1.2rem}
a.card{display:block;border:1px solid var(--rule);background:#fff;padding:.5rem;color:inherit;text-decoration:none;font-size:.83rem;line-height:1.4}
a.card:hover{border-color:#888}
.tp{display:flex;gap:4px;margin-bottom:.35rem;line-height:0}
.tp img{image-rendering:auto;background:#000}
article.detail{border-top:1px solid var(--rule);padding:1.2rem 0 .6rem}
.quad{display:grid;grid-template-columns:repeat(2,max-content);gap:.8rem 1rem;overflow-x:auto;padding-bottom:.4rem}
.px{position:relative;line-height:0;background:#000}
.px img{display:block;width:calc(var(--w) * var(--z) * 1px);height:calc(var(--h) * var(--z) * 1px);image-rendering:pixelated;image-rendering:crisp-edges}
.px img.mo,.px img.mi{position:absolute;left:0;top:0;display:none;pointer-events:none}
.show-out .px img.mo{display:block;opacity:.62}
.show-in .px img.mi{display:block;opacity:.5}
.toolbar{position:sticky;top:0;z-index:10;background:rgba(251,251,250,.97);border-bottom:1px solid var(--rule);font-size:.88rem}
.toolbar div{max-width:1120px;margin:0 auto;padding:.45rem 1.25rem;display:flex;flex-wrap:wrap;gap:.3rem 1.4rem;align-items:center}
.toolbar label{white-space:nowrap}
details{margin:.6rem 0 1rem}
summary{cursor:pointer;color:#1f5fb4}
pre{background:#f3f3f1;border:1px solid var(--rule);padding:.7rem;overflow:auto;font:.8rem/1.4 ui-monospace,SFMono-Regular,Menlo,monospace;max-height:32rem}
.scroll-x{overflow-x:auto}
"""

# Scroll padding follows the real toolbar height (it wraps on narrow windows). Region labels on
# the overviews are hidden when a cell is narrower than 14 CSS px. Recomputed on resize and
# when a <details> block opens.
JS = """
(function(){var r=document.documentElement,t=document.getElementById('toolbar');if(t)t.hidden=false;
function bind(id,cls){var e=document.getElementById(id);if(!e)return;var f=function(){r.classList.toggle(cls,e.checked)};e.addEventListener('change',f);f();}
bind('t-out','show-out');bind('t-in','show-in');
var z=document.getElementById('t-zoom');if(z){var s=function(){var v=z.value;r.style.setProperty('--z',v==='dev'?String(1/(window.devicePixelRatio||1)):v)};z.addEventListener('change',s);s();}
var p=function(){if(t)r.style.scrollPaddingTop=(t.offsetHeight+8)+'px';
document.querySelectorAll('a.mk.sel').forEach(function(a){a.classList.toggle('nl',a.offsetWidth<14)})};
p();addEventListener('resize',p);document.addEventListener('toggle',p,true);
if(location.hash){var h=document.getElementById(decodeURIComponent(location.hash.slice(1)));if(h)h.scrollIntoView();}
})();
"""


def link(text: str, url: str | None) -> str:
    return f'<a href="{esc(url)}">{esc(text)}</a>' if url else esc(text)


def gate_cell(v) -> str:
    if v is None:
        return "<td>–</td>"
    return '<td class="v-pass">pass</td>' if v else '<td class="v-stop"><b>fail</b></td>'


def verdict_html(score, records) -> str:
    verdict = score["verdict"]
    g = score["gates"]
    failed = [(records[k]["name"], n) for k, _ in SCROLLS for n, v in g[k].items() if v is False]
    names = list(GATE_LABELS) + sorted(set().union(*(g[k] for k, _ in SCROLLS)) - set(GATE_LABELS))
    p = [f'<div class="box"><b>Protocol verdict</b> <span class="verdict v-{verdict.lower()}">{esc(verdict)}</span> '
         '<span class="small muted">as recorded in <code>score.json</code>, not recomputed here</span>']
    if failed:
        p.append('<p style="margin:.6rem 0 .2rem"><b>Failed gates</b></p><ul class="small">'
                 + "".join(f"<li>{esc(s)} · {esc(GATE_LABELS.get(n, n))} <code>{esc(n)}</code></li>" for s, n in failed)
                 + "</ul>")
    else:
        p.append('<p class="small" style="margin:.6rem 0 .2rem">No gate failed.</p>')
    p.append('<table class="small"><thead><tr><th>Gate, as recorded</th>'
             + "".join(f"<th>{esc(records[k]['name'])}</th>" for k, _ in SCROLLS) + "</tr></thead><tbody>")
    for n in names:
        if any(n in g[k] for k, _ in SCROLLS):
            p.append(f'<tr><td>{esc(GATE_LABELS.get(n, n))} <code class="muted">{esc(n)}</code></td>'
                     + "".join(gate_cell(g[k].get(n)) for k, _ in SCROLLS) + "</tr>")
    p.append("</tbody></table></div>")
    return "".join(p)


def head_html(score, records) -> str:
    names = " and ".join(esc(records[k]["name"]) for k, _ in SCROLLS)
    title = "Rapido · two surface revisions"
    p = [
        "<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">",
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">",
        "<meta name=\"referrer\" content=\"no-referrer\">",
        "<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; img-src data:; "
        "style-src 'unsafe-inline'; script-src 'unsafe-inline'\">",
        f"<title>{esc(title)}</title><style>{CSS}</style></head><body>",
        '<div class="toolbar" id="toolbar" hidden><div>'
        '<label><input type="checkbox" id="t-out"> Gold · changed prediction</label>'
        '<label><input type="checkbox" id="t-in"> Blue · changed CT input</label>'
        '<label>Detail scale <select id="t-zoom"><option value="1">1 image px = 1 CSS px</option>'
        '<option value="dev">1 image px = 1 device px</option><option value="2">2× (nearest neighbour)</option>'
        "</select></label></div></div>",
        "<main>",
        f"<h1>{esc(title)}</h1>",
        f'<p class="muted">{names}. Paired before/after maps from a fixed benchmark protocol. '
        "Everything on this page was generated offline from the recorded reports and TIFF maps, "
        "after their hashes, identities and pixel counts were verified.</p>",
        '<noscript><p class="small muted">Scripting is off. Masks stay hidden and detail crops are shown at 1 image px per CSS px.</p></noscript>',
        '<nav><a href="#s306">PHerc0306B</a> &nbsp; · &nbsp; <a href="#s343">PHerc0343</a> &nbsp; · &nbsp; <a href="#method">Figure method</a></nav>',
        ('<p class="box"><b>Timing limitation.</b> The Mac slept during both original runs. Its timer paused in sleep. '
         'Recorded ratios describe these runs only. Uninterrupted elapsed time remains unverified. '
         'The pixel comparisons and tile counts are independent of timing.</p>'
         if score.get('reports', {}).get('306.json') == '72e9df56f6f58111b00a230c1ec6be475b6265ca8c88f0caecfa180638464b20' else ''),
        verdict_html(score, records),
        "<h2 id=\"question\" style=\"border:0;margin-top:1.5rem\">Question</h2>",
        "<p>Can a Reader V3 ink-prediction map be updated from a revised XYZ mesh, using the original CT, so that the "
        "result is bit-exact to a fresh render plus inference with the same renderer, and is it at least twice as fast? "
        "Two complete surfaces are tested, in a fixed order (PHerc0306B, then PHerc0343). Each has one earlier and one "
        "revised geometry at a fixed UV resolution. Both are replays of published geometry work. "
        "No region of either surface was selected for the measurements.</p>",
        "<h3>Key timings</h3>",
        timing_table(score, records),
        "<p class=\"small muted\">Engine timer in seconds, one run of each path. "
        "Calls are the reported Reader V3 tile inferences. The ratio is the recorded <code>speedup</code>, rounded down "
        "to 3 decimals, next to the recorded 2× gate.</p>",
        "<h3>What the timings cover</h3><ul class=\"small\">",
        "<li><b>Scope.</b> From decoded geometry resident in memory and a verified local CT index, to the finished map. "
        "This includes the new layout, rendering, inference and blending. It excludes source retrieval, import and fixture "
        "reconstruction, initial model load, verification, encoding and export.</li>",
        "<li><b>Incremental update.</b> Starts from retained state (old layout, slab and predictions) created by the initial map. "
        "Copies the initial slab, re-renders only cells whose support, corner coordinates or corner normals changed "
        "(including clearing cells that disappeared), compares the full new input bytes with the prior inputs to find dirty tiles, "
        "re-runs every dirty non-empty tile, reuses the rest, and recomposes the full map in Rapido order.</li>",
        "<li><b>Full revised run.</b> A separately rendered slab of the revised mesh, then the public uncached "
        "<code>rapido.infer.blend</code>.</li>",
        "<li><b>Setup.</b> Reader V3, float32 on MPS with original pinned weights, batch size 1, two synthetic warm-ups, "
        "one Apple M4 process per scroll, same renderer, local CT, same forward pass and worker pool, no competing heavy process.</li>",
        "<li><b>Caveats.</b> Each number is a single run, so no run-to-run variance is available. The run order differs by design "
        "(PHerc0306B update first, PHerc0343 full run first), so order effects such as caching or thermal state are not separated "
        "from the method. CT pages were pre-touched before each timed section, outside the clock. The OS may still evict pages, "
        "especially on a 16 GB machine, and the timings include those faults. These are not cold-I/O results. "
        "Timings are specific to this hardware and software stack. "
        "Bit-exactness refers to our own renderer only. No equality is claimed with any other renderer, with the original authors' "
        "images, with mesh re-flattening, or with Villa.</li></ul>",
        "<h3>How to read the images</h3><ul class=\"small\">",
        "<li><b>Before</b> = initial map from the earlier geometry (<code>before.tif</code>). "
        "<b>After</b> = <b>incremental-update</b> map for the revised geometry (<code>after.tif</code>). "
        "It equals the fresh full run only if <code>map_mismatch</code> is 0. "
        "Both maps share the same UV pixel grid (20 image pixels per mesh node). A matched crop is the same UV pixel rectangle "
        "in both maps. Where the geometry changed, that rectangle samples a different place in the scroll.</li>",
        "<li><b>CT</b> = the resampled CT plane k = 14 of the 17 planes k = 6…22, offset +0.5 voxel along the "
        "<b>nearest-vertex</b> normal in grid order (sampling at XYZ + (k − 13.5)·n, trilinear, native level-0 volume). "
        "The normal sign is not a physical recto or verso claim. A zero normal gives black. "
        "CT before comes from the initial slab. CT after comes from the <b>fresh full-run</b> slab. "
        "<b>Reader V3</b> = the uint8 prediction map.</li>",
        "<li><b>Input changed</b> (blue) = pixels where any of the 17 sampled CT bytes differ between the initial slab and "
        "the freshly rendered revised slab. "
        "<b>Output changed</b> (gold) = pixels where the Reader V3 byte differs between before and the update map, brighter or darker. "
        "A gold pixel shows that a value changed. It is not evidence of ink, of a letter, or of an improvement.</li>",
        "<li>All image values are shown as recorded. There is no contrast stretching, sharpening or colour mapping. "
        "Overviews are box-averaged reductions. Detail crops are full-resolution PNG copies of the TIFF pixels, and their masks "
        "are exact per-pixel masks. All images are stored losslessly.</li></ul>",
        "<p class=\"small\">Surfaces " + " · ".join(
            f'<a href="#s{k}">{esc(records[k]["name"])}</a>' for k, _ in SCROLLS) +
        " · <a href=\"#method\">Figure method</a> · <a href=\"#credits\">Data and credits</a></p>",
    ]
    return "\n".join(p)


def timing_table(score, records) -> str:
    rows = ['<table><thead><tr><th>Surface</th><th>Path</th><th class="n">Run order</th>'
            '<th class="n">Geometry to slab (s)</th><th class="n">Slab to map (s)</th><th class="n">Combined (s)</th>'
            '<th class="n">Reader V3 calls</th></tr></thead><tbody>']
    for key, _ in SCROLLS:
        rec = records[key]
        for pos, run in enumerate(rec["order"], 1):
            r = rec[run]
            label = ("Incremental update (retained state)" if run == "update"
                     else "Full revised run (fresh render, uncached blend)")
            first = f'<td rowspan="3"><b>{esc(rec["name"])}</b></td>' if pos == 1 else ""
            rows.append(f'<tr>{first}<td>{label}</td><td class="n">{pos}</td>'
                        f'<td class="n">{r["render_s"]:,.3f}</td><td class="n">{r["ink_s"]:,.3f}</td>'
                        f'<td class="n">{r["total_s"]:,.3f}</td><td class="n">{r["calls"]:,}</td></tr>')
        g = score["gates"][key].get("at_least_2x")
        gate = ("no 2× gate recorded" if g is None else
                '<span class="v-pass">2× gate passed</span>' if g else '<span class="v-stop"><b>2× gate failed</b></span>')
        rows.append(f'<tr class="ratio"><td>Full ÷ update, combined time</td><td></td><td></td><td></td>'
                    f'<td class="n">{fmt_ratio(score["speedup"][key])}</td><td class="n">{gate}</td></tr>')
    rows.append("</tbody></table>")
    return "".join(rows)


def orientation_html(key: str, d, st) -> str:
    """Diagram of the three maps and which delta compares which pair."""
    mm = d["map_mismatch"]
    m = f"ah{key}"

    def box(x, title, file, role):
        return (f'<rect x="{x}" y="70" width="150" height="66" rx="4" fill="#fff" stroke="#555"/>'
                f'<text x="{x + 75}" y="92" text-anchor="middle" font-weight="650">{title}</text>'
                f'<text x="{x + 75}" y="110" text-anchor="middle">{file}</text>'
                f'<text x="{x + 75}" y="127" text-anchor="middle" fill="#5d5d63">{role}</text>')

    def delta(cx, x1, x2, title, n):
        return (f'<text x="{cx}" y="92" text-anchor="middle" font-weight="650">{title}</text>'
                f'<text x="{cx}" y="108" text-anchor="middle">{n:,} px</text>'
                f'<line x1="{x1}" y1="124" x2="{x2}" y2="124" stroke="#555" stroke-width="1.5" marker-end="url(#{m})"/>')

    arc = "Update equals full, map_mismatch 0" if mm == 0 else f"Update differs from full at {mm:,} px"
    col = "#1d6b35" if mm == 0 else "#a12a1f"
    svg = (f'<svg class="orient" viewBox="0 0 730 150" role="img" aria-label="Before is compared with the update map '
           f'(vs UPDATE, {st["changed"]:,} px) and with the full run (vs FULL, {d["changed_pixels"]:,} px). {esc(arc)}.">'
           f'<defs><marker id="{m}" viewBox="0 0 8 8" refX="8" refY="4" markerWidth="8" markerHeight="8" '
           'orient="auto-start-reverse"><path d="M0,0L8,4L0,8z" fill="#555"/></marker></defs>'
           + box(5, "Update", "after.tif", "incremental map")
           + box(290, "Before", "before.tif", "initial map")
           + box(575, "Full", "not saved", "fresh full run")
           + delta(222, 288, 158, "vs UPDATE", st["changed"])
           + delta(507, 442, 572, "vs FULL", d["changed_pixels"])
           + f'<path d="M80,68 C80,18 650,18 650,68" fill="none" stroke="{col}" stroke-width="1.5" '
             f'marker-start="url(#{m})" marker-end="url(#{m})"/>'
           + f'<text x="365" y="20" text-anchor="middle" fill="{col}" font-weight="650">{esc(arc)}</text></svg>')
    p = [svg, '<p class="small">Output delta vs UPDATE compares <code>before.tif</code> with <code>after.tif</code>. '
              "It is recomputed here and drives the gold masks, the crops and the brighter and darker counts. "
              "Output delta vs FULL is the reported <code>changed_pixels</code>. It compares the initial map with the fresh "
              "full run, which is not saved as a TIFF. The two deltas are the same pixels when <code>map_mismatch</code> is 0.</p>"]
    if mm:
        p.append(f'<p class="box small"><b class="v-stop">Not comparable.</b> On this surface the update map differs from the '
                 f"full run at {mm:,} px. The images show the update map, not the full run, and <code>changed_pixels</code> and "
                 "<code>outside_pixels</code> cannot be recomputed from these TIFFs.</p>")
    return "".join(p)


def markers_html(res: ScrollResult, sel_ids: set) -> str:
    # The overview spans ceil(W/f)*f by ceil(H/f)*f full-resolution pixels (last block partial).
    Wp = -(-res.W // res.f) * res.f
    Hp = -(-res.H // res.f) * res.f

    def style(y, x, h, w):
        return (f"left:{100 * x / Wp:.5f}%;top:{100 * y / Hp:.5f}%;"
                f"width:{100 * w / Wp:.5f}%;height:{100 * h / Hp:.5f}%")
    out = []
    if res.bbox:
        y0, x0, y1, x1 = res.bbox
        out.append(f'<div class="mk bb" style="{style(y0, x0, y1 - y0, x1 - x0)}"></div>')
    for t in res.tiles:
        s = style(t.y, t.x, t.h, t.w)
        if t.index in sel_ids:
            out.append(f'<a class="mk sel" href="#s{res.key}-r{t.index}" style="{s}" '
                       f'title="Region {t.index}"><span>{t.index}</span></a>')
        else:
            out.append(f'<div class="mk" style="{s}"></div>')
    return "".join(out)


def ov_figure(url: str, alt: str, caption: str, marks: str) -> str:
    return (f'<figure><div class="ov"><img src="{url}" alt="{esc(alt)}">{marks}</div>'
            f"<figcaption>{caption}</figcaption></figure>")


def px_figure(t: Tile, kind: str, caption: str) -> str:
    alt = f"Region {t.index}, {caption}"
    return (f'<figure><div class="px" style="--w:{t.w};--h:{t.h}">'
            f'<img src="{t.urls[kind]}" alt="{esc(alt)}" width="{t.w}" height="{t.h}" loading="lazy" decoding="async">'
            f'<img class="mi" src="{t.urls["mask_in"]}" alt="" width="{t.w}" height="{t.h}">'
            f'<img class="mo" src="{t.urls["mask_out"]}" alt="" width="{t.w}" height="{t.h}">'
            f"</div><figcaption>{esc(caption)}</figcaption></figure>")


def legend_html() -> str:
    return ('<div class="legend">'
            f'<span><span class="sw" style="background:rgb{BLUE}"></span>Input changed (any of 17 sampled CT bytes)</span>'
            f'<span><span class="sw" style="background:rgb{GOLD}"></span>Output changed vs update, drawn over blue</span>'
            '<span><span class="sw" style="background:#4a4a4a"></span>Unchanged, update map darkened</span>'
            '<span><span class="sw" style="border:1px dotted #333"></span>Bounding box of all changes</span>'
            '<span><span class="sw" style="border:2px solid #333"></span>Numbered region shown at 1:1 · dashed, other grid region</span>'
            "</div>")


def section_html(rec, raw: bytes, res: ScrollResult, max_detail: int) -> str:
    key, name = res.key, rec["name"]
    H, W, f, tile = res.H, res.W, res.f, res.tile
    total = H * W
    d, st = rec["diff"], res.stats
    comparable = d["map_mismatch"] == 0
    earlier, revised = CASES[key]
    src_name, src_url = GEOMETRY_SOURCES[key]
    sel_ids = {t.index for t in res.selected}
    marks = markers_html(res, sel_ids)
    nodes = f"{H // 20:,} × {W // 20:,} nodes" if H % 20 == 0 and W % 20 == 0 else "H/20 × W/20 nodes (sizes not divisible by 20)"
    p = [f'<section id="s{key}"><h2>{esc(name)} <span class="muted" style="font-weight:400">· report key {esc(key)}</span></h2>']

    p.append('<table><tbody>'
             f'<tr><th>Earlier geometry (before)</th><td>{esc(earlier)}</td></tr>'
             f'<tr><th>Revised geometry (after)</th><td>{esc(revised)}</td></tr>'
             f'<tr><th>Geometry source</th><td>Replay of published work by {link(src_name, src_url)}</td></tr>'
             f'<tr><th>Map size</th><td>{W:,} × {H:,} px (width × height), {total:,} pixels, mesh grid {nodes}</td></tr>'
             '<tr><th>CT</th><td>Native level-0 volume, raw uint8 in 128³ chunks (ZYX). The protocol requires zero missing or '
             'zero-filled chunks for these measurements.</td></tr>'
             '</tbody></table>')

    p.append("<h3>Pixel counts</h3>")
    p.append(orientation_html(key, d, st))
    p.append('<table><thead><tr><th>Quantity</th><th class="n">Reported<br><span class="muted">output vs FULL</span></th>'
             '<th class="n">From TIFFs<br><span class="muted">output vs UPDATE</span></th><th>Check</th>'
             '<th class="n">Share of map, TIFFs</th></tr></thead><tbody>')
    for label, k, got, check in (("Input changed pixels (any of 17 sampled CT bytes)", "input_pixels", res.n_input, True),
                                 ("Output changed pixels (Reader V3 byte differs)", "changed_pixels", st["changed"], comparable),
                                 ("Output changes outside changed input", "outside_pixels", st["outside"], comparable)):
        mark = "match ✓" if check else '<span class="v-stop">not comparable</span>'
        p.append(f'<tr><td>{label}</td><td class="n">{d[k]:,}</td><td class="n">{got:,}</td><td>{mark}</td>'
                 f'<td class="n">{pct(got, total)}</td></tr>')
    p.append(f'<tr><td>… brighter in after.tif</td><td class="n">–</td><td class="n">{st["up"]:,}</td><td>TIFFs only</td>'
             f'<td class="n">{pct(st["up"], total)}</td></tr>')
    p.append(f'<tr><td>… darker in after.tif</td><td class="n">–</td><td class="n">{st["down"]:,}</td><td>TIFFs only</td>'
             f'<td class="n">{pct(st["down"], total)}</td></tr>')
    p.append(f'<tr><td>Slab mismatch, update vs full (<code>slab_mismatch</code>)</td><td class="n">{d["slab_mismatch"]:,}</td>'
             '<td class="n">–</td><td>report only</td><td></td></tr>')
    p.append(f'<tr><td>Final map mismatch, update vs full (<code>map_mismatch</code>)</td><td class="n">{d["map_mismatch"]:,}</td>'
             '<td class="n">–</td><td>report only</td><td></td></tr>')
    for k in sorted(set(d) - set(DIFF_INT_KEYS)):
        p.append(f'<tr><td><code>diff.{esc(k)}</code></td><td class="n">{esc(fmt_val(d[k]))}</td><td class="n">–</td>'
                 '<td>report only</td><td></td></tr>')
    p.append("</tbody></table>")

    p.append("<h3>Timings and run records</h3>")
    runs = ["initial", *rec["order"]]
    allk = set().union(*(rec[r] for r in runs))
    keys = [k for k in FIELD_LABELS if k in allk] + sorted(allk - set(FIELD_LABELS))
    p.append('<table><thead><tr><th>Field</th><th class="n">Initial map</th>' + "".join(
        f'<th class="n">{RUN_LABELS[r]} (run {i})</th>' for i, r in enumerate(rec["order"], 1)) + "</tr></thead><tbody>")
    for k in keys:
        label = esc(FIELD_LABELS[k]) if k in FIELD_LABELS else f"<code>{esc(k)}</code>"
        cells = "".join(f'<td class="n">{esc(fmt_val(rec[r][k])) if k in rec[r] else "–"}</td>' for r in runs)
        p.append(f"<tr><td>{label}</td>{cells}</tr>")
    e = rec["expected"]
    for label, vals in (("Expected calls, independent check", {"initial": e["initial"], "update": e["update"], "full": e["full"]}),
                        ("Expected invalidated tiles, independent check", {"update": e["invalidated"]}),
                        ("Expected total tiles, independent check", dict.fromkeys(RUNS, e["total"]))):
        cells = "".join(f'<td class="n">{vals[r]:,}</td>' if r in vals else '<td class="n">–</td>' for r in runs)
        p.append(f'<tr class="muted"><td>{label}</td>{cells}</tr>')
    p.append("</tbody></table>")
    p.append('<table><tbody>'
             f'<tr><th>Peak RSS before checks</th><td class="n">{fmt_bytes(rec["rss_before_checks"])}</td></tr>'
             f'<tr><th>Peak RSS of the whole process</th><td class="n">{fmt_bytes(rec["rss_process_peak"])}</td></tr>'
             "</tbody></table>")
    p.append('<p class="small muted">Single runs. Unlabelled fields are shown with their report names. The whole-process '
             "peak also covers the probe and checks after the run, plus resident mapped CT pages. "
             "16 GB of RAM is 16 GiB, or 17.18 × 10⁹ bytes.</p>")

    p.append(f'<h3 id="s{key}-overview">Complete surface</h3>')
    p.append(f'<p class="small muted">Overviews are reduced by a factor of {f}. Each overview pixel is the mean of a {f} × {f} '
             f"block, and edge blocks are partial. In the change map a block is coloured if any of its pixels changed, so small "
             f"changes look larger than they are. Rectangles mark the {tile} × {tile} px detail grid, and numbered ones link to "
             "1:1 crops.</p>")
    layout = "stack" if W >= H else "side"
    p.append(f'<div class="pair {layout}">')
    p.append(ov_figure(res.ov["before"], f"{name} Reader V3 before, overview",
                       "Reader V3, <b>before</b> (initial map, earlier geometry)", marks))
    p.append(ov_figure(res.ov["after"], f"{name} Reader V3 after, overview",
                       "Reader V3, <b>after</b> (incremental-update map, revised geometry)", marks))
    p.append("</div>")
    p.append(ov_figure(res.ov["change"], f"{name} change map",
                       "Change map, input changes and output changes vs update over the darkened update map", marks))
    p.append(legend_html())
    p.append('<details><summary>CT plane k = 14, complete surface, before and after</summary>'
             f'<div class="pair {layout}">'
             + ov_figure(res.ov["ct0"], f"{name} CT before, overview", "CT plane k = 14, <b>before</b> (initial slab)", marks)
             + ov_figure(res.ov["ct1"], f"{name} CT after, overview", "CT plane k = 14, <b>after</b> (fresh full-run slab)", marks)
             + "</div></details>")

    p.append("<h3>Detail regions</h3>")
    n = len(res.tiles)
    if res.bbox is None:
        p.append("<p>No input or output pixel changed on this surface, so there are no detail regions.</p>")
    else:
        y0, x0, y1, x1 = res.bbox
        ny, nx = res.grid
        p.append(f"<p>Changed input or output pixels lie in columns {x0:,}–{x1 - 1:,} and rows {y0:,}–{y1 - 1:,} "
                 f"(inclusive, 0-based). A fixed grid of {ny} × {nx} non-overlapping {tile} × {tile} px cells, anchored at the "
                 f"top-left corner of this box and clipped to the image, covers it. Cells with neither kind of change are "
                 f"skipped, which leaves {n:,} regions, numbered in scanline order. "
                 f"{res.outside_cells:,} output-changed pixels fall outside all regions.")
        if n <= max_detail:
            p.append(f"All {n:,} are shown at 1:1 below.</p>")
        else:
            p.append(f"To keep the page size manageable, {len(res.selected)} of them are shown at 1:1. They were picked by a "
                     f"content-blind systematic rule, positions ⌊i·({n}−1)/({len(res.selected)}−1)⌋ for "
                     f"i = 0…{len(res.selected) - 1} in scanline order. {res.not_shown:,} output-changed pixels lie in regions "
                     f"not shown at 1:1. All {n:,} are outlined on the overviews and listed in the table at the end of this "
                     "section.</p>")
        p.append('<p class="small muted">Thumbnail pairs show Reader V3 before (left) and after (right), reduced 4×. '
                 "Select one to open the matched 1:1 crops.</p>")
        p.append('<div class="cards">')
        for t in res.selected:
            tw, th = -(-t.w // THUMB_FACTOR), -(-t.h // THUMB_FACTOR)
            p.append(f'<a class="card" href="#s{key}-r{t.index}"><div class="tp">'
                     f'<img src="{t.urls["thumb_before"]}" width="{tw}" height="{th}" alt="Region {t.index}, Reader V3 before">'
                     f'<img src="{t.urls["thumb_after"]}" width="{tw}" height="{th}" alt="Region {t.index}, Reader V3 after">'
                     f"</div><b>Region {t.index}</b> · grid row {t.row}, column {t.col}<br>"
                     f"x {t.x:,}–{t.x + t.w - 1:,}, y {t.y:,}–{t.y + t.h - 1:,}<br>"
                     f"input changed {t.input_px:,} px · output changed {t.output_px:,} px</a>")
        p.append("</div>")
        p.append('<p class="small muted">Each region below shows the same UV pixel rectangle in four maps at 1:1. '
                 "Use the toolbar at the top to overlay the exact gold output-change mask or the blue input-change mask on all four "
                 "images, and to set the scale. Masks mark changed values only, not ink.</p>")
        for t in res.selected:
            p.append(f'<article class="detail" id="s{key}-r{t.index}"><h4>{esc(name)} · Region {t.index} of {n:,} '
                     f'<span class="muted" style="font-weight:400">· grid row {t.row}, column {t.col}</span></h4>'
                     f'<p class="small muted">Columns {t.x:,}–{t.x + t.w - 1:,}, rows {t.y:,}–{t.y + t.h - 1:,} '
                     f"({t.w} × {t.h} px). Input changed {t.input_px:,} px. Output changed vs update {t.output_px:,} px "
                     f"({t.up:,} brighter, {t.down:,} darker after), of which {t.outside_px:,} outside changed input pixels.</p>"
                     '<div class="quad">'
                     + px_figure(t, "ct0", "CT plane k = 14, before (initial slab)")
                     + px_figure(t, "ct1", "CT plane k = 14, after (fresh full-run slab)")
                     + px_figure(t, "before", "Reader V3, before (initial map)")
                     + px_figure(t, "after", "Reader V3, after (incremental-update map)")
                     + f'</div><p class="small"><a href="#s{key}-overview">Back to the {esc(name)} overview</a></p></article>')
        p.append(f'<details><summary>All {n:,} grid regions of {esc(name)} (scanline order)</summary><div class="scroll-x">'
                 '<table class="small"><thead><tr><th class="n">Region</th><th class="n">Row</th><th class="n">Column</th>'
                 '<th class="n">x range</th><th class="n">y range</th><th class="n">Input changed</th>'
                 '<th class="n">Output changed</th><th class="n">Output outside input</th><th>Shown 1:1</th></tr></thead><tbody>')
        for t in res.tiles:
            shown = f'<a href="#s{key}-r{t.index}">yes</a>' if t.index in sel_ids else "–"
            p.append(f'<tr><td class="n">{t.index}</td><td class="n">{t.row}</td><td class="n">{t.col}</td>'
                     f'<td class="n">{t.x:,}–{t.x + t.w - 1:,}</td><td class="n">{t.y:,}–{t.y + t.h - 1:,}</td>'
                     f'<td class="n">{t.input_px:,}</td><td class="n">{t.output_px:,}</td><td class="n">{t.outside_px:,}</td>'
                     f"<td>{shown}</td></tr>")
        p.append("</tbody></table></div></details>")

    p.append(f"<details><summary>Verified file hashes and the raw report <code>{key}.json</code></summary>"
             '<table class="small"><thead><tr><th>File</th><th>SHA-256 (verified)</th></tr></thead><tbody>'
             f'<tr><td><code>{key}.json</code></td><td><code>{hashlib.sha256(raw).hexdigest()}</code></td></tr>')
    for fn in sorted(rec["tiffs"]):
        p.append(f"<tr><td><code>{esc(fn)}</code></td><td><code>{esc(rec['tiffs'][fn].lower())}</code></td></tr>")
    p.append(f"</tbody></table><pre>{esc(raw.decode('utf-8'))}</pre></details></section>")
    return "\n".join(p)


def tail_html(score, records, max_detail: int, overview_max: int, tile: int) -> str:
    src = " and ".join(f'{link(GEOMETRY_SOURCES[k][0], GEOMETRY_SOURCES[k][1])} ({esc(records[k]["name"])})' for k, _ in SCROLLS)
    p = [
        '<h2 id="method">Figure method</h2><ul class="small">',
        "<li>All JSON and TIFF inputs are checked before anything is drawn. The SHA-256 of each report's raw bytes must match "
        "<code>score.json</code>, and each report's <code>freeze_sha256</code>, run order and speedup must agree with it. "
        "The SHA-256 of each TIFF must match its report. Each TIFF must be a single 8-bit greyscale page of size "
        "<code>pixel_shape</code>, and the input mask must be strictly 0/255. The decoded before and after maps must match "
        "<code>checksums.initial.image</code> and <code>checksums.update.image</code>. <code>input_pixels</code> is always "
        "recomputed. <code>changed_pixels</code> and <code>outside_pixels</code> are recomputed only when "
        "<code>map_mismatch</code> is 0. Any failure aborts the build.</li>",
        f"<li>Overview uses Pillow box reduction by the integer factor ⌈max(H, W) / {overview_max}⌉. The change map uses "
        "any-pooling over the same blocks.</li>",
        f"<li>Detail grid of {tile} × {tile} px cells anchored at the top-left of the bounding box of changed input or output "
        "pixels, in scanline order. A cell is skipped only when it contains no changed pixel of either kind. "
        f"At most {max_detail} regions per surface are rendered at 1:1, picked by the systematic rule stated in each section. "
        "Pixel content is never used to choose them.</li>",
        "<li>Brighter and darker counts are computed here from the TIFFs, before vs update. They describe changes in value only.</li>",
        "<li>This page makes no claim of a facilitated author workflow, human validation, mesh acceptability, readings, "
        "letters, novelty or accuracy.</li>",
        f"<li>Generated by <code>inspect_mesh.py</code> with Python {esc(platform.python_version())}, numpy {esc(np.__version__)}, "
        f"Pillow {esc(Image.__version__)}. The page is self-contained and makes no network requests.</li></ul>",
        '<h2 id="credits">Data and credits</h2>',
        "<p>CT data from <b>Vesuvius Challenge – CT Scans of Herculaneum Papyri</b>. Please cite as described at "
        f'{link(CITE_URL, CITE_URL)}. All images on this page are derived from these scans and are shared under '
        f'{link("CC BY-NC 4.0", LICENSE_URL)}.</p>',
        f"<p>Ink predictions by {link('Reader V3', READER_V3_URL)}, original pinned weights, run locally for this benchmark.</p>",
        f"<p>Mesh geometry replays published geometry work from {src}. The geometry belongs to its authors. "
        "This page tests a map-update method and does not evaluate their work.</p>",
        f"</main><script>{JS}</script></body></html>\n",
    ]
    return "\n".join(p)


# ---------------------------------------------------------------------------
# Output safety

def check_dest(dest: str) -> tuple[str, str]:
    if os.path.lexists(dest) and not os.path.isdir(dest):
        raise InspectError(f"DEST {dest} exists and is not a directory")
    final = os.path.join(dest, "index.html")
    tmp = os.path.join(dest, f".index.html.{os.getpid()}.partial")
    for p in (final, tmp):
        if os.path.lexists(p):
            raise InspectError(f"refusing to overwrite existing {p}")
    return final, tmp


def publish(tmp: str, final: str) -> None:
    try:
        os.link(tmp, final)          # atomic, fails if final exists
    except FileExistsError:
        raise InspectError(f"refusing to overwrite existing {final}") from None
    except OSError:                  # filesystem without hard links
        with open(tmp, "rb") as src, open(final, "xb") as dst:
            while chunk := src.read(1 << 22):
                dst.write(chunk)
    os.unlink(tmp)


# ---------------------------------------------------------------------------

def build(data: str, dest: str, *, tile: int = TILE, max_detail: int = MAX_DETAIL,
          overview_max: int = OVERVIEW_MAX) -> str:
    if not os.path.isdir(data):
        raise InspectError(f"DATA {data} is not a directory")
    final, tmp = check_dest(dest)
    score, records, raws = load_reports(data)
    verified = {key: verify_tiffs(data, key, records[key]) for key, _ in SCROLLS}

    os.makedirs(dest, exist_ok=True)
    final, tmp = check_dest(dest)
    out = open(tmp, "x", encoding="utf-8", newline="\n")
    ok = False
    try:
        out.write(head_html(score, records))
        for key, _ in SCROLLS:
            paths, sigs, shape = verified[key]
            res = process_scroll(key, records[key], paths, sigs, shape, tile, max_detail, overview_max)
            out.write(section_html(records[key], raws[key], res, max_detail))
            del res
        out.write(tail_html(score, records, max_detail, overview_max, tile))
        out.close()
        publish(tmp, final)
        ok = True
    finally:
        if not ok:
            out.close()
            if os.path.exists(tmp):
                os.unlink(tmp)
    return final


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build an offline HTML inspection page for the paired-surface benchmark.")
    ap.add_argument("data", metavar="DATA", help="directory with score.json, 306/343 reports and TIFFs")
    ap.add_argument("dest", metavar="DEST", help="output directory, DEST/index.html must not exist")
    a = ap.parse_args(argv)
    try:
        path = build(a.data, a.dest)
    except InspectError as e:
        print(f"inspect_mesh: error: {e}", file=sys.stderr)
        return 2
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
