"""Offline evidence gallery for one completed PASS run of focus_trial.py (PLAN.md).

    PYTHONPATH=.. python focus_gallery.py --data ROOT --results RESULTS --out NEWDIR

Reads only
  RESULTS/verdict.json, RESULTS/records_{343,306}.json, RESULTS/png/*.png   (focus_trial.py output)
  ROOT/sources.json, ROOT/run/{343,306}.{after,ct1}.tif                    (reference chain)
  ROOT/raw/... through mesh_inputs.load_pair (final ids -> mesh support thumbnails)
  focus.html next to this file (template, used read-only, placeholder /*DATA*/null replaced in memory)
Writes only NEWDIR/index.html, NEWDIR/overview.png, NEWDIR/summary.json, after every check has passed and
all three files exist in memory. Exit 0 written, 2 refused (nothing written). No network, no subprocess,
no model, no CT blocks, no scoring: the trial verdict is consumed, never recomputed or restated as a gate.
All three outputs carry the same credits and licence scope (CREDITS below). The links are written as text and
anchors only. Nothing is fetched to build or show them.

Checks (any failure terminates before NEWDIR is created; field-level problems print SCHEMA MISMATCH):
  * RESULTS holds exactly verdict.json, both records and png/; png/ holds exactly the PNGs the records name.
  * verdict "PASS", no error, every top-level and per-subject check true, both subjects passed.
  * records SHA-256 equal verdict.json; sites, order and window starts equal PLAN (frozen starts, 640 px).
  * Every PNG: signature, file SHA-256 equal to the record, single-frame 8-bit gray 640 x 640, decoded
    array digest equal to the record. Return rows are validated but not shown.
  * sources.json and the reference TIFFs equal verdict.json inputs; Focus map windows are byte-equal to
    after.tif and Focus CT centres byte-equal to ct1.tif; recorded diff counts (Focus vs full, crop vs full)
    are recomputed from the decoded PNGs; per-subject totals in verdict.json equal the sums over records.
  * Final mesh ids from load_pair match the pixel grid (20 px per cell); thumbnail = valid support only.
"""
import argparse
import base64
import hashlib
import io
import json
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
TEMPLATE = "focus.html"
PLACEHOLDER = "/*DATA*/null"
OUTPUTS = ("index.html", "overview.png", "summary.json")
KEYS = ("343", "306")
NAMES = {"343": "PHerc0343", "306": "PHerc0306B"}
VIEW, CELL, LEVELS, GAIN, SUPPORT = 640, 20, 8, 4, 180
FRAME = "raw frame, unflipped, may look mirrored"
# Frozen window starts (x, y) from PLAN.md, in request order.
STARTS = {
    "343": ((4897, 549), (4549, 578), (4373, 644), (4018, 665), (3404, 698), (2803, 776), (2445, 825),
            (1927, 960), (1492, 976), (1180, 1015), (945, 1064), (771, 975), (516, 1062), (2626, 1456),
            (2276, 1546), (1916, 1545), (1637, 1566), (1413, 1489)),
    "306": ((5110, 2240), (6050, 2240), (6990, 2240), (6990, 2800), (6050, 2800), (5110, 2800)),
}
# Site identifiers exactly as focus_trial.py writes them. Never shown; the UI says "Site n".
SITES = {
    "343": tuple(f"letter:{i}" for i in range(1, 19)),
    "306": ("top:x=1/6", "top:x=1/2", "top:x=5/6", "bottom:x=5/6", "bottom:x=1/2", "bottom:x=1/6"),
}
PNG_SIG = b"\x89PNG\r\n\x1a\n"
HEX = re.compile(r"[0-9a-f]{64}")
ZERO = dict(pixels=0, ge8=0, max_abs=0)
FOCUS_COUNTS = ("tiles", "calls", "counted_calls", "hits", "empty", "keys", "new_keys", "nonzero")

# One source of credits for index.html, overview.png and summary.json. Links follow REPLAY.md and
# REPRODUCE.md "Sources and rights". The two licences cover separate parts of the outputs.
CC_BY_NC = "https://creativecommons.org/licenses/by-nc/4.0/"
CREDITS = dict(
    sources=[
        dict(what="CT scans", name="Vesuvius Challenge, CT Scans of Herculaneum Papyri",
             href="https://scrollprize.org/data#how-to-cite", licence="https://scrollprize.org/data#licenses"),
        dict(what="PHerc0343 surface and site boxes", name="Nieuwlaar/pherc343-first-letters",
             href="https://github.com/Nieuwlaar/pherc343-first-letters/tree/e8370f1f88a211166056df62ea6fcfffe4a1063e",
             licence="https://github.com/Nieuwlaar/pherc343-first-letters#licence"),
        dict(what="PHerc0306B source geometry and right-end repair", name="SirProdigle/pherc0306b-first-letters",
             href="https://github.com/SirProdigle/pherc0306b-first-letters/tree/7e40c10c231b8ebe4c9ce6dbc92e4f931bee1ab3",
             licence="https://github.com/SirProdigle/pherc0306b-first-letters#licence-credits-and-citation"),
        dict(what="Ink model", name="Reader V3 weights", href="https://huggingface.co/domenicor046/reader-v3",
             licence=None),
    ],
    licence=dict(name="CC BY-NC 4.0", href=CC_BY_NC),
    scope=[
        "CC BY-NC 4.0 covers the images in overview.png and index.html and the contents of summary.json. "
        "They are derived from the Vesuvius Challenge scans and shared under its data terms.",
        "MIT covers only the viewer code in index.html, which comes from focus.html in the Rapido repository. "
        "It does not cover the images.",
        "The credited surfaces, boxes and model weights keep their own projects' terms.",
    ],
    changes="Changes include geometry reconstruction, CT sampling, neural inference, cropping and difference "
            "plotting. The PHerc0306B surface is our reconstruction from that project's inputs.",
    endorsement="The credited projects have not reviewed or endorsed these images.",
    line="Images on this page are derived from Vesuvius Challenge scans and shared under",
)


def credit_text():
    """Plain ASCII paragraphs for the overview image. Same facts as CREDITS, links as bare addresses."""
    bare = lambda h: h.split("://", 1)[1].split("#", 1)[0].rstrip("/")  # noqa: E731
    who = " ".join(f"{s['what']} from {s['name']} ({bare(s['href'])})." for s in CREDITS["sources"])
    lic = CREDITS["licence"]
    return ["Credits. " + who,
            f"Licence. This image is derived from the scans and shared under {lic['name']} ({bare(lic['href'])}). "
            + CREDITS["changes"] + " " + CREDITS["endorsement"]]


class Refused(Exception):
    """An input is missing, inconsistent, not PASS or fails an integrity check."""


class SchemaMismatch(Refused):
    """A field is missing or has an unexpected type or shape."""


def need(ok, msg):
    if not ok:
        raise Refused(msg)


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def digest(a):
    """Same array digest as focus_trial.digest."""
    return hashlib.sha256(np.ascontiguousarray(a).data).hexdigest()


def diff(a, b):
    """Same counts as focus_trial.diff."""
    d = np.abs(a.astype(np.int16) - b)
    return dict(pixels=int(np.count_nonzero(d)), ge8=int(np.count_nonzero(d >= LEVELS)), max_abs=int(d.max()))


# ------------------------------------------------------------------ schema helpers

def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


KINDS = {
    "count": (lambda v: _is_int(v) and v >= 0, "a non-negative integer"),
    "str": (lambda v: isinstance(v, str), "a string"),
    "dict": (lambda v: isinstance(v, dict), "an object"),
    "list": (lambda v: isinstance(v, list), "an array"),
    "bool": (lambda v: isinstance(v, bool), "a boolean"),
    "sha": (lambda v: isinstance(v, str) and HEX.fullmatch(v) is not None, "a SHA-256 hex string"),
}


def take(obj, key, kind, where):
    if not isinstance(obj, dict):
        raise SchemaMismatch(f"{where} is not an object")
    if key not in obj:
        raise SchemaMismatch(f"{where}.{key} is missing")
    ok, what = KINDS[kind]
    v = obj[key]
    if not ok(v):
        raise SchemaMismatch(f"{where}.{key} is {type(v).__name__} {str(v)[:40]!r}, expected {what}")
    return v


def counts(obj, where):
    """A focus_trial diff dict {pixels, ge8, max_abs}, exactly those keys."""
    if not isinstance(obj, dict) or set(obj) != set(ZERO):
        raise SchemaMismatch(f"{where} must have exactly the keys {sorted(ZERO)}")
    return {k: take(obj, k, "count", where) for k in ZERO}


def load_json(raw, name):
    def pairs(items):
        out = {}
        for k, v in items:
            if k in out:
                raise SchemaMismatch(f"{name} has a duplicate key {k!r}")
            out[k] = v
        return out

    def constant(c):
        raise SchemaMismatch(f"{name} contains the non-finite number {c}")
    try:
        return json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise SchemaMismatch(f"{name} is not valid JSON ({type(e).__name__})") from None


def read_regular(path, label):
    need(path.is_file() and not path.is_symlink(), f"{label} is missing or not a regular file")
    return path.read_bytes()


def nested(a, b):
    a, b = Path(a).resolve(), Path(b).resolve()
    return a == b or a.is_relative_to(b) or b.is_relative_to(a)


# ------------------------------------------------------------------ images

def png_bytes(a):
    from PIL import Image
    need(isinstance(a, np.ndarray) and a.dtype == np.uint8 and a.ndim == 2, "PNG input must be 2-D uint8")
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(a)).save(buf, format="PNG")
    data = buf.getvalue()
    need(np.array_equal(decode_png(data, a.shape, "generated PNG"), a), "generated PNG round trip")
    return data


def decode_png(data, shape, label):
    from PIL import Image
    need(data[:8] == PNG_SIG, f"{label} lacks the PNG signature")
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.verify()
        with Image.open(io.BytesIO(data)) as im:
            ok = im.format == "PNG" and im.mode == "L" and getattr(im, "n_frames", 1) == 1
            a = np.array(im) if ok else None
    except Exception as e:  # PIL raises many types for corrupt data
        raise Refused(f"{label} does not decode ({type(e).__name__})") from None
    need(ok, f"{label} is not a single-frame 8-bit grayscale PNG")
    need(a.dtype == np.uint8 and a.shape == tuple(shape), f"{label} has shape {a.shape}, expected {tuple(shape)}")
    return a


def data_uri(png):
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


class Pngs:
    """All trial PNGs, read once. Each is consumed at most once and must match its record."""

    def __init__(self, folder, expected):
        need(folder.is_dir() and not folder.is_symlink(), "png/ is not a directory")
        entries = {p.name: p for p in folder.iterdir()}
        extra, missing = sorted(set(entries) - expected), sorted(expected - set(entries))
        need(not extra and not missing, f"png/ differs from the records (extra {extra[:5]}, missing {missing[:5]})")
        self.raw = {n: read_regular(p, f"png/{n}") for n, p in sorted(entries.items())}
        self.used = set()

    def array(self, name, file_sha, array_sha):
        need(name in self.raw and name not in self.used, f"png/{name} is not available once")
        self.used.add(name)
        data = self.raw[name]
        need(sha_bytes(data) == file_sha, f"png/{name} SHA-256 differs from the record")
        a = decode_png(data, (VIEW, VIEW), f"png/{name}")
        need(digest(a) == array_sha, f"png/{name} decoded digest differs from the record")
        return data, a


def expected_pngs():
    names = set()
    for key in KEYS:
        n = len(SITES[key])
        for i in range(n + 1):
            names |= {f"{key}_{i:02d}_{k}.png" for k in ("focus", "reference", "ct")}
            if i < n:
                names.add(f"{key}_{i:02d}_ablation.png")
    return names


def reference_tiff(root, name, inputs, hw):
    from PIL import Image
    raw = read_regular(root / name, name)
    need(sha_bytes(raw) == inputs[name], f"{name} SHA-256 differs from verdict.json inputs")
    try:
        with Image.open(io.BytesIO(raw)) as im:
            ok = im.format == "TIFF" and im.mode == "L" and getattr(im, "n_frames", 1) == 1
            a = np.array(im) if ok else None
    except Exception as e:
        raise Refused(f"{name} does not decode ({type(e).__name__})") from None
    need(ok and a.dtype == np.uint8 and a.shape == tuple(hw), f"{name} is not a {hw[0]} x {hw[1]} 8-bit TIFF")
    return a


# ------------------------------------------------------------------ trial outputs

def read_verdict(results):
    raw = read_regular(results / "verdict.json", "verdict.json")
    v, w = load_json(raw, "verdict.json"), "verdict.json"
    verdict = take(v, "verdict", "str", w)
    need(verdict == "PASS" and "error" not in v, f"trial verdict is {verdict!r}; only a completed PASS is consumed")
    checks = take(v, "checks", "dict", w)
    need(checks and all(c is True for c in checks.values()), "verdict.json checks are not all true")
    plan = take(v, "plan", "dict", w)
    need(take(plan, "view", "count", w + ".plan") == VIEW, f"verdict.json plan.view is not {VIEW}")
    need(take(plan, "order", "list", w + ".plan") == list(KEYS), "verdict.json plan.order differs from 343, 306")
    inputs = take(v, "inputs", "dict", w)
    for name in ["sources.json"] + [f"run/{k}.{t}.tif" for k in KEYS for t in ("after", "ct1")]:
        take(inputs, name, "sha", w + ".inputs")
    subjects = take(v, "subjects", "dict", w)
    if set(subjects) != set(KEYS):
        raise SchemaMismatch(f"verdict.json subjects are {sorted(subjects)}, expected {sorted(KEYS)}")
    for key in KEYS:
        s, ws = take(subjects, key, "dict", w + ".subjects"), f"{w}.subjects.{key}"
        need(take(s, "passed", "bool", ws) is True, f"subject {key} did not pass")
        sc = take(s, "checks", "dict", ws)
        need(sc and all(c is True for c in sc.values()), f"subject {key} has a false check")
        take(s, "records_sha256", "sha", ws)
    return v, sha_bytes(raw)


def site_label(key, j, site):
    if key == "343":
        return f"Site {j + 1} · {FRAME}"
    row, frac = site.split(":x=")
    return f"Site {j + 1} · repair box {row} row at x {frac} · {FRAME}"


def check_row(key, i, row, n, H, W, ref, ct1, pngs):
    """Validate one record row against PLAN, the reference arrays and its PNGs."""
    where = f"records_{key}.json.rows[{i}]"
    role = "request" if i < n else "return"
    need(take(row, "i", "count", where) == i, f"{where}.i is not {i}")
    need(take(row, "role", "str", where) == role, f"{where}.role is not {role}")
    need(take(row, "site", "str", where) == SITES[key][i % n], f"{where}.site differs from PLAN order")
    x, y = take(row, "x", "count", where), take(row, "y", "count", where)
    need(take(row, "w", "count", where) == VIEW and take(row, "h", "count", where) == VIEW, f"{where} is not {VIEW} px")
    start = STARTS[key][i % n]
    need((x, y) == start, f"{where} start ({x}, {y}) differs from PLAN {start}")
    need(x + VIEW <= W and y + VIEW <= H, f"{where} lies outside the {W} x {H} map")
    ok = take(row, "ok", "dict", where)
    need(ok and all(v is True for v in ok.values()), f"{where}.ok has a false check")
    f = take(row, "focus", "dict", where)
    fc = {k: take(f, k, "count", where + ".focus") for k in FOCUS_COUNTS}
    need(fc["calls"] == fc["counted_calls"] and fc["calls"] + fc["hits"] <= fc["tiles"]
         and fc["new_keys"] <= fc["keys"], f"{where}.focus counts are inconsistent")
    d = take(row, "diff", "dict", where)
    dm, dc = counts(take(d, "map", "dict", where + ".diff"), where + ".diff.map"), \
        counts(take(d, "center", "dict", where + ".diff"), where + ".diff.center")
    sha = take(row, "sha", "dict", where)
    for k in ("focus", "reference", "ct", "reference_ct"):
        take(sha, k, "sha", where + ".sha")
    png = take(row, "png", "dict", where)
    raw, img = {}, {}
    for k in ("focus", "reference", "ct"):
        raw[k], img[k] = pngs.array(f"{key}_{i:02d}_{k}.png", take(png, k, "sha", where + ".png"), sha[k])

    ref_w, ct_w = ref[y:y + VIEW, x:x + VIEW], ct1[y:y + VIEW, x:x + VIEW]
    need(digest(ref_w) == sha["reference"] and np.array_equal(img["reference"], ref_w),
         f"{where} reference PNG differs from after.tif")
    need(digest(ct_w) == sha["reference_ct"], f"{where} sha.reference_ct differs from ct1.tif")
    need(dm == ZERO and diff(img["focus"], ref_w) == ZERO, f"{where} Focus map differs from the full map")
    need(dc == ZERO and diff(img["ct"], ct_w) == ZERO, f"{where} Focus CT centre differs from ct1.tif")
    need(fc["nonzero"] == int(np.count_nonzero(img["focus"])), f"{where}.focus.nonzero differs from the PNG")

    out = dict(i=i, site=row["site"], x=x, y=y, focus=fc, png=raw)
    if role == "return":
        need("ablation" not in row, f"{where} return row has an ablation")
        need(fc["calls"] == fc["keys"] == fc["new_keys"] == 0, f"{where} return view used calls or CT keys")
        return out
    a, wa = take(row, "ablation", "dict", where), where + ".ablation"
    ac = {k: take(a, k, "count", wa) for k in ("keys", "tiles", "calls", "counted_calls")}
    need(ac["calls"] == ac["counted_calls"] and ac["calls"] <= ac["tiles"], f"{wa} counts are inconsistent")
    need(counts(take(a, "center", "dict", wa), wa + ".center") == ZERO, f"{wa} CT centre differs from ct1.tif")
    am = counts(take(a, "map", "dict", wa), wa + ".map")
    raw["crop"], crop = pngs.array(f"{key}_{i:02d}_ablation.png", take(a, "png", "sha", wa), take(a, "sha", "sha", wa))
    need(diff(crop, ref_w) == am, f"{wa}.map differs from the decoded crop and reference")
    out.update(crop=ac, changed=am)
    if i == 0:
        out["arrays"] = dict(ct=img["ct"], focus=img["focus"], reference=img["reference"], crop=crop)
    return out


def cross_check(key, agg, views):
    """Per-subject totals in verdict.json must equal the sums over the validated request rows."""
    w = f"verdict.json.subjects.{key}"
    need(take(agg, "requests", "count", w) == len(views), f"{w}.requests differs from the records")
    foc = take(agg, "focus", "dict", w)
    for k in ("tiles", "calls", "hits", "empty", "nonzero"):
        need(take(foc, k, "count", w + ".focus") == sum(v["focus"][k] for v in views),
             f"{w}.focus.{k} differs from the sum over records")
    need(take(foc, "unique_blocks", "count", w + ".focus") == views[-1]["cumulative"],
         f"{w}.focus.unique_blocks differs from the new keys over records")
    need(take(foc, "map_mismatch", "count", w + ".focus") == 0
         and take(foc, "center_mismatch", "count", w + ".focus") == 0, f"{w}.focus reports mismatches")
    ab = take(agg, "ablation", "dict", w)
    sums = dict(views=len(views), calls=sum(v["crop"]["calls"] for v in views),
                tiles=sum(v["crop"]["tiles"] for v in views), map_pixels=sum(v["changed"]["pixels"] for v in views),
                map_ge8=sum(v["changed"]["ge8"] for v in views),
                max_abs=max(v["changed"]["max_abs"] for v in views), center_mismatch=0)
    for k, val in sums.items():
        need(take(ab, k, "count", w + ".ablation") == val, f"{w}.ablation.{k} differs from the records")
    first = take(agg, "first", "dict", w)
    need(take(first, "site", "str", w + ".first") == SITES[key][0]
         and (take(first, "x", "count", w + ".first"), take(first, "y", "count", w + ".first")) == STARTS[key][0],
         f"{w}.first differs from the first site")


def subject(deps, root, results, key, verdict, pngs):
    name = f"records_{key}.json"
    raw = read_regular(results / name, name)
    need(sha_bytes(raw) == verdict["subjects"][key]["records_sha256"], f"{name} SHA-256 differs from verdict.json")
    rec = load_json(raw, name)
    need(take(rec, "key", "str", name) == key and take(rec, "name", "str", name) == NAMES[key],
         f"{name} identity differs")
    need(take(rec, "view", "count", name) == VIEW, f"{name}.view is not {VIEW}")
    hw = take(rec, "pixel_hw", "list", name)
    if not (len(hw) == 2 and all(_is_int(v) and v > 0 and v % CELL == 0 for v in hw)):
        raise SchemaMismatch(f"{name}.pixel_hw must be two positive multiples of {CELL}")
    H, W = hw
    rows, n = take(rec, "rows", "list", name), len(SITES[key])
    need(len(rows) == n + 1, f"{name} has {len(rows)} rows, expected {n} sites and one return")

    inputs = verdict["inputs"]
    ref = reference_tiff(root, f"run/{key}.after.tif", inputs, hw)
    ct1 = reference_tiff(root, f"run/{key}.ct1.tif", inputs, hw)
    try:
        ids = deps.load_pair(key, root)[1][1]
    except ValueError as e:              # mesh_inputs messages name logical files only
        raise Refused(f"load_pair({key}) refused: {e}") from None
    except Exception as e:
        raise Refused(f"load_pair({key}) failed ({type(e).__name__})") from None
    need(isinstance(ids, np.ndarray) and ids.dtype == np.uint8 and ids.shape == (H // CELL, W // CELL),
         f"final mesh ids of {key} do not match the {W} x {H} pixel grid")
    support = ids > 0
    need(support.any(), f"final mesh of {key} has no valid cell")
    thumb = png_bytes(support.astype(np.uint8) * SUPPORT)

    views, cumulative = [], 0
    for i, row in enumerate(rows):
        v = check_row(key, i, row, n, H, W, ref, ct1, pngs)
        cumulative += v["focus"]["new_keys"]
        v["cumulative"] = cumulative
        if i < n:
            v["label"] = site_label(key, i, v["site"])
            views.append(v)
    cross_check(key, verdict["subjects"][key], views)
    return SimpleNamespace(key=key, name=NAMES[key], H=H, W=W, thumb=thumb, support_cells=int(support.sum()),
                           views=views, records_sha256=sha_bytes(raw))


# ------------------------------------------------------------------ outputs

def demo_data(subjects):
    out = []
    for s in subjects:
        views = [dict(x=v["x"], y=v["y"], w=VIEW, h=VIEW, label=v["label"],
                      ct=data_uri(v["png"]["ct"]), ink=data_uri(v["png"]["focus"]),
                      ref=data_uri(v["png"]["reference"]), crop=data_uri(v["png"]["crop"]),
                      calls=v["focus"]["calls"], hits=v["focus"]["hits"], tiles=v["focus"]["tiles"],
                      chunks=v["focus"]["keys"], totalChunks=v["cumulative"],
                      mismatch=0, changed=v["changed"]["pixels"]) for v in s.views]
        out.append(dict(name=s.name, w=s.W, h=s.H, thumb=data_uri(s.thumb), views=views))
    return dict(name="Rapido Focus evidence", subjects=out, credits=CREDITS)


def build_html(template, demo):
    try:
        text = template.decode("utf-8")
    except UnicodeDecodeError:
        raise Refused("focus.html is not UTF-8") from None
    need(text.count(PLACEHOLDER) == 1, "focus.html must contain the data placeholder exactly once")
    need(not re.search(r"https?:|url\(|@import", text), "focus.html references external resources")
    payload = json.dumps(demo, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    payload = payload.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    return text.replace(PLACEHOLDER, payload, 1).encode("utf-8")


def _font(size):
    from PIL import ImageFont
    try:
        return ImageFont.load_default(size=size)     # bundled with Pillow >= 10.1, no external file
    except (TypeError, AttributeError, OSError, ImportError):   # older Pillow or no FreeType: bitmap font
        return ImageFont.load_default()


def wrap(text, width, measure):
    """Greedy word wrap so no line is wider than width. Words wider than a line are split by character."""
    need(measure("W") <= width, "overview credit text does not fit the image width")
    lines, cur = [], ""
    for word in text.split():
        trial = f"{cur} {word}" if cur else word
        if measure(trial) <= width:
            cur = trial
            continue
        if cur:
            lines.append(cur)
        cur = ""
        for ch in word:
            if cur and measure(cur + ch) > width:
                lines.append(cur)
                cur = ""
            cur += ch
    return lines + [cur] if cur else lines


def build_overview(subjects):
    """First site of each subject: CT | independent crop | Focus = full | change vs full. ASCII text only.

    Credits and licence sit in their own rows under the panels. Every row height is measured before the
    image is created, so no text overlaps a panel or another line.
    """
    from PIL import Image, ImageDraw
    P, M, G, BG, FG, DIM = VIEW, 24, 16, 14, 236, 170
    fonts = dict(title=_font(22), head=_font(18), label=_font(16), note=_font(14))
    lh = {k: f.getbbox("Ag|")[3] + 6 for k, f in fonts.items()}
    block = lh["head"] + lh["label"] + P + 6 + lh["note"] + G
    width = 2 * M + 4 * P + 3 * G
    measure = ImageDraw.Draw(Image.new("L", (1, 1))).textlength
    credit = [ln for para in credit_text() for ln in wrap(para, width - 2 * M, lambda t: measure(t, font=fonts["note"]))]
    height = M + lh["title"] + G + len(subjects) * block + lh["note"] + G + len(credit) * lh["note"] + M
    img = Image.new("L", (width, height), BG)
    draw = ImageDraw.Draw(img)
    draw.text((M, M), "Rapido Focus | first site of each subject | raw frame, unflipped", fill=FG,
              font=fonts["title"])
    top = M + lh["title"] + G
    for s in subjects:
        v = s.views[0]
        a = v["arrays"]
        change = np.minimum(np.abs(a["crop"].astype(np.int16) - a["reference"]) * GAIN, 255).astype(np.uint8)
        draw.text((M, top), f"{s.name} site 1 | x {v['x']} y {v['y']} | {P} x {P} px", fill=FG, font=fonts["head"])
        y = top + lh["head"]
        panels = (("CT", a["ct"], "Focus centre plane, raw uint8"),
                  ("independent crop", a["crop"], f"standalone {P} px grid, raw uint8"),
                  ("Focus = full", a["focus"], "0 px differ from the full map"),
                  ("change vs full", change,
                   f"|crop - full| x{GAIN}, {v['changed']['pixels']} px differ, {v['changed']['ge8']} by >= {LEVELS}"))
        for c, (label, arr, note) in enumerate(panels):
            x = M + c * (P + G)
            draw.text((x, y), label, fill=FG, font=fonts["label"])
            img.paste(Image.fromarray(arr), (x, y + lh["label"]))
            draw.text((x, y + lh["label"] + P + 6), note, fill=DIM, font=fonts["note"])
        top += block
    draw.text((M, top), "Model predictions and locations only. Not a reading of the text, no claim of legibility.",
              fill=DIM, font=fonts["note"])
    top += lh["note"] + G
    for line in credit:
        draw.text((M, top), line, fill=FG, font=fonts["note"])
        top += lh["note"]
    return png_bytes(np.array(img))


def build_summary(subjects, verdict_sha, template_sha, html_sha, overview_sha):
    subs = []
    for s in subjects:
        views = []
        for j, v in enumerate(s.views):
            f = v["focus"]
            views.append(dict(
                site=j + 1, position=v["label"].split(" · ")[1] if s.key == "306" else None,
                x=v["x"], y=v["y"], w=VIEW, h=VIEW,
                focus=dict(tiles=f["tiles"], calls=f["calls"], reused_tiles=f["hits"], empty_tiles=f["empty"],
                           ct_blocks_fetched=f["keys"], ct_blocks_new=f["new_keys"],
                           ct_blocks_cumulative=v["cumulative"], nonzero_pixels=f["nonzero"],
                           pixels_differing_from_full=0, centre_pixels_differing_from_ct1=0),
                independent_crop=dict(tiles=v["crop"]["tiles"], calls=v["crop"]["calls"],
                                      ct_blocks=v["crop"]["keys"], pixels_differing_from_full=v["changed"]["pixels"],
                                      pixels_differing_by_ge8=v["changed"]["ge8"], max_abs=v["changed"]["max_abs"],
                                      centre_pixels_differing_from_ct1=0),
                png_sha256=dict(ct=sha_bytes(v["png"]["ct"]), focus=sha_bytes(v["png"]["focus"]),
                                full=sha_bytes(v["png"]["reference"]), crop=sha_bytes(v["png"]["crop"]))))
        tot = lambda part, k: sum(x[part][k] for x in views)  # noqa: E731
        subs.append(dict(
            key=s.key, name=s.name, pixel_hw=[s.H, s.W], support_cells=s.support_cells, views=views,
            totals=dict(views=len(views), focus_calls=tot("focus", "calls"), focus_tiles=tot("focus", "tiles"),
                        focus_reused_tiles=tot("focus", "reused_tiles"),
                        focus_unique_ct_blocks=views[-1]["focus"]["ct_blocks_cumulative"],
                        crop_calls=tot("independent_crop", "calls"),
                        crop_pixels_differing_from_full=tot("independent_crop", "pixels_differing_from_full"),
                        crop_pixels_differing_by_ge8=tot("independent_crop", "pixels_differing_by_ge8")),
            records_sha256=s.records_sha256))
    doc = dict(
        schema="rapido-focus-gallery-summary/2", frame="raw, unflipped", view_px=VIEW,
        note="Counts only. Predictions and locations, not a reading. Return views excluded. No scoring.",
        credits=CREDITS,
        source=dict(trial_verdict="PASS", verdict_sha256=verdict_sha),
        files=dict(template_sha256=template_sha, index_html_sha256=html_sha, overview_png_sha256=overview_sha),
        subjects=subs)
    return (json.dumps(doc, indent=1, allow_nan=False) + "\n").encode()


# ------------------------------------------------------------------ wiring

def build(deps, data, results, out):
    """Validate everything and return the three output files as bytes. Writes nothing."""
    root, results, out = Path(data), Path(results), Path(out)
    need(not os.path.lexists(out) and out.parent.is_dir(), "--out must be a new directory in an existing parent")
    need(root.is_dir() and results.is_dir(), "--data and --results must be directories")
    need(not nested(out, root) and not nested(out, results), "--out must be outside --data and --results")
    template = read_regular(HERE / TEMPLATE, TEMPLATE)
    names = {p.name for p in results.iterdir()}
    wanted = {"verdict.json", "png"} | {f"records_{k}.json" for k in KEYS}
    need(names == wanted, f"RESULTS differs from a trial output (extra {sorted(names - wanted)}, "
                          f"missing {sorted(wanted - names)})")
    verdict, verdict_sha = read_verdict(results)
    need(sha_bytes(read_regular(root / "sources.json", "sources.json")) == verdict["inputs"]["sources.json"],
         "sources.json SHA-256 differs from verdict.json inputs")
    pngs = Pngs(results / "png", expected_pngs())
    subjects = [subject(deps, root, results, key, verdict, pngs) for key in KEYS]
    need(pngs.used == set(pngs.raw), "some PNGs were not validated")
    html = build_html(template, demo_data(subjects))
    overview = build_overview(subjects)
    summary = build_summary(subjects, verdict_sha, sha_bytes(template), sha_bytes(html), sha_bytes(overview))
    return {"index.html": html, "overview.png": overview, "summary.json": summary}


def real_deps():
    import mesh_inputs
    return SimpleNamespace(load_pair=mesh_inputs.load_pair)


def main(argv=None, deps=None):
    ap = argparse.ArgumentParser(prog="focus_gallery.py", description="Offline evidence gallery of a PASS focus trial")
    for name in ("--data", "--results", "--out"):
        ap.add_argument(name, required=True)
    a = ap.parse_args(argv)
    try:
        files = build(deps or real_deps(), a.data, a.results, a.out)
    except SchemaMismatch as e:
        print(f"SCHEMA MISMATCH: {e}", file=sys.stderr)
        return 2
    except Refused as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    except (OSError, ImportError) as e:
        print(f"REFUSED: {type(e).__name__} while reading inputs", file=sys.stderr)
        return 2
    out = Path(a.out)
    out.mkdir()
    for name in OUTPUTS:
        with open(out / name, "xb") as f:
            f.write(files[name])
    print("wrote " + ", ".join(f"{n} ({len(files[n]):,} bytes)" for n in OUTPUTS))
    return 0


if __name__ == "__main__":
    sys.exit(main())
