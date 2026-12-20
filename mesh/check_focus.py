"""Judge-side offline check of the published Rapido Focus evidence (PLAN.md). Read-only.

    python -I check_focus.py REPO          (REPO = root of the public candidate)

Reads only, relative to REPO:
  figures/focus/{index.html,summary.json,overview.png}, mesh/focus.html (gallery template),
  evidence/focus/{frozen.json,verdict.json,audit.json,343.json,306.json}  (343/306 = trial records_*.json),
  evidence/mesh/{343.json,306.json,score.json}                             (saved reports and score.json).
stdlib, numpy and PIL only. No network, subprocess, torch, CT, inference or writes; JavaScript is not run,
the gallery payload is parsed as JSON from between the two unchanged halves of the template.

Checks (all failures are listed; exit 0 none, 1 any, 2 usage):
  * hash chain score.json -> reports -> frozen.json fixtures -> verdict inputs, code and versions; records
    SHA-256 in verdict.json and audit.json; frozen.json SHA-256 in audit.json; template, index.html and
    overview.png SHA-256 in summary.json; each file in the exact form its producer writes.
  * windows, sites and order equal PLAN.md; tiles and LRU hits replayed; tile, call and key accounting;
    fetched keys within plan keys within the revised baseline; CT key unions, new and cumulative keys,
    receipts; the return view is free, recorded separately and not shown.
  * every embedded PNG: SHA-256 and decoded 640 x 640 gray digest equal the record; Focus equals the full
    reference pixel for pixel; nonzero counts; crop vs reference (pixels, >= 8 levels, max) equal the record.
    The CT centre is checked through its decoded digest, which the record ties to ct1.tif.
  * verdict.json aggregates, audit.json, summary.json and the gallery payload are rebuilt from the records
    and must be equal; overview.png contains the first view of each subject pixel-exactly.
  * credits (focus_gallery.CREDITS): index.html payload and summary.json carry exactly the known attribution
    block, key order included. Its https links are the only external addresses allowed, and only inside that
    block; the template halves and the rest of the payload must name none. overview.png must have credit text
    rows (foreground grey) below the last panel and an empty bottom margin. The text itself is not OCR'd.
  * claims: captions say "Site", never "letter" (the credited repository names are the only exception);
    fixed disclaimer note.
Scope: re-derives published numbers from published files. It validates no inference, CT reconstruction,
performance or legibility, and cannot detect a forgery that rewrites every file consistently.
"""
import base64
import contextlib
import hashlib
import io
import json
import re
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
from PIL import Image

KEYS = ("343", "306")
NAMES = {"343": "PHerc0343", "306": "PHerc0306B"}
VIEW, CELL, TILE, STRIDE, LRU, CHUNK, LEVELS, GAIN, SUPPORT = 640, 20, 384, 192, 512, 128, 8, 4, 180
M, G = 24, 16                                   # overview margin and gap (focus_gallery.build_overview)
BG, FG = 14, 236                                # overview background and credit-text grey
STARTS = {                                      # PLAN.md frozen (x, y) starts, request order
    "343": ((4897, 549), (4549, 578), (4373, 644), (4018, 665), (3404, 698), (2803, 776), (2445, 825),
            (1927, 960), (1492, 976), (1180, 1015), (945, 1064), (771, 975), (516, 1062), (2626, 1456),
            (2276, 1546), (1916, 1545), (1637, 1566), (1413, 1489)),
    "306": ((5110, 2240), (6050, 2240), (6990, 2240), (6990, 2800), (6050, 2800), (5110, 2800)),
}
SITES = {"343": tuple(f"letter:{i}" for i in range(1, 19)),   # trial identifiers, never shown
         "306": ("top:x=1/6", "top:x=1/2", "top:x=5/6", "bottom:x=5/6", "bottom:x=1/2", "bottom:x=1/6")}
FRAME = "raw frame, unflipped, may look mirrored"
NOTE = "Counts only. Predictions and locations, not a reading. Return views excluded. No scoring."
FORECAST_NOTE = "call gates hold by construction; CT-block gates are the lock.py geometric forecast"
PLACEHOLDER, URI = "/*DATA*/null", "data:image/png;base64,"
URIS = {"ct", "ink", "ref", "crop"}
ZERO = dict(pixels=0, ge8=0, max_abs=0)
TRIAL_CODE = {"focus", "focus_trial", "mesh_render.dylib"}
CHECKS = {"maps_exact", "centers_exact", "tiles", "keys", "calls", "empty", "fresh_empty", "hits", "audit_center",
          "ablation_center", "ablation_counts", "cache_capacity", "ct_receipts", "first_view_below_quarter",
          "fewer_after_requests", "nonempty_prediction", "return_free"}
FILES = dict(html="figures/focus/index.html", summary="figures/focus/summary.json",
             overview="figures/focus/overview.png", template="mesh/focus.html",
             frozen="evidence/focus/frozen.json", verdict="evidence/focus/verdict.json",
             audit="evidence/focus/audit.json", rec343="evidence/focus/343.json", rec306="evidence/focus/306.json",
             rep343="evidence/mesh/343.json", rep306="evidence/mesh/306.json", score="evidence/mesh/score.json")
SUMMARY_SCHEMA = "rapido-focus-gallery-summary/2"
EXTERNAL = re.compile(r"https?:|url\(|@import")          # same pattern as focus_gallery.build_html
# The only attribution accepted, copied from focus_gallery.CREDITS (same order). Any edit to a name, link,
# licence or scope sentence fails; update both files together if the credits are ever revised.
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
    licence=dict(name="CC BY-NC 4.0", href="https://creativecommons.org/licenses/by-nc/4.0/"),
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
SCOPE = ("consistency of the published files only; no inference, CT reconstruction, performance or legibility "
         "is validated")


class Check:
    def __init__(self):
        self.failures = []

    def __call__(self, ok, msg):
        if not ok:
            self.failures.append(msg)
        return bool(ok)

    @contextlib.contextmanager
    def section(self, name):
        try:
            yield
        except Exception as e:  # malformed or missing field: report, continue with the next section
            self.failures.append(f"{name}: malformed ({type(e).__name__}: {str(e)[:60]})")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def digest(a):
    return sha(np.ascontiguousarray(a).data)


def keys_sha(keys):
    return sha("\n".join(sorted(keys)).encode())


def list_sha(keys):
    return sha("\n".join(keys).encode())


def starts(n):
    return [*range(0, n - TILE, STRIDE), n - TILE]


def tiles_of(x, y, H, W):
    return [(r, c) for r in starts(H) if r < y + VIEW and r + TILE > y for c in starts(W) if c < x + VIEW and c + TILE > x]


def diff(a, b):
    d = np.abs(a.astype(np.int16) - b)
    return dict(pixels=int(np.count_nonzero(d)), ge8=int(np.count_nonzero(d >= LEVELS)), max_abs=int(d.max()))


def loads(raw):
    def pairs(items):
        if len({k for k, _ in items}) != len(items):
            raise ValueError("duplicate JSON key")
        return dict(items)

    def nonfinite(_):
        raise ValueError("non-finite JSON number")
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=nonfinite)


def compact(o):
    return json.dumps(o, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()


def indented(o, sort):
    return (json.dumps(o, indent=1, sort_keys=sort, allow_nan=False) + "\n").encode()


def png(data, shape=None):
    """Strict decode: signature, single frame, 8-bit gray, optional shape."""
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG")
    with Image.open(io.BytesIO(data)) as im:
        if im.format != "PNG" or im.mode != "L" or getattr(im, "n_frames", 1) != 1:
            raise ValueError("not a single-frame 8-bit gray PNG")
        a = np.array(im)
    if shape is not None and a.shape != tuple(shape):
        raise ValueError(f"PNG shape {a.shape}")
    return a


def uri_png(uri):
    if not (isinstance(uri, str) and uri.startswith(URI)):
        raise ValueError("not a PNG data URI")
    return base64.b64decode(uri[len(URI):], validate=True)


def label(key, j):
    if key == "343":
        return f"Site {j + 1} · {FRAME}"
    row, frac = SITES[key][j].split(":x=")
    return f"Site {j + 1} · repair box {row} row at x {frac} · {FRAME}"


def exact_credits(x):
    """True only for the known attribution block: same keys, order, types and text."""
    return json.dumps(x, allow_nan=False) == json.dumps(CREDITS)


def code_name(module):
    if module.endswith(".dylib"):
        return f"REPO/mesh/{module}"
    return f"REPO/rapido/{module[7:]}.py" if module.startswith("rapido.") else f"REPO/mesh/{module}.py"


# ------------------------------------------------------------------ sections

def payload(c, html, template):
    """Gallery data between the unchanged template halves, in canonical form. JS is never run."""
    t, h = template.decode("utf-8"), html.decode("utf-8")
    c(t.count(PLACEHOLDER) == 1, "mesh/focus.html: data placeholder not exactly once")
    pre, post = t.split(PLACEHOLDER, 1)
    if not c(h.startswith(pre) and h.endswith(post) and len(h) > len(pre) + len(post),
             "index.html differs from mesh/focus.html outside the data payload"):
        return None
    text = h[len(pre):len(h) - len(post)]
    doc = loads(text)
    canon = json.dumps(doc, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    canon = canon.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    c(canon == text, "index.html payload is not in the gallery's canonical form")
    c(list(doc) == ["name", "subjects", "credits"], "index.html payload keys differ from the gallery's")
    c(exact_credits(doc.get("credits")), "index.html credits differ from the known attribution")
    rest = json.dumps({k: v for k, v in doc.items() if k != "credits"}, ensure_ascii=True)
    c(not EXTERNAL.search(pre + post) and not EXTERNAL.search(rest),
      "index.html references external resources outside the credits")
    c(all("letter" not in str(v.get("label")).lower() for s in doc["subjects"] for v in s["views"]),
      "index.html labels say 'letter' (PLAN: say 'Site')")
    c(doc["name"] == "Rapido Focus evidence" and [s["name"] for s in doc["subjects"]] == [NAMES[k] for k in KEYS],
      "index.html payload name or subject order")
    return doc


def chain(c, raw, J):
    fz, v, score = J["frozen"], J["verdict"], J["score"]
    fx, inputs = fz["fixtures"], v["inputs"]
    c(fz["protocol"] == "PLAN.md" and set(fz["subjects"]) == set(KEYS) and fz["view"] == VIEW and fz["lru"] == LRU,
      "frozen.json protocol, view, cache or subjects")
    c(sha(raw["score"]) == fx["DATA/run/score.json"] == inputs["run/score.json"],
      "evidence/mesh/score.json SHA-256 differs from frozen.json or verdict inputs")
    for k in KEYS:
        rep, fs, at = J[f"rep{k}"], fz["subjects"][k], f"evidence/mesh/{k}.json"
        c(sha(raw[f"rep{k}"]) == score["reports"][f"{k}.json"] == fx[f"DATA/run/{k}.json"] == inputs[f"run/{k}.json"],
          f"{at} SHA-256 differs from score.json, frozen.json or verdict inputs")
        c(rep["key"] == k and rep["name"] == NAMES[k] and rep["freeze_sha256"] == score["freeze_sha256"]
          and rep["checkpoint"] == fz["checkpoint"]["sha256"], f"{at} identity, freeze or checkpoint")
        c(all(rep["tiffs"][f"{k}.{t}.tif"] == fx[f"DATA/run/{k}.{t}.tif"] for t in ("after", "ct1")),
          f"{at} TIFF SHA-256 differs from frozen.json")
        c(rep["checksums"]["full"]["image"] == fs["after_decoded_sha256"] and rep["full"]["calls"]
          == fs["forecast"]["full_calls"] and rep["pixel_shape"] == fs["pixel_hw"],
          f"{at} full-map digest, calls or shape differs from frozen.json")
        c(v["subjects"][k]["records_sha256"] == sha(raw[f"rec{k}"]),
          f"evidence/focus/{k}.json SHA-256 differs from verdict.json")
    for n, enc in (("rec343", compact), ("rec306", compact), ("verdict", compact),
                   ("frozen", lambda o: indented(o, True)), ("audit", lambda o: indented(o, True)),
                   ("summary", lambda o: indented(o, False))):
        c(raw[n] == enc(J[n]), f"{FILES[n]} is not in the exact form its producer writes")
    c(v["verdict"] == "PASS" and "error" not in v and v["checks"] and all(x is True for x in v["checks"].values()),
      "verdict.json is not a clean PASS")
    c(v["plan"] == dict(view=VIEW, cache_tiles=LRU, device="mps", ge_levels=LEVELS, order=list(KEYS)),
      "verdict.json plan differs from PLAN.md")
    names = {"letters": "WORK/letters343.json", "checkpoint": "CHECKPOINT"}
    pins = dict(fx, **{"WORK/letters343.json": fz["work"]["letters343.json"], "CHECKPOINT": fz["checkpoint"]["sha256"]})
    c({names.get(n, f"DATA/{n}"): h for n, h in inputs.items()} == pins, "verdict.json inputs differ from frozen.json")
    c(TRIAL_CODE <= set(v["code"]) and all(fz["code"].get(code_name(n)) == h for n, h in v["code"].items()),
      "verdict.json code differs from frozen.json")
    c(set(v["versions"]) == {"python", "numpy", "torch", "pillow"}
      and all(fz["versions"].get(k) == x for k, x in v["versions"].items()), "verdict.json versions differ from freeze")
    c(set(v["subjects"]) == set(KEYS), "verdict.json subjects")


def subject(c, key, rec, rec_sha, fz, rep, psub):
    """One subject: records vs PLAN.md, frozen.json and the decoded embedded PNGs. Returns derived numbers."""
    n, fs, w = len(SITES[key]), fz["subjects"][key], f"evidence/focus/{key}.json"
    H, W = rec["pixel_hw"]
    rows, reads = rec["rows"], fs["reads"]
    c(rec["key"] == key and rec["name"] == NAMES[key] and rec["view"] == VIEW and rec["cache_tiles"] == LRU
      and rec["pixel_hw"] == fs["pixel_hw"] and H % CELL == 0 and W % CELL == 0, f"{w} head differs from freeze")
    revised = rec["revised_keys"]
    c(len(revised) == rec["revised_blocks"] == fs["revised_keys"] and list_sha(revised) == fs["revised_sha256"],
      f"{w} revised CT baseline differs from frozen.json")
    c(rec["inventory_blocks"] == fs["inventory_keys"] == rep["chunks"], f"{w} inventory size differs")
    c(set(psub) == {"name", "w", "h", "thumb", "views"} and [psub["w"], psub["h"]] == [W, H],
      f"index.html {key} subject header")
    thumb = png(uri_png(psub["thumb"]), (H // CELL, W // CELL))
    c(thumb.any() and set(np.unique(thumb).tolist()) <= {0, SUPPORT}, f"index.html {key} support thumbnail values")
    if not c(len(rows) == len(reads) == n + 1 and len(psub["views"]) == n,
             f"{w}: expected {n} requests plus one return, and {n} shown views"):
        raise ValueError("view count")
    revised, lru, seen, views, first, agree = set(revised), OrderedDict(), set(), [], None, 0
    for i, (r, fr) in enumerate(zip(rows, reads)):
        ret, at, f = i == n, f"{w} row {i}", r["focus"]
        x, y = STARTS[key][i % n]
        tiles = tiles_of(x, y, H, W)
        missing = [t for t in tiles if t not in lru]                 # independent LRU replay
        for t in tiles:
            lru[t] = True
            lru.move_to_end(t)
        while len(lru) > LRU:
            lru.popitem(last=False)
        fe, fetched = [tuple(o) for o in f["fresh_empty_origins"]], r["fetched"]
        new = set(fetched) - seen
        seen |= new
        agree += list_sha(fetched) == fr["needed_sha256"]
        c(r["i"] == i and r["role"] == ("return" if ret else "request") and r["site"] == SITES[key][i % n]
          and [r["x"], r["y"], r["w"], r["h"]] == [x, y, VIEW, VIEW] and x + VIEW <= W and y + VIEW <= H,
          f"{at} window differs from PLAN.md")
        c([fr["x"], fr["y"], fr["ret"]] == [x, y, ret] and [tuple(t) for t in fr["tiles"]] == tiles
          == [tuple(t) for t in r["tiles"]] and fr["hits"] == len(tiles) - len(missing),
          f"{at} tiles differ from frozen.json")
        c(f["tiles"] == len(tiles) and f["hits"] == len(tiles) - len(missing) and f["calls"] == f["counted_calls"]
          and f["tiles"] == f["calls"] + len(fe) + f["hits"] and fe == [t for t in missing if t in fe]
          and len(fe) <= f["empty"], f"{at} tile, hit or call accounting")
        c(fetched == sorted(set(fetched)) and len(fetched) == f["keys"] == f["key_reads"]
          and keys_sha(fetched) == f["keys_sha256"] and set(fetched) <= set(r["plan_keys"]) <= revised
          and f["new_keys"] == len(new), f"{at} CT keys")
        c(r["ok"] and all(o is True for o in r["ok"].values()), f"{at} has a false check")
        c(r["diff"]["map"] == ZERO and r["diff"]["center"] == ZERO and r["sha"]["focus"] == r["sha"]["reference"]
          and r["sha"]["ct"] == r["sha"]["reference_ct"], f"{at} Focus map or CT centre differs from the reference")
        if ret:
            c("ablation" not in r and f["calls"] == f["counted_calls"] == f["keys"] == f["key_reads"] == 0
              and fetched == [] and f["hits"] == f["tiles"] and not fe, f"{w} return view is not free")
            continue
        a, pv = r["ablation"], psub["views"][i]
        c(a["center"] == ZERO and a["calls"] == a["counted_calls"] and a["tiles"] == len(starts(VIEW)) ** 2,
          f"{at} ablation centre or counts")
        img = {}
        for k, uri, file_sha, arr_sha in (("ct", pv["ct"], r["png"]["ct"], r["sha"]["ct"]),
                                          ("focus", pv["ink"], r["png"]["focus"], r["sha"]["focus"]),
                                          ("reference", pv["ref"], r["png"]["reference"], r["sha"]["reference"]),
                                          ("crop", pv["crop"], a["png"], a["sha"])):
            b = uri_png(uri)
            img[k] = png(b, (VIEW, VIEW))
            c(sha(b) == file_sha and digest(img[k]) == arr_sha, f"{at} embedded {k} PNG differs from the record")
        fd, cd = diff(img["focus"], img["reference"]), diff(img["crop"], img["reference"])
        c(fd == ZERO, f"{at} decoded Focus differs from the full reference in {fd['pixels']} px")
        c(cd == a["map"], f"{at} decoded crop vs reference {cd} differs from the record {a['map']}")
        c(int(np.count_nonzero(img["focus"])) == f["nonzero"], f"{at} nonzero pixel count")
        shown = dict(x=x, y=y, w=VIEW, h=VIEW, label=label(key, i), calls=f["calls"], hits=f["hits"],
                     tiles=f["tiles"], chunks=f["keys"], totalChunks=len(seen), mismatch=fd["pixels"],
                     changed=cd["pixels"])
        c(set(pv) == set(shown) | URIS and {k: pv[k] for k in shown} == shown,
          f"index.html {key} view {i + 1} differs from the record")
        views.append(dict(r=r, cum=len(seen), label=shown["label"]))
        first = first or img
    req, ret = rows[:n], rows[n]
    union = set().union(*(set(r["fetched"]) for r in req))
    every = union | set(ret["fetched"])
    c(len(seen) == len(union) == sum(r["focus"]["new_keys"] for r in req), f"{w} CT key union vs new keys")
    rc, meta = rec["receipts"], fz["fixtures"][f"DATA/ct/{key}/.zarray"]
    c(set(rc) == {"focus", "audit", "ablation"} and all(
        x["ok"] is True and x["network_bytes"] == 0 and x["metadata_sha256"] == meta and x["keys"] == sorted(set(x["keys"]))
        and x["chunks"] == len(x["keys"]) and x["raw_bytes"] == x["chunks"] * CHUNK ** 3 for x in rc.values())
      and rc["focus"]["keys"] == sorted(every) and rc["focus"]["key_reads"] == sum(r["focus"]["key_reads"] for r in rows)
      and rc["focus"]["invocations"] == sum(r["focus"]["fetches"] for r in rows), f"{w} CT receipts")
    cover = np.zeros((H, W), bool)
    for r in req:
        cover[r["y"]:r["y"] + VIEW, r["x"]:r["x"] + VIEW] = True
    return dict(H=H, W=W, n=n, rows=rows, req=req, ret=ret, union=union, every=every, views=views, first=first,
                agree=agree, cover=int(cover.sum()), support=int(np.count_nonzero(thumb)), sha=rec_sha, fs=fs, rc=rc,
                fc=rep["full"]["calls"], fb=fs["revised_keys"], ft=len(starts(H)) * len(starts(W)),
                nonzero=sum(r["focus"]["nonzero"] for r in req))


def gates(d):
    req, ret, rf = d["req"], d["ret"], d["ret"]["focus"]
    return dict(maps_exact=sum(r["diff"]["map"]["pixels"] for r in d["rows"]) == 0,
                centers_exact=sum(r["diff"]["center"]["pixels"] for r in d["rows"]) == 0,
                count_checks=True, ct_receipts=True,
                first_view_below_quarter=4 * req[0]["focus"]["calls"] < d["fc"] and 4 * len(req[0]["fetched"]) < d["fb"],
                fewer_after_requests=sum(r["focus"]["calls"] for r in req) < d["fc"] and len(d["union"]) < d["fb"],
                nonempty_prediction=d["nonzero"] > 0,
                return_free=rf["calls"] == rf["counted_calls"] == 0 and ret["fetched"] == [] and rf["key_reads"] == 0,
                ablation_centers_exact=all(r["ablation"]["center"]["pixels"] == 0 for r in req))


def verdict_agg(d):
    """focus_trial.summarize rebuilt from the records."""
    req, ret, fc, fb = d["req"], d["ret"], d["fc"], d["fb"]
    focus = {k: sum(r["focus"][k] for r in req) for k in ("tiles", "calls", "hits", "empty", "fetches", "key_reads",
                                                          "nonzero")}
    focus.update(unique_blocks=len(d["union"]), raw_bytes=len(d["union"]) * CHUNK ** 3,
                 map_mismatch=sum(r["diff"]["map"]["pixels"] for r in req),
                 center_mismatch=sum(r["diff"]["center"]["pixels"] for r in req))
    abl = [r["ablation"] for r in req]
    return dict(
        requests=len(req), coverage_pixels=d["cover"], focus=focus, full=dict(calls=fc, blocks=fb, tiles=d["ft"]),
        thresholds=dict(first_calls_lt=fc / 4, first_blocks_lt=fb / 4, total_calls_lt=fc, total_blocks_lt=fb),
        first=dict(site=req[0]["site"], x=req[0]["x"], y=req[0]["y"], calls=req[0]["focus"]["calls"],
                   blocks=len(req[0]["fetched"])),
        returned=dict(ret["focus"], map_mismatch=ret["diff"]["map"]["pixels"],
                      center_mismatch=ret["diff"]["center"]["pixels"]),
        ablation=dict(views=len(abl), calls=sum(a["calls"] for a in abl), tiles=sum(a["tiles"] for a in abl),
                      unique_blocks=d["rc"]["ablation"]["chunks"], key_reads=d["rc"]["ablation"]["key_reads"],
                      map_pixels=sum(a["map"]["pixels"] for a in abl), map_ge8=sum(a["map"]["ge8"] for a in abl),
                      max_abs=max((a["map"]["max_abs"] for a in abl), default=0),
                      center_mismatch=sum(a["center"]["pixels"] for a in abl)),
        receipts={k: {i: x for i, x in v.items() if i != "keys"} for k, v in d["rc"].items()})


def audit_subject(d, ablation):
    """audit.subject report rebuilt from the records."""
    req, ret, fs, rows = d["req"], d["ret"], d["fs"], d["rows"]
    tot = lambda k: sum(r["focus"][k] for r in req)  # noqa: E731
    return dict(
        requests=len(req), full=dict(calls=d["fc"], blocks=d["fb"]),
        mismatch=dict(map=sum(r["diff"]["map"]["pixels"] for r in rows),
                      center=sum(r["diff"]["center"]["pixels"] for r in rows)),
        checks=dict.fromkeys(("window", "tiles", "hits", "fresh_empty", "calls", "keys", "digests", "baseline"), True),
        first=dict(site=req[0]["site"], calls=req[0]["focus"]["calls"], blocks=len(req[0]["fetched"]),
                   tiles=req[0]["focus"]["tiles"]),
        totals=dict(tiles=tot("tiles"), calls=tot("calls"), hits=tot("hits"),
                    fresh_empty=sum(len(r["focus"]["fresh_empty_origins"]) for r in req), key_reads=tot("key_reads"),
                    unique_blocks=len(d["union"]), raw_bytes=len(d["union"]) * CHUNK ** 3, nonzero=d["nonzero"],
                    coverage_pixels=d["cover"]),
        returned=dict(tiles=ret["focus"]["tiles"], hits=ret["focus"]["hits"], calls=ret["focus"]["calls"],
                      keys=len(ret["fetched"])),
        forecast=dict(fs["forecast"], reads_agreeing=d["agree"], reads=len(rows), note=FORECAST_NOTE),
        reported={k: fs.get(k) for k in ("centres_on_valid_cells", "unique_pixels", "changed_box_pixels",
                                         "changed_box_covered")},
        ablation=ablation)


def summary_doc(D, verdict_sha, files):
    """focus_gallery.build_summary rebuilt from the records."""
    subs = []
    for key in KEYS:
        d, views = D[key], []
        for j, v in enumerate(d["views"]):
            r, a = v["r"], v["r"]["ablation"]
            f = r["focus"]
            views.append(dict(
                site=j + 1, position=v["label"].split(" · ")[1] if key == "306" else None,
                x=r["x"], y=r["y"], w=VIEW, h=VIEW,
                focus=dict(tiles=f["tiles"], calls=f["calls"], reused_tiles=f["hits"], empty_tiles=f["empty"],
                           ct_blocks_fetched=f["keys"], ct_blocks_new=f["new_keys"], ct_blocks_cumulative=v["cum"],
                           nonzero_pixels=f["nonzero"], pixels_differing_from_full=0,
                           centre_pixels_differing_from_ct1=0),
                independent_crop=dict(tiles=a["tiles"], calls=a["calls"], ct_blocks=a["keys"],
                                      pixels_differing_from_full=a["map"]["pixels"],
                                      pixels_differing_by_ge8=a["map"]["ge8"], max_abs=a["map"]["max_abs"],
                                      centre_pixels_differing_from_ct1=0),
                png_sha256=dict(ct=r["png"]["ct"], focus=r["png"]["focus"], full=r["png"]["reference"], crop=a["png"])))
        tot = lambda part, k: sum(x[part][k] for x in views)  # noqa: E731
        subs.append(dict(
            key=key, name=NAMES[key], pixel_hw=[d["H"], d["W"]], support_cells=d["support"], views=views,
            totals=dict(views=len(views), focus_calls=tot("focus", "calls"), focus_tiles=tot("focus", "tiles"),
                        focus_reused_tiles=tot("focus", "reused_tiles"),
                        focus_unique_ct_blocks=views[-1]["focus"]["ct_blocks_cumulative"],
                        crop_calls=tot("independent_crop", "calls"),
                        crop_pixels_differing_from_full=tot("independent_crop", "pixels_differing_from_full"),
                        crop_pixels_differing_by_ge8=tot("independent_crop", "pixels_differing_by_ge8")),
            records_sha256=d["sha"]))
    return dict(schema=SUMMARY_SCHEMA, frame="raw, unflipped", view_px=VIEW, note=NOTE, credits=CREDITS,
                source=dict(trial_verdict="PASS", verdict_sha256=verdict_sha), files=files, subjects=subs)


def overview(c, data, D):
    """First view of each subject, CT | crop | Focus | |crop - full| x4, located pixel-exactly (text is ignored)."""
    ov = png(data)
    c(ov.shape[1] == 2 * M + 4 * VIEW + 3 * G, "overview.png width differs from the gallery layout")
    xs, y0, found = [M + k * (VIEW + G) for k in range(4)], 0, 0
    for key in KEYS:
        a = D[key]["first"]
        change = np.minimum(np.abs(a["crop"].astype(np.int16) - a["reference"]) * GAIN, 255).astype(np.uint8)
        panels = (a["ct"], a["crop"], a["focus"], change)
        y = next((y for y in range(y0, ov.shape[0] - VIEW + 1)
                  if np.array_equal(ov[y, xs[0]:xs[0] + VIEW], panels[0][0])
                  and all(np.array_equal(ov[y:y + VIEW, x:x + VIEW], p) for x, p in zip(xs, panels))), None)
        if c(y is not None, f"overview.png lacks the exact first-view panels of {key}"):
            y0, found = y + VIEW, found + 1
    if found < len(KEYS):
        return                                          # no reliable panel bottom, credit rows not judged
    # Credit rows: focus_gallery draws them in FG below the last panel (its note and the disclaimer are DIM).
    # Count separate text lines; the two credit paragraphs give at least two. Font-dependent, so no OCR.
    ink = (ov[y0:] == FG).any(axis=1).astype(np.int8)
    lines = int(np.count_nonzero(np.diff(np.concatenate(([0], ink))) == 1))
    c(lines >= 2, f"overview.png lacks the credit text rows below the panels ({lines} found)")
    c((ov[-20:] == BG).all(), "overview.png bottom margin is not empty (credit text clipped or altered)")


def report(key, d, g):
    req, ret, f = d["req"], d["ret"], lambda k: sum(r["focus"][k] for r in d["req"])
    abl = [r["ablation"] for r in req]
    return dict(
        name=NAMES[key], requests=len(req), embedded_pngs_decoded=4 * len(req),
        focus=dict(calls=f("calls"), tiles=f("tiles"), reused_tiles=f("hits"), unique_ct_blocks=len(d["union"]),
                   pixels_differing_from_full=0 if g["maps_exact"] else None),
        full_map=dict(calls=d["fc"], ct_blocks=d["fb"]),
        first=dict(x=req[0]["x"], y=req[0]["y"], calls=req[0]["focus"]["calls"], ct_blocks=len(req[0]["fetched"])),
        returned=dict(tiles=ret["focus"]["tiles"], hits=ret["focus"]["hits"], calls=ret["focus"]["calls"],
                      ct_blocks=len(ret["fetched"])),
        independent_crop=dict(calls=sum(a["calls"] for a in abl), pixels_differing_from_full=sum(
            a["map"]["pixels"] for a in abl), by_ge8=sum(a["map"]["ge8"] for a in abl),
            max_abs=max(a["map"]["max_abs"] for a in abl)),
        rule_on_recorded_counts=g)


def verify(root):
    root, c, raw, J, D = Path(root), Check(), {}, {}, {}
    for n, rel in FILES.items():
        p = root / rel
        if c(p.is_file() and not p.is_symlink(), f"{rel} is missing or not a regular file"):
            raw[n] = p.read_bytes()
    out = dict(ok=False, scope=SCOPE, sha256={FILES[n]: sha(b) for n, b in raw.items()}, subjects={})
    if not c.failures:
        with c.section("JSON"):
            J = {n: loads(raw[n]) for n in FILES if n not in ("html", "template", "overview")}
        with c.section("index.html"):
            J["payload"] = payload(c, raw["html"], raw["template"])
    if len(J) == len(FILES) - 2 and J["payload"] is not None:
        with c.section("hash chain"):
            chain(c, raw, J)
        for i, key in enumerate(KEYS):
            with c.section(f"evidence/focus/{key}.json"):
                D[key] = subject(c, key, J[f"rec{key}"], sha(raw[f"rec{key}"]), J["frozen"], J[f"rep{key}"],
                                 J["payload"]["subjects"][i])
    if len(D) == len(KEYS):
        v, G_ = J["verdict"], {k: gates(D[k]) for k in KEYS}
        for k in KEYS:
            with c.section(f"verdict.json {k}"):
                vs = v["subjects"][k]
                c({x: y for x, y in vs.items() if x not in ("checks", "passed", "records_sha256")} == verdict_agg(D[k]),
                  f"verdict.json {k} aggregates differ from the records")
                c(set(vs["checks"]) == CHECKS and all(x is True for x in vs["checks"].values()) and vs["passed"] is True,
                  f"verdict.json {k} checks")
            c(all(G_[k].values()), f"{k}: PLAN.md rule fails on the recorded counts: "
                                   f"{[g for g, ok in G_[k].items() if not ok]}")
            out["subjects"][k] = report(k, D[k], G_[k])
        with c.section("audit.json"):
            want = dict(protocol="PLAN.md", verdict="PASS", frozen_sha256=sha(raw["frozen"]), gates=G_,
                        subjects={k: audit_subject(D[k], v["subjects"][k].get("ablation")) for k in KEYS},
                        trial=dict(verdict="PASS", exit_code=0, error=None, checks=v["checks"],
                                   records={k: D[k]["sha"] for k in KEYS}))
            got = J["audit"]
            c(got == want, "audit.json differs from the audit rebuilt from the records: "
                           f"{sorted(x for x in set(got) | set(want) if got.get(x) != want.get(x))}")
        with c.section("summary.json"):
            files = dict(template_sha256=sha(raw["template"]), index_html_sha256=sha(raw["html"]),
                         overview_png_sha256=sha(raw["overview"]))
            want = summary_doc(D, sha(raw["verdict"]), files)
            got = J["summary"]
            c(got.get("schema") == SUMMARY_SCHEMA, f"summary.json schema is not {SUMMARY_SCHEMA}")
            c(exact_credits(got.get("credits")), "summary.json credits differ from the known attribution")
            if c(got == want, "summary.json differs from the summary rebuilt from the records and files"):
                c(raw["summary"] == indented(want, False), "summary.json key order differs from the gallery's")
            rest = json.dumps({k: v for k, v in got.items() if k != "credits"}, ensure_ascii=False)
            c("letter" not in rest.lower(), "summary.json says 'letter' outside the credits (PLAN: say 'Site')")
            c(not EXTERNAL.search(rest), "summary.json names external addresses outside the credits")
        with c.section("overview.png"):
            overview(c, raw["overview"], D)
    out.update(ok=not c.failures, failure_count=len(c.failures), failures=c.failures[:40])
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: python check_focus.py REPO", file=sys.stderr)
        return 2
    out = verify(argv[0])
    print(json.dumps(out, indent=1))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
