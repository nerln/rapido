# SPDX-License-Identifier: MIT
"""Offline standalone gallery of the 30 Rapido Live sites per surface, from scored evidence.

    python -m rapido.live_gallery OUTPUT_DIR GALLERY_DIR      (run from the repository root)

Read-only on OUTPUT_DIR. Requires score.json, both raw reports and both full TIFFs per surface.
Every report must match its SHA-256 in score.json; every TIFF must match its file and decoded
SHA-256 in the report and the initial / last image hashes, before any pixel is used. Nothing is
scored again. Writes, exclusively, GALLERY_DIR/index.html: lossless 384 x 384 PNG crops as data
URLs, exact bytes, no contrast change, no network, no local paths. Fails closed (nothing written).
"""
import argparse
import base64
import hashlib
import html
import io
import json
import sys
from statistics import median
from pathlib import Path

import numpy as np
from PIL import Image

from .live_bench import RECIPE, names, digest
from .live_score import SCORE_FORMAT, Invalid, need, reject_constant

CROP = 384
HALF = CROP // 2
GOLD = (212, 160, 23)
SOURCE = "https://scrollprize.org/data#how-to-cite"
READER = "https://huggingface.co/domenicor046/reader-v3"
LICENCE = "https://creativecommons.org/licenses/by-nc/4.0/"
ATTRIBUTION = "Vesuvius Challenge – CT Scans of Herculaneum Papyri"


# ---- verified evidence ---------------------------------------------------------------------------

def sha(b):
    return hashlib.sha256(b).hexdigest()


def read_pinned(path, expected, what):
    """Read bytes once, check their SHA-256, return the same bytes (no re-read after the check)."""
    need(path.is_file(), f"missing {what}")
    b = path.read_bytes()
    need(isinstance(expected, str) and sha(b) == expected, f"{what}: SHA-256 differs")
    return b


def decode_tiff_bytes(b, what):
    with Image.open(io.BytesIO(b)) as im:
        need(im.format == "TIFF" and im.mode == "L", f"{what}: not an 8-bit grayscale TIFF")
        return np.array(im)


def is_int(v):
    return type(v) is int


def load_score(out, expected_sha=None):
    p = out / "score.json"
    need(p.is_file(), "missing score.json")
    raw = p.read_bytes() if expected_sha is None else read_pinned(p, expected_sha, "score")
    sc = json.loads(raw, parse_constant=reject_constant)
    need(isinstance(sc, dict) and sc.get("format") == SCORE_FORMAT, "score.json format")
    surf = sc.get("surfaces")
    need(isinstance(surf, list) and len(surf) == 2 and all(isinstance(s, dict) for s in surf),
         "score.json must hold exactly two surfaces")
    order = [s.get("name") for s in surf]
    need(all(isinstance(n, str) and n and "/" not in n and not n.startswith(".") for n in order)
         and len(set(order)) == 2, "score.json surface names")
    need(isinstance(sc.get("reports"), dict) and set(sc["reports"]) == {names(n)["report"] for n in order},
         "score.json report list")
    return sc, order


def load_surface(out, sc, name):
    """Verified (report, initial image, last image) for one surface."""
    files = names(name)
    raw = read_pinned(out / files["report"], sc["reports"][files["report"]], f"{name} report")
    rep = json.loads(raw, parse_constant=reject_constant)
    need(isinstance(rep, dict) and rep.get("surface") == name, f"{name}: report identity")
    shape = rep["shape"]
    need(isinstance(shape, list) and len(shape) == 3 and all(is_int(v) and v > 0 for v in shape),
         f"{name}: shape")
    h, w = shape[1:]
    sites, st, n = rep["sites"], rep["stamps"], RECIPE["stamps"]
    need(isinstance(sites, list) and isinstance(st, list) and len(sites) == len(st) == n, f"{name}: 30 sites")
    for k, (s, site) in enumerate(zip(st, sites)):
        need(isinstance(s, dict) and isinstance(site, dict) and s["index"] == k + 1
             and all(is_int(s[f]) for f in ("y", "x", "radius", "delta", "calls", "changed_pixels",
                                              "outside_pixels"))
             and (s["y"], s["x"]) == (site["y"], site["x"])
             and HALF <= s["y"] < h - HALF and HALF <= s["x"] < w - HALF
             and 0 < s["radius"] <= HALF and type(s["seconds"]) in (int, float),
             f"{name}: stamp {k + 1}")
    times = sorted(s["seconds"] for s in st)
    row = next(r for r in sc["surfaces"] if r["name"] == name)
    need(median(times) == row["median_s"] and times[28] == row["p95_s"], "timings disagree")
    imgs = {}
    for k in ("initial", "last"):
        t = rep["tiffs"][k]
        need(isinstance(t, dict) and t.get("name") == files[k], f"{name}: {k} TIFF record")
        b = read_pinned(out / files[k], t["sha256"], f"{name} {k} TIFF")
        need(len(b) == t["bytes"], f"{name}: {k} TIFF size")
        img = decode_tiff_bytes(b, f"{name} {k} TIFF")
        need(img.shape == (h, w) and img.dtype == np.uint8, f"{name}: {k} TIFF shape")
        need(digest(img) == t["decoded_sha256"], f"{name}: {k} TIFF decoded hash")
        imgs[k] = img
    need(digest(imgs["initial"]) == rep["initial"]["image_sha256"], f"{name}: initial image hash")
    need(digest(imgs["last"]) == st[-1]["image_sha256"], f"{name}: last image hash")
    return rep, imgs["initial"], imgs["last"]


# ---- images --------------------------------------------------------------------------------------

def crop(img, y, x):
    c = img[y - HALF:y + HALF, x - HALF:x + HALF]
    need(c.shape == (CROP, CROP), "crop outside the image")
    return np.ascontiguousarray(c)


def png_url(im):
    buf = io.BytesIO()
    im.save(buf, "PNG", compress_level=9)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def gray_url(a):
    """Lossless 8-bit grayscale PNG of the exact bytes (no scaling, no contrast change)."""
    return png_url(Image.frombytes("L", (a.shape[1], a.shape[0]), a.tobytes()))


def mask_url(m):
    """Palette PNG: index 0 transparent, index 1 gold."""
    im = Image.frombytes("P", (m.shape[1], m.shape[0]), m.astype(np.uint8).tobytes())
    im.putpalette([0, 0, 0, *GOLD])
    buf = io.BytesIO()
    im.save(buf, "PNG", compress_level=9, transparency=0)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


# ---- HTML ----------------------------------------------------------------------------------------

e = html.escape

CSS = """
:root{--paper:#f7f2e6;--card:#fffdf7;--ink:#1d1a15;--soft:#5b5346;--rule:#d9cfba;--gold:#d4a017;--mark:#1f4fa8}
*{box-sizing:border-box}
html{scroll-padding-top:3.5rem}@media(min-width:840px){.site{min-height:calc(100svh - 3.5rem)}}@media(max-width:839px){html{scroll-padding-top:11rem}}
@media (prefers-reduced-motion:no-preference){html{scroll-behavior:smooth}}
body{margin:0;background:var(--paper);color:var(--ink);font:17px/1.55 "Iowan Old Style","Palatino Linotype",Palatino,Georgia,serif}
a{color:var(--mark)}
:focus-visible{outline:3px solid var(--mark);outline-offset:2px}
.wrap{max-width:860px;margin:0 auto;padding:0 1.25rem}
header.top{padding:3rem 0 1.5rem;border-bottom:1px solid var(--rule)}
h1{font-size:2.1rem;line-height:1.15;margin:0 0 .5rem;font-weight:600;letter-spacing:-.01em}
h2{font-size:1.35rem;margin:2.5rem 0 .5rem;font-weight:600}
h3{font-size:1.05rem;margin:0 0 .6rem;font-weight:600;font-variant-numeric:tabular-nums}
.lede{color:var(--soft);margin:.25rem 0}
.controls{position:sticky;top:0;z-index:2;background:rgba(247,242,230,.96);border-bottom:1px solid var(--rule)}
.controls .wrap{display:flex;flex-wrap:wrap;gap:.5rem 1.5rem;align-items:center;padding:.6rem 1.25rem}
fieldset{border:0;margin:0;padding:0;display:flex;gap:.25rem;align-items:center;flex-wrap:wrap}
legend{float:left;margin-right:.5rem;font-variant:small-caps;letter-spacing:.04em;color:var(--soft)}
.chip{display:inline-flex;align-items:center;gap:.35rem;padding:.25rem .7rem;border:1px solid var(--rule);border-radius:999px;background:var(--card);cursor:pointer;font-size:.95rem}
.chip:has(input:checked){border-color:var(--ink);background:var(--ink);color:var(--paper)}
.chip input{accent-color:var(--gold);margin:0}
.swatch{display:inline-block;width:.8em;height:.8em;background:var(--gold);border:1px solid var(--ink);vertical-align:-.05em}
.ring{display:inline-block;width:.9em;height:.9em;border:2px dashed var(--mark);border-radius:50%;vertical-align:-.1em}
.key{margin:1rem 0 0;padding:.8rem 1rem;background:var(--card);border-left:3px solid var(--ink)}
.key p{margin:.2rem 0}
.surface>header{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:baseline;gap:.5rem;border-bottom:2px solid var(--ink);margin-top:2rem}
.surface>header h2{margin:0 0 .3rem}
.meta{color:var(--soft);font-size:.92rem;font-variant-numeric:tabular-nums}
ol.index{list-style:none;display:flex;flex-wrap:wrap;gap:.3rem;padding:0;margin:.8rem 0 1.5rem}
ol.index a{display:inline-block;min-width:2.4rem;text-align:center;padding:.1rem .3rem;border:1px solid var(--rule);border-radius:4px;text-decoration:none;color:var(--ink);background:var(--card);font-variant-numeric:tabular-nums;font-size:.9rem}
.site{padding:1.4rem 0 1.6rem;border-bottom:1px solid var(--rule)}
.no{color:var(--soft);font-weight:400;margin-right:.4rem}
dl.facts{display:flex;flex-wrap:wrap;gap:.2rem 1.4rem;margin:0 0 .8rem;font-size:.93rem;font-variant-numeric:tabular-nums}
dl.facts div{display:flex;gap:.35rem}
dt{color:var(--soft)}dd{margin:0;font-weight:600}
.pair{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:1rem}
figure{margin:0}
.frame{position:relative;width:100%;max-width:384px;aspect-ratio:1;background:#000;border:1px solid var(--ink)}
.frame img,.frame svg{position:absolute;inset:0;width:100%;height:100%;image-rendering:pixelated;image-rendering:crisp-edges}
.frame .gold{display:none}
figcaption{font-size:.9rem;color:var(--soft);margin-top:.35rem;font-variant:small-caps;letter-spacing:.04em}
.note{font-size:.88rem;color:var(--soft);margin:.6rem 0 0;font-variant-numeric:tabular-nums}
body:has(#gold:checked) .frame .gold{display:block}
@supports selector(:has(a)){.surface{display:none}
body:has(#select-0:checked) #surface-0,body:has(#select-1:checked) #surface-1{display:block}}
section.text{margin-top:3rem}
section.text li{margin:.3rem 0}
footer{margin:3rem 0;padding-top:1rem;border-top:1px solid var(--rule);color:var(--soft);font-size:.9rem}
""".strip()


def outline(r):
    """Radius outline drawn on top of the crop (pixel centre of the site at 192.5); image bytes untouched."""
    c = HALF + 0.5
    return (f'<svg viewBox="0 0 {CROP} {CROP}" aria-hidden="true" focusable="false">'
            f'<circle cx="{c}" cy="{c}" r="{r}" fill="none" stroke="#fff" stroke-width="3" '
            f'vector-effect="non-scaling-stroke" opacity=".8"/>'
            f'<circle cx="{c}" cy="{c}" r="{r}" fill="none" stroke="#1f4fa8" stroke-width="1.6" '
            f'stroke-dasharray="5 3" vector-effect="non-scaling-stroke"/></svg>')


def site_html(i, name, s, ini, last, site):
    y, x, r = s["y"], s["x"], s["radius"]
    a, b = crop(ini, y, x), crop(last, y, x)
    m = a != b
    nm = int(np.count_nonzero(m))
    sid = f"surface-{i}-site-{s['index']:02d}"
    where = f"(y, x) = ({y}, {x})"
    facts = [("Δ depth", f"{s['delta']:+d} layer" + ("s" if abs(s["delta"]) != 1 else "")), ("radius", f"{r} px"),
             ("engine", f"{s['seconds']:.3f} s"), ("fresh tiles", f"{s['calls']:,}"),
             ("changed pixels", f"{s['changed_pixels']:,}"),
             ("outside changed offsets", f"{s['outside_pixels']:,}")]
    if not site["nonzero"] and not s["changed_pixels"]:
        facts.append(("Input window", "empty · map unchanged"))
    dl = "".join(f"<div><dt>{k}</dt><dd>{v}</dd></div>" for k, v in facts)
    o = outline(r)
    return (
        f'<section class="site" id="{sid}" aria-labelledby="{sid}-h">'
        f'<h3 id="{sid}-h"><span class="no">Site {s["index"]:02d} / {RECIPE["stamps"]}</span>{where}</h3>'
        f'<dl class="facts" aria-label="This edit only">{dl}</dl>'
        f'<div class="pair">'
        f'<figure><div class="frame"><img src="{gray_url(a)}" width="{CROP}" height="{CROP}" '
        f'alt="{e(name)} site {s["index"]}: prediction before any edit, {CROP} by {CROP} pixel crop centred on {where}">'
        f'{o}</div><figcaption>Before any edit</figcaption></figure>'
        f'<figure><div class="frame"><img src="{gray_url(b)}" width="{CROP}" height="{CROP}" '
        f'alt="{e(name)} site {s["index"]}: prediction after all {RECIPE["stamps"]} edits, same crop">'
        f'<img class="gold" src="{mask_url(m)}" width="{CROP}" height="{CROP}" '
        f'alt="Gold overlay: {nm:,} pixels in this crop differ from before">'
        f'{o}</div><figcaption>After all {RECIPE["stamps"]} edits</figcaption></figure>'
        f'</div>'
        f'<p class="note">{nm:,} of {CROP * CROP:,} crop pixels differ between the two images '
        f'(including effects from nearby edits).</p></section>')


def surface_html(i, name, summary, verdict, rep, ini, last):
    links = "".join(f'<li><a href="#surface-{i}-site-{s["index"]:02d}" '
                    f'aria-label="Site {s["index"]}">{s["index"]:02d}</a></li>' for s in rep["stamps"])
    peak = max(s["seconds"] for s in rep["stamps"])
    meta = (f'{rep["shape"][2]:,} × {rep["shape"][1]:,} px · median {summary["median_s"]:.3f} s · '
            f'p95 {summary["p95_s"]:.3f} s · max {peak:.3f} s · {e(str(verdict))}')
    sites = "".join(site_html(i, name, s, ini, last, site) for s,site in zip(rep["stamps"],rep["sites"]))
    return (f'<section class="surface" id="surface-{i}" aria-labelledby="surface-{i}-h">'
            f'<header><h2 id="surface-{i}-h">{e(name)}</h2><span class="meta">{meta}</span></header>'
            f'<nav aria-label="Sites of {e(name)}"><ol class="index">{links}</ol></nav>{sites}</section>')


def page(sc, order, bodies):
    n = RECIPE["stamps"]
    radios = "".join(
        f'<label class="chip"><input type="radio" name="surface" id="select-{i}"'
        f'{" checked" if i == 0 else ""}> {e(nm)}</label>' for i, nm in enumerate(order))
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'">
<meta name="referrer" content="no-referrer">
<title>Rapido Live · {n} brush sites per surface</title>
<style>{CSS}</style></head>
<body>
<header class="top"><div class="wrap">
<h1>Rapido Live · {n} depth edits per scroll</h1>
<p class="lede">Compare Reader V3 predictions on two Herculaneum scrolls. Select a scroll and a numbered location to inspect the same 384 × 384 pixels in both maps.</p>
<div class="key">
<p><strong>BEFORE ANY edit vs AFTER ALL {n} edits</strong></p>
<p>The <span class="ring" aria-hidden="true"></span> circle marks the brush radius. Turn on <span class="swatch" aria-hidden="true"></span> gold to see every pixel that differs between the two crops, including differences of a single gray level.</p>
<p>Timings and full-map counts describe <strong>one edit at that site only</strong>. “Outside changed offsets” counts prediction changes at pixels where sampling depth stayed the same.</p>
</div></div></header>
<nav class="controls" aria-label="View controls"><div class="wrap">
<fieldset><legend>Surface</legend>{radios}</fieldset>
<label class="chip"><input type="checkbox" id="gold"> <span class="swatch" aria-hidden="true"></span> Show changed pixels in gold</label>
</div></nav>
<main class="wrap">
{"".join(bodies)}
<section class="text" aria-labelledby="lim"><h2 id="lim">Limitations</h2><ul>
<li>These 8-bit prediction maps use the original contrast. A difference alone tells us nothing about ink accuracy or the correct surface geometry.</li>
<li>We simulated depth changes on 28-layer inputs. We chose the sites by sample density in the original volume, before examining predictions.</li>
<li>The images include all edits, so a nearby edit can affect the crop. Gold indicates where byte values differ, regardless of magnitude.</li>
<li>Timings cover one run on an Apple M4 with the model in memory. Loading, image transfer and display take additional time.</li>
<li>We tested two surfaces. Results may differ on other scrolls, models or hardware.</li>
</ul></section>
<section class="text" aria-labelledby="rights"><h2 id="rights">Sources and rights</h2>
<p>We used <a href="{READER}" rel="noopener noreferrer">Reader V3</a> with data from
<a href="{SOURCE}" rel="noopener noreferrer">{e(ATTRIBUTION)}</a>. The derived images are available under
<a href="{LICENCE}" rel="noopener noreferrer">CC BY-NC 4.0</a>.</p></section>
<footer>All images are embedded. This gallery works offline.</footer>
</main></body></html>
"""


def build(out, expected_sha=None):
    """Verify the scored evidence and return the page as a string (nothing written)."""
    out = Path(out)
    sc, order = load_score(out, expected_sha)
    bodies = []
    for i, name in enumerate(order):
        rep, ini, last = load_surface(out, sc, name)
        bodies.append(surface_html(i, name, sc["surfaces"][i], sc["verdict"], rep, ini, last))
        del ini, last
    return page(sc, order, bodies)


def write(out, gallery, expected_sha=None):
    out, gallery = Path(out), Path(gallery)
    need(out.is_dir(), "OUTPUT_DIR must exist")
    need(not gallery.resolve().is_relative_to(out.resolve()), "GALLERY_DIR must differ from OUTPUT_DIR")
    need(not (gallery / "index.html").exists(), "index.html already exists")
    text = build(out, expected_sha)
    gallery.mkdir(exist_ok=True)
    with open(gallery / "index.html", "x", encoding="utf-8") as f:
        f.write(text)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m rapido.live_gallery", description=__doc__.split("\n")[0])
    ap.add_argument("output", type=Path)
    ap.add_argument("gallery", type=Path)
    ap.add_argument("--score-sha256", help="pin the expected score file before reading reports")
    a = ap.parse_args(argv)
    try:
        write(a.output, a.gallery, a.score_sha256)
    except (Invalid, KeyError, TypeError, ValueError, OSError) as err:
        msg = str(err) if isinstance(err, Invalid) else ""  # other messages may hold local paths
        print(f"INVALID: {type(err).__name__} {msg}".rstrip(), file=sys.stderr)
        return 2
    print("gallery written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
