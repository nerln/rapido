"""Check the 24 gallery views against the bundled full prediction and central CT planes.

    python -I mesh/check_references.py .   # from the repository root

Reads only the local evidence and template. Checks archive contents, TIFF digests, frozen
coordinates and each embedded image against its full-array crop. No inference or CT
reconstruction runs. Exit 0 for agreement, 1 for discrepancies and 2 for usage errors.
"""
import base64, contextlib, hashlib, io, json, sys, zipfile  # noqa: E401
from pathlib import Path
import numpy as np
from PIL import Image

FROZEN_SHA256 = "0dff4e1b22e8734fca14d0100c1fff7e9a5d8d369309aeed4d7b359f6dc883ec"
KEYS, TAGS = ("343", "306"), ("after", "ct1")
NAMES = {"343": "PHerc0343", "306": "PHerc0306B"}
SITES = {"343": 18, "306": 6}
VIEW, LEVELS, MAX_ENTRY = 640, 8, 1 << 30
PLACEHOLDER, URI = "/*DATA*/null", "data:image/png;base64,"
FILES = dict(frozen="evidence/focus/frozen.json", verdict="evidence/focus/verdict.json",
             rec343="evidence/focus/343.json", rec306="evidence/focus/306.json", rep343="evidence/mesh/343.json",
             rep306="evidence/mesh/306.json", score="evidence/mesh/score.json", html="figures/focus/index.html",
             template="mesh/focus.html", zip343="evidence/focus/references/343.zip",
             zip306="evidence/focus/references/306.zip")
sha = lambda b: hashlib.sha256(b).hexdigest()  # noqa: E731
digest = lambda a: sha(np.ascontiguousarray(a).data)  # noqa: E731  (same array digest as focus_trial)

class Check(list):
    """Collects failure messages; section() turns a malformed input into one failure and moves on."""
    def __call__(self, ok, msg):
        ok or self.append(msg)
        return bool(ok)

    @contextlib.contextmanager
    def section(self, name):
        try:
            yield
        except Exception as e:  # malformed field, bad archive or image
            self.append(f"{name}: malformed ({type(e).__name__}: {str(e)[:80]})")

def diff(a, b):
    d = np.abs(a.astype(np.int16) - b)
    return dict(pixels=int(np.count_nonzero(d)), ge8=int(np.count_nonzero(d >= LEVELS)), max_abs=int(d.max()))

def loads(raw):
    def pairs(items):
        if len({k for k, _ in items}) != len(items):
            raise ValueError("duplicate JSON key")
        return dict(items)
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=lambda s: float(f"bad {s}"))  # NaN/Infinity raise

def decode(data, fmt, shape):
    """Strict decode: given format only, single frame, 8-bit gray, exact shape."""
    with Image.open(io.BytesIO(data), formats=(fmt,)) as im:
        if im.format != fmt or im.mode != "L" or getattr(im, "n_frames", 1) != 1:
            raise ValueError(f"not a single-frame 8-bit gray {fmt}")
        a = np.array(im)
    if a.dtype != np.uint8 or a.shape != tuple(shape):
        raise ValueError(f"{fmt} is {a.dtype} {a.shape}, expected uint8 {tuple(shape)}")
    return a

def png(uri):
    if not (isinstance(uri, str) and uri.startswith(URI)):
        raise ValueError("not a PNG data URI")
    b = base64.b64decode(uri[len(URI):], validate=True)
    return b, decode(b, "PNG", (VIEW, VIEW))

def payload(c, html, template):
    """Gallery data between the unchanged template halves, parsed as JSON. JavaScript is never run."""
    t, h = template.decode("utf-8"), html.decode("utf-8")
    pre, post = t.split(PLACEHOLDER, 1) if t.count(PLACEHOLDER) == 1 else ("\0", "\0")
    if not c(h.startswith(pre) and h.endswith(post) and len(h) > len(pre) + len(post),
             "index.html differs from mesh/focus.html outside the data payload (or placeholder not exactly once)"):
        return None
    doc = loads(h[len(pre):len(h) - len(post)])
    c([s["name"] for s in doc["subjects"]] == [NAMES[k] for k in KEYS], "index.html subject names or order")
    return doc

def tiffs(c, key, data):
    """The two TIFF byte strings of KEY.zip, or None if the archive is not exactly that."""
    want = [f"{key}.{t}.tif" for t in TAGS]
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        infos, names = z.infolist(), [i.filename for i in z.infolist()]
        if c(sorted(names) == sorted(want), f"{key}.zip holds {names}, expected exactly {want}") and c(
                all(not i.flag_bits & 1 and i.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                    and 0 < i.file_size <= MAX_ENTRY for i in infos), f"{key}.zip entries are not plain files"):
            return {t: z.read(f"{key}.{t}.tif") for t in TAGS}   # CRC verified by zipfile
    return None

def subject(c, key, raw, J, psub):
    """Hash chain, full arrays, every row and every shown view of one subject. Returns the views verified."""
    fz, fx, rep, rec, n = J["frozen"]["subjects"][key], J["frozen"]["fixtures"], J[f"rep{key}"], J[f"rec{key}"], SITES[key]
    c(sha(raw[f"rep{key}"]) == J["score"]["reports"][f"{key}.json"] == fx[f"DATA/run/{key}.json"],
      f"evidence/mesh/{key}.json SHA-256 differs from score.json or frozen.json")
    c(sha(raw[f"rec{key}"]) == J["verdict"]["subjects"][key]["records_sha256"],
      f"evidence/focus/{key}.json SHA-256 differs from verdict.json")
    hw = fz["pixel_hw"]
    c(rep["key"] == key and rep["name"] == NAMES[key] and rep["pixel_shape"] == hw == rec["pixel_hw"]
      and [psub["w"], psub["h"]] == hw[::-1], f"{key}: identity or shape differs between frozen, report, records, page")
    files, full = tiffs(c, key, raw[f"zip{key}"]), {}
    if files is None:
        return 0
    for t in TAGS:
        name = f"{key}.{t}.tif"
        c(sha(files[t]) == fx[f"DATA/run/{name}"] == rep["tiffs"][name], f"{name} bytes differ from frozen.json or report")
        full[t] = decode(files[t], "TIFF", hw)
    c(digest(full["after"]) == fz["after_decoded_sha256"] == rep["checksums"]["full"]["image"],
      f"{key}.after.tif decoded digest differs from frozen.json or report")
    c(digest(full["ct1"]) == fz["ct1_decoded_sha256"], f"{key}.ct1.tif decoded digest differs from frozen.json")
    rows, reads, views, (H, W), checked = rec["rows"], fz["reads"], psub["views"], hw, 0
    if not c(len(rows) == len(reads) == n + 1 and len(views) == len(fz["centres_xy"]) == n,
             f"{key}: expected {n} requests plus one return and {n} shown views"):
        return 0
    for i, (r, fr) in enumerate(zip(rows, reads)):
        x, y, at = r["x"], r["y"], f"{key} row {i}"
        if not c(type(x) is int and type(y) is int and [x, y, r["w"], r["h"]] == [fr["x"], fr["y"], fr["w"], fr["h"]]
                 == [x, y, VIEW, VIEW] and fr["ret"] is (i == n) and 0 <= x <= W - VIEW and 0 <= y <= H - VIEW,
                 f"{at} window differs from frozen.json or leaves the map"):
            continue
        crop = {t: full[t][y:y + VIEW, x:x + VIEW] for t in TAGS}
        c(r["sha"]["reference"] == r["sha"]["focus"] == digest(crop["after"]), f"{at} map digests differ from after.tif")
        c(r["sha"]["reference_ct"] == r["sha"]["ct"] == digest(crop["ct1"]), f"{at} CT digests differ from ct1.tif")
        if i == n:
            continue
        v, a, before = views[i], r["ablation"], len(c)
        c(fz["centres_xy"][i] == [x + VIEW // 2, y + VIEW // 2], f"{at} centre differs from frozen centres_xy")
        c([v["x"], v["y"], v["w"], v["h"]] == [x, y, VIEW, VIEW], f"index.html {key} view {i + 1} window differs")
        for k, rk, t in (("ref", "reference", "after"), ("ink", "focus", "after"), ("ct", "ct", "ct1")):
            b, img = png(v[k])
            c(sha(b) == r["png"][rk] and digest(img) == r["sha"][rk], f"{at} embedded {k} PNG differs from the record")
            c(np.array_equal(img, crop[t]), f"{at} embedded {k} differs from {key}.{t}.tif in "
                                            f"{int(np.count_nonzero(img != crop[t]))} px")
        b, img = png(v["crop"])
        c(sha(b) == a["png"] and digest(img) == a["sha"] and diff(img, crop["after"]) == a["map"],
          f"{at} embedded crop differs from its record or its recorded difference from after.tif")
        checked += len(c) == before
    return checked

def verify(root):
    root, c, raw, J, doc = Path(root), Check(), {}, None, None
    for n, rel in FILES.items():
        if c((root / rel).is_file() and not (root / rel).is_symlink(), f"{rel} is missing or not a regular file"):
            raw[n] = (root / rel).read_bytes()
    out = dict(ok=False, sha256={FILES[n]: sha(raw[n]) for n in ("zip343", "zip306") if n in raw}, views_checked=0)
    if not c:
        with c.section("JSON"):
            J = {n: loads(raw[n]) for n in FILES if n not in ("html", "template", "zip343", "zip306")}
        with c.section("index.html"):
            doc = payload(c, raw["html"], raw["template"])
    if J is not None and doc is not None:
        c(sha(raw["frozen"]) == FROZEN_SHA256, "frozen.json differs from the original preregistration")
        for i, key in enumerate(KEYS):
            with c.section(f"subject {key}"):
                out["views_checked"] += subject(c, key, raw, J, doc["subjects"][i])
        c(out["views_checked"] == sum(SITES.values()), f"{out['views_checked']} of {sum(SITES.values())} views verified")
    out.update(ok=not c, failure_count=len(c), failures=c[:40])
    return out

def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: python -I mesh/check_references.py REPO", file=sys.stderr)
        return 2
    print(json.dumps(out := verify(argv[0]), indent=1))
    return 0 if out["ok"] else 1

if __name__ == "__main__":
    sys.exit(main())
