"""Synthetic tests for check_references.py. No real data, network, torch or other repo code.

    python -I -m unittest discover -s mesh -p test_check_references.py      (from the repo root)

A tiny candidate (8 px views, 18 + 6 sites, small TIFFs) is written to a temporary directory in the schema of
focus_trial / focus_gallery / score_mesh, then single things are corrupted and the checker must fail.
"""
import ast
import base64
import contextlib
import io
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_references as cr  # noqa: E402

V = 8
HW = {"343": (40, 200), "306": (24, 80)}
STARTS = {"343": [(10 * j, j) for j in range(18)], "306": [(12 * j, 2 * j) for j in range(6)]}
TEMPLATE = "<!doctype html><title>t</title><script>const DATA=/*DATA*/null;</script>\n"


def enc(a, fmt, **kw):
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format=fmt, **kw)
    return buf.getvalue()


def pattern(seed, hw):
    yy, xx = np.mgrid[:hw[0], :hw[1]]
    return ((yy * (3 + seed % 5) + xx * (2 + seed % 3) + 7 * seed) % 256).astype(np.uint8)


def put(root, rel, data):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return cr.sha(data)


def zipped(entries):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in entries:
            z.writestr(name, data)
    return buf.getvalue()


def uri(b):
    return cr.URI + base64.b64encode(b).decode()


def forge_at(k, j, tag):
    """Alter one gallery crop; records are rebuilt from it, so only the full TIFFs can expose it."""
    def f(key, i, t, a):
        if (key, i, t) == (k, j, tag):
            a[1, 1] ^= 1
        return a
    return f


def build(root, forge=lambda key, i, t, a: a):
    fixtures, fsub, score, verdict, psubs = {}, {}, {}, {}, []
    for key in cr.KEYS:
        H, W = HW[key]
        full = {"after": pattern(int(key), (H, W)), "ct1": pattern(int(key) + 1, (H, W))}
        tif = {t: enc(full[t], "TIFF") for t in cr.TAGS}
        put(root, f"evidence/focus/references/{key}.zip", zipped([(f"{key}.{t}.tif", tif[t]) for t in cr.TAGS]))
        rows, reads, views, n = [], [], [], len(STARTS[key])
        for i in range(n + 1):
            x, y = STARTS[key][i % n]
            a = forge(key, i, "after", full["after"][y:y + V, x:x + V].copy())
            ct = forge(key, i, "ct1", full["ct1"][y:y + V, x:x + V].copy())
            pa, pc = enc(a, "PNG"), enc(ct, "PNG")
            row = dict(i=i, x=x, y=y, w=V, h=V, png=dict(focus=cr.sha(pa), reference=cr.sha(pa), ct=cr.sha(pc)),
                       sha=dict(focus=cr.digest(a), reference=cr.digest(a), ct=cr.digest(ct), reference_ct=cr.digest(ct)))
            reads.append(dict(x=x, y=y, w=V, h=V, ret=i == n))
            if i < n:
                crop = a.copy()
                crop[0, 0] ^= 9                       # an independent crop differs from the full map
                pk = enc(crop, "PNG")
                row["ablation"] = dict(png=cr.sha(pk), sha=cr.digest(crop), map=cr.diff(crop, a))
                views.append(dict(x=x, y=y, w=V, h=V, ref=uri(pa), ink=uri(pa), ct=uri(pc), crop=uri(pk)))
            rows.append(row)
        verdict[key] = dict(records_sha256=put(root, f"evidence/focus/{key}.json",
                                               json.dumps(dict(key=key, pixel_hw=[H, W], rows=rows)).encode()))
        names = {f"{key}.{t}.tif": cr.sha(tif[t]) for t in cr.TAGS}
        fixtures.update({f"DATA/run/{k}": v for k, v in names.items()})
        report = dict(key=key, name=cr.NAMES[key], pixel_shape=[H, W], tiffs=names,
                      checksums=dict(full=dict(image=cr.digest(full["after"]))))
        score[f"{key}.json"] = fixtures[f"DATA/run/{key}.json"] = put(root, f"evidence/mesh/{key}.json",
                                                                      json.dumps(report).encode())
        fsub[key] = dict(pixel_hw=[H, W], after_decoded_sha256=cr.digest(full["after"]), reads=reads,
                         ct1_decoded_sha256=cr.digest(full["ct1"]),
                         centres_xy=[[x + V // 2, y + V // 2] for x, y in STARTS[key]])
        psubs.append(dict(name=cr.NAMES[key], w=W, h=H, views=views))
    cr.FROZEN_SHA256 = put(root, "evidence/focus/frozen.json", json.dumps(dict(fixtures=fixtures, subjects=fsub)).encode())
    put(root, "evidence/focus/verdict.json", json.dumps(dict(subjects=verdict)).encode())
    put(root, "evidence/mesh/score.json", json.dumps(dict(reports=score)).encode())
    put(root, "mesh/focus.html", TEMPLATE.encode())
    data = json.dumps(dict(name="synthetic", subjects=psubs))
    put(root, "figures/focus/index.html", TEMPLATE.replace(cr.PLACEHOLDER, data).encode())
    return full


def edit(root, rel, fn):
    p = root / rel
    o = json.loads(p.read_bytes())
    fn(o)
    p.write_bytes(json.dumps(o).encode())


class CheckReferences(unittest.TestCase):
    def setUp(self):
        self._pin = cr.FROZEN_SHA256
        self._view, cr.VIEW = cr.VIEW, V
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        cr.FROZEN_SHA256 = self._pin
        cr.VIEW = self._view
        self._tmp.cleanup()

    def fails(self, *needles):
        out = cr.verify(self.root)
        self.assertFalse(out["ok"])
        text = "\n".join(out["failures"])
        for s in needles:
            self.assertIn(s, text)
        return out

    def test_clean_candidate_passes(self):
        build(self.root)
        out = cr.verify(self.root)
        self.assertEqual(out["failures"], [])
        self.assertTrue(out["ok"])
        self.assertEqual(out["views_checked"], 24)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cr.main([str(self.root)]), 0)
            self.assertEqual(cr.main([]), 2)

    def test_frozen_bytes_changed(self):
        build(self.root)
        p = self.root / cr.FILES["frozen"]
        p.write_bytes(p.read_bytes() + b" ")
        self.fails("frozen.json differs from the original preregistration")

    def test_missing_zip(self):
        build(self.root)
        (self.root / "evidence/focus/references/306.zip").unlink()
        self.fails("306.zip is missing")

    def test_extra_or_renamed_entry(self):
        full = build(self.root)
        tif = {t: enc(full[t], "TIFF") for t in cr.TAGS}
        zp = "evidence/focus/references/343.zip"
        put(self.root, zp, zipped([("343.after.tif", tif["after"]), ("343.ct1.tif", tif["ct1"]), ("x.txt", b"x")]))
        self.fails("343.zip holds")
        put(self.root, zp, zipped([("343/343.after.tif", tif["after"]), ("343.ct1.tif", tif["ct1"])]))
        self.fails("343.zip holds")

    def test_tiff_pixel_changed(self):
        full = build(self.root)
        after = full["after"].copy()
        after[1, 1] ^= 1
        put(self.root, "evidence/focus/references/306.zip",
            zipped([("306.after.tif", enc(after, "TIFF")), ("306.ct1.tif", enc(full["ct1"], "TIFF"))]))
        self.fails("306.after.tif bytes differ", "306.after.tif decoded digest differs")

    def test_tiff_reencoded_same_pixels_is_not_verbatim(self):
        full = build(self.root)
        put(self.root, "evidence/focus/references/306.zip",
            zipped([("306.after.tif", enc(full["after"], "TIFF", software="re-saved")),
                    ("306.ct1.tif", enc(full["ct1"], "TIFF"))]))
        out = self.fails("306.after.tif bytes differ")
        self.assertEqual(out["failure_count"], 1)

    def test_forged_reference_view(self):
        build(self.root, forge_at("343", 5, "after"))
        self.fails("343 row 5 map digests differ", "343 row 5 embedded ref differs from 343.after.tif in 1 px",
                   "343 row 5 embedded ink differs")

    def test_forged_ct_view(self):
        build(self.root, forge_at("306", 2, "ct1"))
        self.fails("306 row 2 CT digests differ", "306 row 2 embedded ct differs from 306.ct1.tif in 1 px")

    def test_coordinates_differ_from_frozen(self):
        build(self.root)
        edit(self.root, "evidence/focus/frozen.json", lambda o: o["subjects"]["343"]["reads"][3].update(x=31))
        self.fails("343 row 3 window differs")
        build(self.root)
        edit(self.root, "evidence/focus/frozen.json", lambda o: o["subjects"]["306"]["centres_xy"][1].__setitem__(0, 0))
        self.fails("306 row 1 centre differs")

    def test_shape_differs_from_frozen(self):
        build(self.root)
        edit(self.root, "evidence/focus/frozen.json", lambda o: o["subjects"]["306"].update(pixel_hw=[24, 100]))
        self.fails("306: identity or shape differs")

    def test_html_changed_outside_payload(self):
        build(self.root)
        p = self.root / "figures/focus/index.html"
        p.write_bytes(p.read_bytes().replace(b"<title>t", b"<title>u"))
        self.fails("outside the data payload")

    def test_checker_is_isolated(self):
        src = (HERE / "check_references.py").read_text()
        self.assertLessEqual(len(src.splitlines()), 170)
        tree = ast.parse(src)
        mods = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        mods |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        self.assertLessEqual(mods, {"base64", "contextlib", "hashlib", "io", "json", "sys", "zipfile", "pathlib",
                                    "numpy", "PIL"})
        attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        self.assertFalse(attrs & {"write", "write_bytes", "write_text", "extract", "extractall", "mkdir", "unlink"})


if __name__ == "__main__":
    unittest.main()
