"""CPU-only tests for focus_gallery.py on small synthetic trial outputs. No torch, CT, network or real data.

    python -m unittest test_focus_gallery        (or pytest test_focus_gallery.py)

The fixture is produced with focus_trial's own helpers (diff, digest, save_png, summarize, compact), so the
record and verdict schema is the trial's, at a 32 px view instead of 640 px to stay small. One test checks
the real frozen starts against letters343.json and the 306 box, independently of the patched constants.
"""
import base64
import contextlib
import io
import json
import math
import re
import shutil
import sys
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import focus_gallery as fg  # noqa: E402
import focus_trial as ft  # noqa: E402

REAL_VIEW, REAL_STARTS = fg.VIEW, dict(fg.STARTS)
V = 32
HW = {"343": (160, 400), "306": (160, 320)}
SMALL = {"343": tuple((20 * j, 5 + j) for j in range(18)), "306": tuple((40 * j, 100 - 7 * j) for j in range(6))}


def pattern(key, tag, hw):
    yy, xx = np.mgrid[:hw[0], :hw[1]]
    k = int(key) + (0 if tag == "after" else 17)
    return ((yy * (3 + k % 5) + xx * (2 + k % 3) + k) % 256).astype(np.uint8)


def ids_for(key):
    H, W = HW[key]
    ids = np.zeros((H // 20, W // 20), np.uint8)
    ids[1:-1, 1:-1] = 1
    return ids


class Fixture:
    def __init__(self, base):
        self.base, self.data, self.results, self.out = base, base / "data", base / "results", base / "out"
        (self.data / "run").mkdir(parents=True)
        (self.results / "png").mkdir(parents=True)
        (self.data / "sources.json").write_bytes(b"[]")
        inputs = {"sources.json": ft.sha_bytes(b"[]")}
        self.ref = {}
        for key in fg.KEYS:
            for tag in ("after", "ct1"):
                a = pattern(key, tag, HW[key])
                p = self.data / "run" / f"{key}.{tag}.tif"
                Image.fromarray(a).save(p, format="TIFF")
                inputs[f"run/{key}.{tag}.tif"] = ft.sha_file(p)
                self.ref[key, tag] = a
        subjects = {key: self.subject(key) for key in fg.KEYS}
        self.verdict = dict(verdict="PASS", checks=dict(inputs_unchanged=True, code_unchanged=True),
                            subjects=subjects, inputs=inputs, code={}, versions={},
                            plan=dict(view=V, cache_tiles=512, device="mps", ge_levels=8, order=list(fg.KEYS)))
        self.write_verdict()
        self.calls = []

    def subject(self, key):
        H, W = HW[key]
        ref, ct1, png = self.ref[key, "after"], self.ref[key, "ct1"], self.results / "png"
        views = list(zip(fg.SITES[key], SMALL[key]))
        rows, fetched = [], []
        for i, (site, (x, y), role) in enumerate([(s, p, "request") for s, p in views]
                                                 + [(*views[0], "return")]):
            req = role == "request"
            ref_w, ct_w = ref[y:y + V, x:x + V], ct1[y:y + V, x:x + V]
            got = [f"0/0/{i}"] if req else []
            n = len(got)
            f = dict(tiles=4, calls=2 * n, counted_calls=2 * n, hits=4 - 2 * n, empty=0, keys=n, new_keys=n,
                     fetches=n, key_reads=n, keys_sha256=ft.keys_sha(got), plan_tiles=4, plan_keys=1,
                     plan_needed=n, nonzero=int(np.count_nonzero(ref_w)))
            row = dict(i=i, role=role, site=site, x=x, y=y, w=V, h=V, focus=f,
                       diff=dict(map=ft.diff(ref_w, ref_w), center=ft.diff(ct_w, ct_w)),
                       sha=dict(focus=ft.digest(ref_w), reference=ft.digest(ref_w), ct=ft.digest(ct_w),
                                reference_ct=ft.digest(ct_w)),
                       png={k: ft.save_png(png / f"{key}_{i:02d}_{k}.png", a)
                            for k, a in (("focus", ref_w), ("reference", ref_w), ("ct", ct_w))},
                       ok={k: True for k in ("tiles", "keys", "calls", "empty", "hits", "audit_center")})
            if req:
                crop = ref_w.copy()
                crop[0, :i + 1] ^= 0x10          # i+1 pixels change by 16 levels
                crop[1, 0] ^= 0x01               # one more pixel changes by 1 level
                row["ablation"] = dict(keys=1, keys_sha256=ft.keys_sha(got), center=ft.diff(ct_w, ct_w), tiles=4,
                                       calls=4, counted_calls=4, map=ft.diff(crop, ref_w), sha=ft.digest(crop),
                                       png=ft.save_png(png / f"{key}_{i:02d}_ablation.png", crop))
                row["ok"].update(ablation_center=True, ablation_counts=True)
            rows.append(row)
            fetched.append(set(got))
        keys = sorted(set().union(*fetched))
        rc = dict(ok=True, chunks=len(keys), raw_bytes=len(keys) * 128 ** 3, network_bytes=0,
                  metadata_sha256="0" * 64, invocations=len(keys), key_reads=len(keys), keys=keys)
        receipts = dict(focus=rc, audit=rc, ablation=rc)
        s = SimpleNamespace(H=H, W=W, full_calls=10 ** 6, full_blocks=10 ** 6, full_tiles=10 ** 6)
        agg, checks = ft.summarize(s, rows, fetched, receipts, True)
        assert all(checks.values()), checks
        head = dict(key=key, name=fg.NAMES[key], view=V, cache_tiles=512, device="mps", pixel_hw=[H, W],
                    ct_shape=[1, 1, 1], inventory_blocks=len(keys), inventory_sha256=ft.keys_sha(keys),
                    receipts=receipts)
        data = ft.compact(dict(head, rows=rows)).encode()
        (self.results / f"records_{key}.json").write_bytes(data)
        return dict(agg, checks=checks, passed=True, records_sha256=ft.sha_bytes(data))

    def write_verdict(self):
        (self.results / "verdict.json").write_bytes(ft.compact(self.verdict).encode())

    def edit_records(self, key, mutate):
        p = self.results / f"records_{key}.json"
        rec = json.loads(p.read_bytes())
        mutate(rec)
        data = ft.compact(rec).encode()
        p.write_bytes(data)
        self.verdict["subjects"][key]["records_sha256"] = ft.sha_bytes(data)
        self.write_verdict()

    def load_pair(self, key, root):
        self.calls.append(key)
        assert Path(root) == self.data
        return (None, None), (None, ids_for(key))

    def run(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            code = fg.main(["--data", str(self.data), "--results", str(self.results), "--out", str(self.out)],
                           deps=SimpleNamespace(load_pair=self.load_pair))
        return code, err.getvalue()


def demo_of(html):
    head, rest = html.split("const DEMO=", 1)
    demo, end = json.JSONDecoder().raw_decode(rest)
    return demo, head + "const DEMO=" + fg.PLACEHOLDER + rest[end:]


def credit_hrefs():
    c = fg.CREDITS
    return ({s["href"] for s in c["sources"]} | {s["licence"] for s in c["sources"] if s["licence"]}
            | {c["licence"]["href"]})


def uri_bytes(uri):
    assert uri.startswith("data:image/png;base64,")
    return base64.b64decode(uri.split(",", 1)[1], validate=True)


class GalleryTest(unittest.TestCase):
    def setUp(self):
        self.saved = fg.VIEW, fg.STARTS, ft.VIEW
        fg.VIEW = ft.VIEW = V
        fg.STARTS = SMALL
        self.tmp = Path(tempfile.mkdtemp())
        self.fx = Fixture(self.tmp)

    def tearDown(self):
        fg.VIEW, fg.STARTS, ft.VIEW = self.saved
        shutil.rmtree(self.tmp)

    def refused(self, text):
        code, err = self.fx.run()
        self.assertEqual(code, 2, err)
        self.assertIn(text, err)
        self.assertFalse(self.fx.out.exists())
        return err

    # ---------------------------------------------------------------- happy path

    def test_gallery_contents(self):
        code, err = self.fx.run()
        self.assertEqual(code, 0, err)
        self.assertEqual(sorted(p.name for p in self.fx.out.iterdir()), sorted(fg.OUTPUTS))
        self.assertEqual(self.fx.calls, list(fg.KEYS))
        html = (self.fx.out / "index.html").read_text("utf-8")
        template = (HERE / "focus.html").read_text("utf-8")
        demo, restored = demo_of(html)
        self.assertEqual(restored, template)                       # template used verbatim
        self.assertNotIn("http:", html)
        self.assertNotIn("https:", restored)                       # the page code itself links nowhere
        self.assertEqual(set(re.findall(r"https:[^\"\\]*", html)), credit_hrefs())   # only the credit links
        self.assertEqual(demo["credits"], fg.CREDITS)
        self.assertNotIn(str(self.tmp), html)
        self.assertEqual([s["name"] for s in demo["subjects"]], ["PHerc0343", "PHerc0306B"])
        for s, key in zip(demo["subjects"], fg.KEYS):
            H, W = HW[key]
            self.assertEqual((s["h"], s["w"]), (H, W))
            thumb = np.array(Image.open(io.BytesIO(uri_bytes(s["thumb"]))))
            self.assertTrue(np.array_equal(thumb, (ids_for(key) > 0).astype(np.uint8) * 180))
            self.assertEqual(len(s["views"]), len(fg.SITES[key]))          # all sites, no return
            for j, v in enumerate(s["views"]):
                self.assertEqual((v["x"], v["y"], v["w"], v["h"]), (*SMALL[key][j], V, V))
                self.assertTrue(v["label"].startswith(f"Site {j + 1} · "))
                self.assertIn("raw frame", v["label"])
                self.assertNotIn("letter", v["label"].lower())
                self.assertNotIn(":", v["label"])
                png = self.fx.results / "png"
                for field, kind in (("ct", "ct"), ("ink", "focus"), ("ref", "reference"), ("crop", "ablation")):
                    self.assertEqual(uri_bytes(v[field]), (png / f"{key}_{j:02d}_{kind}.png").read_bytes())
                self.assertEqual((v["calls"], v["hits"], v["tiles"], v["chunks"]), (2, 2, 4, 1))
                self.assertEqual(v["totalChunks"], j + 1)
                self.assertEqual(v["mismatch"], 0)
                self.assertEqual(v["changed"], j + 2)

    def test_summary_and_overview(self):
        self.assertEqual(self.fx.run()[0], 0)
        raw = (self.fx.out / "summary.json").read_bytes()
        text = raw.decode()
        self.assertNotIn(str(self.tmp), text)
        doc = json.loads(raw)
        self.assertEqual(doc.pop("credits"), fg.CREDITS)          # credited repo names contain "letters"
        rest = json.dumps(doc)
        for word in ("time", "seconds", "duration", "user", "host", "path", "letter", "gate", "threshold"):
            self.assertNotIn(word, rest.lower())
        self.assertEqual(doc["files"]["index_html_sha256"], ft.sha_bytes((self.fx.out / "index.html").read_bytes()))
        self.assertEqual(doc["files"]["overview_png_sha256"], ft.sha_bytes((self.fx.out / "overview.png").read_bytes()))
        self.assertEqual(doc["files"]["template_sha256"], ft.sha_bytes((HERE / "focus.html").read_bytes()))
        self.assertEqual(doc["source"]["verdict_sha256"], ft.sha_bytes((self.fx.results / "verdict.json").read_bytes()))
        for s, key in zip(doc["subjects"], fg.KEYS):
            self.assertEqual(len(s["views"]), len(fg.SITES[key]))
            self.assertEqual([v["site"] for v in s["views"]], list(range(1, len(fg.SITES[key]) + 1)))
            last = s["views"][-1]
            self.assertEqual(last["focus"]["ct_blocks_cumulative"], len(fg.SITES[key]))
            self.assertEqual(last["independent_crop"]["pixels_differing_from_full"], len(fg.SITES[key]) + 1)
            self.assertEqual(last["independent_crop"]["pixels_differing_by_ge8"], len(fg.SITES[key]))
            self.assertEqual(s["totals"]["focus_calls"], 2 * len(fg.SITES[key]))
            self.assertEqual(s["records_sha256"], self.fx.verdict["subjects"][key]["records_sha256"])
        self.assertEqual(doc["subjects"][1]["views"][0]["position"], "repair box top row at x 1/6")
        with Image.open(self.fx.out / "overview.png") as im:
            self.assertEqual((im.format, im.mode), ("PNG", "L"))
            img = np.array(im)
        # The first-site Focus panel of 343 is pasted unchanged somewhere in the overview.
        x, y = SMALL["343"][0]
        first = self.fx.ref["343", "after"][y:y + V, x:x + V]
        hits = [(r, c) for r in range(img.shape[0] - V) for c in range(img.shape[1] - V)
                if img[r, c] == first[0, 0] and np.array_equal(img[r:r + V, c:c + V], first)]
        self.assertTrue(hits)

    def test_overview_credits_below_panels(self):
        """Both subjects' Focus panels stay intact and the credit rows are drawn below the last panel."""
        self.assertEqual(self.fx.run()[0], 0)
        with Image.open(self.fx.out / "overview.png") as im:
            img = np.array(im)
        bottom = 0
        for key in fg.KEYS:
            x, y = SMALL[key][0]
            panel = self.fx.ref[key, "after"][y:y + V, x:x + V]
            hits = [r for r in range(img.shape[0] - V) for c in range(img.shape[1] - V)
                    if img[r, c] == panel[0, 0] and np.array_equal(img[r:r + V, c:c + V], panel)]
            self.assertTrue(hits, key)
            bottom = max(bottom, max(hits) + V)
        below = img[bottom:]
        self.assertTrue((below == 236).any())                       # credit text is drawn in the foreground grey
        self.assertTrue((img[-20:] == 14).all())                    # bottom margin stays empty, nothing clipped

    def test_credit_text_is_plain(self):
        for para in fg.credit_text():
            para.encode("ascii")
            self.assertNotIn(";", para)
        text = " ".join(fg.credit_text())
        for name in ("Vesuvius Challenge", "Nieuwlaar/pherc343-first-letters",
                     "SirProdigle/pherc0306b-first-letters", "Reader V3", "CC BY-NC 4.0",
                     "creativecommons.org/licenses/by-nc/4.0"):
            self.assertIn(name, text)
        self.assertNotIn("PASS", text)

    def test_licence_scopes_do_not_overlap(self):
        cc, mit = fg.CREDITS["scope"][0], fg.CREDITS["scope"][1]
        self.assertTrue(cc.startswith("CC BY-NC 4.0 covers"))
        self.assertTrue(mit.startswith("MIT covers only the viewer code"))
        self.assertIn("does not cover the images", mit)
        for name in ("overview.png", "index.html", "summary.json"):
            self.assertIn(name, cc)

    def test_wrap_keeps_every_line_inside(self):
        self.assertEqual(fg.wrap("aa bb cc", 5, len), ["aa bb", "cc"])
        self.assertEqual(fg.wrap("x abcdefgh y", 5, len), ["x", "abcde", "fgh y"])
        text = " ".join(fg.credit_text())
        lines = fg.wrap(text, 40, len)
        self.assertTrue(all(len(ln) <= 40 for ln in lines))
        self.assertEqual("".join(lines).replace(" ", ""), text.replace(" ", ""))   # nothing lost
        with self.assertRaises(fg.Refused):
            fg.wrap("abc", 0, len)

    # ---------------------------------------------------------------- refusals

    def test_refuses_stop_verdict(self):
        self.fx.verdict["verdict"] = "STOP"
        self.fx.write_verdict()
        self.refused("only a completed PASS")

    def test_refuses_failed_subject_check(self):
        self.fx.verdict["subjects"]["306"]["checks"]["maps_exact"] = False
        self.fx.write_verdict()
        self.refused("subject 306 has a false check")

    def test_refuses_tampered_png(self):
        p = self.fx.results / "png" / "306_02_ablation.png"
        Image.fromarray(np.zeros((V, V), np.uint8)).save(p, format="PNG")
        self.refused("png/306_02_ablation.png SHA-256 differs")

    def test_refuses_extra_png(self):
        Image.fromarray(np.zeros((V, V), np.uint8)).save(self.fx.results / "png" / "extra.png")
        self.refused("extra ['extra.png']")

    def test_refuses_extra_result_file(self):
        (self.fx.results / "notes.txt").write_text("x")
        self.refused("RESULTS differs")

    def test_refuses_records_hash(self):
        p = self.fx.results / "records_343.json"
        p.write_bytes(p.read_bytes() + b" ")
        self.refused("records_343.json SHA-256 differs")

    def test_schema_mismatch_is_reported(self):
        self.fx.edit_records("343", lambda r: r["rows"][3]["focus"].pop("hits"))
        err = self.refused("SCHEMA MISMATCH")
        self.assertIn("records_343.json.rows[3].focus.hits is missing", err)

    def test_schema_type_mismatch(self):
        self.fx.edit_records("306", lambda r: r["rows"][1]["ablation"].__setitem__("calls", "4"))
        self.refused("records_306.json.rows[1].ablation.calls is str")

    def test_refuses_moved_window(self):
        def move(r):
            r["rows"][2]["x"] += 1
        self.fx.edit_records("343", move)
        self.refused("differs from PLAN")

    def test_refuses_site_order(self):
        def swap(r):
            r["rows"][0]["site"], r["rows"][1]["site"] = r["rows"][1]["site"], r["rows"][0]["site"]
        self.fx.edit_records("343", swap)
        self.refused("site differs from PLAN order")

    def test_refuses_wrong_changed_count(self):
        def bump(r):
            r["rows"][4]["ablation"]["map"]["pixels"] += 1
        self.fx.edit_records("343", bump)
        self.refused("ablation.map differs from the decoded crop")

    def test_refuses_ct_reference_change(self):
        p = self.fx.data / "run" / "343.ct1.tif"
        a = self.fx.ref["343", "ct1"].copy()
        a[SMALL["343"][5][1] + 3, SMALL["343"][5][0] + 3] ^= 1
        Image.fromarray(a).save(p, format="TIFF")
        self.fx.verdict["inputs"]["run/343.ct1.tif"] = ft.sha_file(p)
        self.fx.write_verdict()
        self.refused("sha.reference_ct differs from ct1.tif")     # rows 4 and 5 overlap the changed pixel

    def test_refuses_total_mismatch(self):
        self.fx.verdict["subjects"]["306"]["ablation"]["map_pixels"] += 1
        self.fx.write_verdict()
        self.refused("ablation.map_pixels differs")

    def test_refuses_ids_grid_mismatch(self):
        self.fx.load_pair = lambda key, root: ((None, None), (None, np.ones((3, 3), np.uint8)))
        self.refused("final mesh ids of 343")

    def test_refuses_existing_out(self):
        self.fx.out.mkdir()
        code, err = self.fx.run()
        self.assertEqual(code, 2)
        self.assertIn("--out must be a new directory", err)
        self.assertEqual(list(self.fx.out.iterdir()), [])

    def test_refuses_out_inside_results(self):
        self.fx.out = self.fx.results / "gallery"
        self.refused("--out must be outside")


class StaticTest(unittest.TestCase):
    def test_template_placeholder(self):
        text = (HERE / "focus.html").read_text("utf-8")
        self.assertEqual(text.count(fg.PLACEHOLDER), 1)

    def test_real_starts_match_plan_inputs(self):
        """Frozen starts equal floor(centre) - 320 from letters343.json and the 306 box (no clamping)."""
        self.assertEqual(REAL_VIEW, 640)
        letters = HERE / "letters343.json"
        if not letters.is_file():
            self.skipTest("letters343.json not next to the code")
        doc = json.loads(letters.read_bytes(), parse_float=Decimal)
        self.assertEqual([r["id"] for r in doc["letters"]], list(range(1, 19)))
        got = tuple((math.floor((Decimal(r["box"][0]) + Decimal(r["box"][2])) / 2) - 320,
                     math.floor((Decimal(r["box"][1]) + Decimal(r["box"][3])) / 2) - 320) for r in doc["letters"])
        self.assertEqual(got, REAL_STARTS["343"])
        y0, x0, y1, x1 = ft.BOX306
        box = tuple((math.floor(20 * (x0 + fx * (x1 - x0))) - 320, math.floor(20 * (y0 + fy * (y1 - y0))) - 320)
                    for _, fy, fxs in ft.ROWS306 for fx in fxs)
        self.assertEqual(box, REAL_STARTS["306"])
        sites = tuple(f"{name}:x={fx}" for name, _, fxs in ft.ROWS306 for fx in fxs)
        self.assertEqual(sites, fg.SITES["306"])


if __name__ == "__main__":
    unittest.main()
