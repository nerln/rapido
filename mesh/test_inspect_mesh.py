"""Synthetic tests for inspect_mesh.py (no real data needed).

Run:  python -m unittest test_inspect_mesh -v      (from this directory)
"""
from __future__ import annotations

from pathlib import Path
import base64
import hashlib
import io
import json
import os
import re
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import inspect_mesh as im  # noqa: E402

H, W = 700, 1300
NAMES = {"306": "PHerc0306B", "343": "PHerc0343"}


def save_tif(path, arr):
    a = np.ascontiguousarray(arr, dtype=np.uint8)
    Image.frombytes("L", (a.shape[1], a.shape[0]), a.tobytes()).save(path, format="TIFF")


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def synth_arrays(seed):
    rng = np.random.default_rng(seed)
    before = rng.integers(0, 256, (H, W), dtype=np.uint8)
    after = before.copy()
    inp = np.zeros((H, W), np.uint8)
    inp[100:140, 600:700] = 255
    inp[600:610, 1200:1250] = 255
    after[110:130, 620:680] ^= 0x10      # output change inside input change
    after[5:8, 5:9] ^= 0x01              # output change outside input change
    ct0 = rng.integers(0, 256, (H, W), dtype=np.uint8)
    ct1 = ct0.copy()
    ct1[inp > 0] ^= 0x03
    return {"before": before, "after": after, "ct0": ct0, "ct1": ct1, "input": inp}


FREEZE = "ab" * 32


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).data).hexdigest()


def make_dataset(root, verdict="PASS", mutate=None, mutate_record=None, failed=None, mutate_score=None):
    """failed maps a report key to gate names recorded as false in score.json."""
    reports, speedup, gates = {}, {}, {}
    for i, key in enumerate(("306", "343")):
        arrs = synth_arrays(i)
        if mutate:
            mutate(key, arrs)
        tiffs = {}
        for kind, a in arrs.items():
            p = os.path.join(root, f"{key}.{kind}.tif")
            save_tif(p, a)
            tiffs[f"{key}.{kind}.tif"] = sha(p)
        b, a, inp = arrs["before"], arrs["after"], arrs["input"] > 0
        ne = b != a
        rec = {
            "key": key, "name": NAMES[key], "freeze_sha256": FREEZE, "order": list(im.RUN_ORDER[key]),
            "pixel_shape": list(b.shape), "tiffs": tiffs,
            "initial": {"render_s": 30.0, "ink_s": 50.0, "total_s": 80.0, "calls": 40, "total": 50, "invalidated": 0},
            "update": {"render_s": 1.25, "ink_s": 11.25, "total_s": 12.5, "calls": 3, "total": 50, "invalidated": 4,
                       "peak_rss": 123456},
            "full": {"render_s": 30.0, "ink_s": 50.0, "total_s": 80.0, "calls": 40, "total": 50},
            "checksums": {"initial": {"slab": "1" * 64, "image": digest(b)},
                          "update": {"slab": "2" * 64, "image": digest(a)},
                          "full": {"slab": "2" * 64, "image": digest(a)}},
            "expected": {"initial": 40, "full": 40, "update": 3, "invalidated": 4, "total": 50},
            "rss_before_checks": 2_000_000_000, "rss_process_peak": 3_000_000_000,
            "diff": {"input_pixels": int(inp.sum()), "changed_pixels": int(ne.sum()),
                     "outside_pixels": int((ne & ~inp).sum()), "slab_mismatch": 0, "map_mismatch": 0,
                     "dirty_tiles": 3},
            "extra": {"note": "<b>escaped</b>"},
        }
        if mutate_record:
            mutate_record(key, rec)
        raw = json.dumps(rec, indent=1).encode()
        with open(os.path.join(root, f"{key}.json"), "wb") as f:
            f.write(raw)
        reports[f"{key}.json"] = hashlib.sha256(raw).hexdigest()
        speedup[key] = 80.0 / 12.5
        gates[key] = {g: g not in (failed or {}).get(key, ()) for g in im.GATE_LABELS}
    score = {"verdict": verdict, "freeze_sha256": FREEZE, "reports": reports, "speedup": speedup, "gates": gates}
    if mutate_score:
        mutate_score(score)
    with open(os.path.join(root, "score.json"), "w") as f:
        json.dump(score, f)


class Base(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.root = self._td.name
        self.data = os.path.join(self.root, "data")
        self.dest = os.path.join(self.root, "dest")
        os.mkdir(self.data)

    def tearDown(self):
        self._td.cleanup()

    def assertFails(self, pattern, **kw):
        with self.assertRaisesRegex(im.InspectError, pattern):
            im.build(self.data, self.dest, **kw)
        self.assertFalse(os.path.exists(os.path.join(self.dest, "index.html")))
        if os.path.isdir(self.dest):
            self.assertEqual([n for n in os.listdir(self.dest) if n.endswith(".partial")], [])


class TestEndToEnd(Base):
    def test_builds_self_contained_page(self):
        make_dataset(self.data)
        out = im.build(self.data, self.dest)
        self.assertEqual(out, os.path.join(self.dest, "index.html"))
        page = Path(out).read_text(encoding="utf-8")
        for s in ("PHerc0306B", "PHerc0343", "PASS", "https://scrollprize.org/data#how-to-cite",
                  "CC BY-NC 4.0", "Reader V3", "SirProdigle/pherc0306b-first-letters",
                  "Nieuwlaar/pherc343-first-letters", "Vesuvius Challenge – CT Scans of Herculaneum Papyri",
                  'id="s306-r1"', 'id="s306-r2"', 'id="s343-r1"', 'href="#s306-r1"', "Key timings",
                  "4,500", "1,212", "dirty_tiles", "peak_rss"):
            self.assertIn(s, page, s)
        # No external resources: every src is a data URL; no stylesheet links, imports or remote url().
        for src in re.findall(r'\ssrc="([^"]*)"', page):
            self.assertTrue(src.startswith("data:image/png;base64,"), src[:40])
        self.assertNotRegex(page, r"<script[^>]*\ssrc=|<link[^>]*stylesheet|@import|url\(\s*['\"]?http|<iframe")
        self.assertIn("default-src 'none'", page)
        # Untrusted strings are escaped; no "new ink" language.
        self.assertIn("&lt;b&gt;escaped&lt;/b&gt;", page)
        self.assertNotRegex(page.lower(), r"new ink|newly revealed|reveals ink")
        # Run order and ratio.
        self.assertIn("6.400×", page)
        self.assertIn("No gate failed", page)
        self.assertIn("vs UPDATE", page)
        self.assertIn("vs FULL", page)
        self.assertIn("Update equals full", page)
        self.assertIn("https://huggingface.co/domenicor046/reader-v3", page)
        # Scrolling follows the real toolbar height. No fixed scroll margin.
        self.assertIn("scrollPaddingTop", page)
        self.assertNotIn("scroll-margin-top", page)
        # Masks are not lazy-loaded, so toggling shows them at once.
        self.assertNotRegex(page, r'class="m[io]"[^>]*loading=')
        i306 = page.index("Key timings")
        tbl = page[i306:page.index("</table>", i306)]
        self.assertLess(tbl.index("Incremental update"), tbl.index("Full revised run"))
        part343 = tbl[tbl.index("PHerc0343"):]
        self.assertLess(part343.index("Full revised run"), part343.index("Incremental update"))
        self.assertEqual([n for n in os.listdir(self.dest)], ["index.html"])

    def test_deterministic_output(self):
        make_dataset(self.data)
        a = Path(im.build(self.data, self.dest)).read_bytes()
        b = Path(im.build(self.data, os.path.join(self.root, "dest2"))).read_bytes()
        self.assertEqual(hashlib.sha256(a).hexdigest(), hashlib.sha256(b).hexdigest())

    def test_stop_verdict_displayed_verbatim(self):
        make_dataset(self.data, verdict="STOP")
        page = Path(im.build(self.data, self.dest)).read_text(encoding="utf-8")
        self.assertIn('class="verdict v-stop">STOP<', page)
        self.assertNotIn(">PASS<", page)

    def test_stop_with_map_mismatch_is_published(self):
        def mr(k, r):
            if k == "306":
                r["diff"].update(map_mismatch=7, changed_pixels=999, outside_pixels=5)
        make_dataset(self.data, verdict="STOP", mutate_record=mr, failed={"306": ["exact_map"]})
        page = Path(im.build(self.data, self.dest)).read_text(encoding="utf-8")
        self.assertIn("Failed gates", page)
        self.assertIn("<li>PHerc0306B · Update map equals full map <code>exact_map</code></li>", page)
        self.assertIn("Update differs from full at 7 px", page)
        self.assertIn("not comparable", page)
        self.assertIn("999", page)
        self.assertIn("1,212", page)

    def test_failed_speed_gate_shown(self):
        make_dataset(self.data, verdict="STOP", failed={"343": ["at_least_2x"]})
        page = Path(im.build(self.data, self.dest)).read_text(encoding="utf-8")
        self.assertIn("2× gate failed", page)
        self.assertIn("2× gate passed", page)

    def test_selection_cap(self):
        make_dataset(self.data)
        page = Path(im.build(self.data, self.dest, max_detail=1)).read_text(encoding="utf-8")
        self.assertIn('id="s306-r1"', page)
        self.assertNotIn('id="s306-r2"', page)
        self.assertIn("content-blind systematic rule", page)

    def test_main_exit_codes(self):
        make_dataset(self.data)
        self.assertEqual(im.main([self.data, self.dest]), 0)
        self.assertEqual(im.main([self.data, self.dest]), 2)


class TestNoOverwrite(Base):
    def test_refuses_existing_index(self):
        make_dataset(self.data)
        os.mkdir(self.dest)
        p = os.path.join(self.dest, "index.html")
        with open(p, "w") as f:
            f.write("keep")
        with self.assertRaisesRegex(im.InspectError, "overwrite"):
            im.build(self.data, self.dest)
        self.assertEqual(Path(p).read_text(), "keep")

    def test_second_run_refused_and_unchanged(self):
        make_dataset(self.data)
        p = im.build(self.data, self.dest)
        before = Path(p).read_bytes()
        with self.assertRaisesRegex(im.InspectError, "overwrite"):
            im.build(self.data, self.dest)
        self.assertEqual(Path(p).read_bytes(), before)

    def test_dest_is_file(self):
        make_dataset(self.data)
        with open(self.dest, "w") as f:
            f.write("x")
        with self.assertRaisesRegex(im.InspectError, "not a directory"):
            im.build(self.data, self.dest)


class TestVerification(Base):
    def test_report_hash_mismatch(self):
        make_dataset(self.data)
        with open(os.path.join(self.data, "343.json"), "ab") as f:
            f.write(b" ")
        self.assertFails("343.json: SHA-256")

    def test_tiff_hash_mismatch(self):
        make_dataset(self.data)
        a = synth_arrays(0)["ct1"]
        a[0, 0] ^= 1
        save_tif(os.path.join(self.data, "306.ct1.tif"), a)
        self.assertFails("306.ct1.tif: SHA-256")

    def test_count_mismatch(self):
        make_dataset(self.data, mutate_record=lambda k, r: r["diff"].__setitem__("outside_pixels", 13) if k == "343" else None)
        self.assertFails("diff.outside_pixels")

    def test_changed_count_mismatch(self):
        make_dataset(self.data, mutate_record=lambda k, r: r["diff"].__setitem__("changed_pixels", 0) if k == "306" else None)
        self.assertFails("diff.changed_pixels")

    def test_nonbinary_input(self):
        def m(key, arrs):
            if key == "306":
                arrs["input"][0, 0] = 128
        make_dataset(self.data, mutate=m, mutate_record=lambda k, r: None)
        self.assertFails("not binary")

    def test_size_mismatch(self):
        def m(key, arrs):
            if key == "343":
                arrs["ct0"] = arrs["ct0"][:, :-1]
        make_dataset(self.data, mutate=m)
        self.assertFails("differs")

    def test_wrong_mode(self):
        make_dataset(self.data)
        p = os.path.join(self.data, "306.before.tif")
        Image.new("RGB", (W, H)).save(p, format="TIFF")
        # re-hash so only the mode check can fail
        rec = json.loads((Path(self.data) / "306.json").read_bytes())
        rec["tiffs"]["306.before.tif"] = sha(p)
        raw = json.dumps(rec).encode()
        (Path(self.data) / "306.json").write_bytes(raw)
        score = json.loads((Path(self.data) / "score.json").read_bytes())
        score["reports"]["306.json"] = hashlib.sha256(raw).hexdigest()
        (Path(self.data) / "score.json").write_text(json.dumps(score))
        self.assertFails("mode L")

    def test_bool_calls_rejected(self):
        make_dataset(self.data, mutate_record=lambda k, r: r["update"].__setitem__("calls", True))
        self.assertFails("calls")

    def test_bad_verdict(self):
        make_dataset(self.data, verdict="MAYBE")
        self.assertFails("verdict")

    def test_wrong_key(self):
        make_dataset(self.data, mutate_record=lambda k, r: r.__setitem__("key", "999") if k == "306" else None)
        self.assertFails("key must be")

    def test_missing_tiff_entry(self):
        make_dataset(self.data, mutate_record=lambda k, r: r["tiffs"].pop(f"{k}.ct0.tif"))
        self.assertFails("tiffs")

    def test_freeze_mismatch(self):
        make_dataset(self.data, mutate_record=lambda k, r: r.__setitem__("freeze_sha256", "cd" * 32) if k == "343" else None)
        self.assertFails("343.json: freeze_sha256 differs")

    def test_order_mismatch(self):
        make_dataset(self.data, mutate_record=lambda k, r: r.__setitem__("order", ["full", "update"]) if k == "306" else None)
        self.assertFails("306.json: order must be")

    def test_speedup_mismatch(self):
        make_dataset(self.data, mutate_score=lambda s: s["speedup"].__setitem__("306", 6.5))
        self.assertFails("306.json: full/update ratio")

    def test_name_must_be_exact(self):
        make_dataset(self.data, mutate_record=lambda k, r: r.__setitem__("name", "PHerc306B") if k == "306" else None)
        self.assertFails("name must be")

    def test_pixel_shape_mismatch(self):
        make_dataset(self.data, mutate_record=lambda k, r: r.__setitem__("pixel_shape", [H, W + 1]) if k == "343" else None)
        self.assertFails("differs from pixel_shape")

    def test_swapped_maps_rejected(self):
        def m(key, arrs):
            if key == "306":
                arrs["before"], arrs["after"] = arrs["after"], arrs["before"]

        def mr(key, r):
            if key == "306":
                c = r["checksums"]
                c["initial"]["image"], c["update"]["image"] = c["update"]["image"], c["initial"]["image"]
        make_dataset(self.data, mutate=m, mutate_record=mr)
        self.assertFails("306.before.tif: decoded pixels do not match checksums.initial.image")

    def test_missing_expected(self):
        make_dataset(self.data, mutate_record=lambda k, r: r.pop("expected"))
        self.assertFails("expected")

    def test_missing_gates(self):
        make_dataset(self.data, mutate_score=lambda s: s.pop("gates"))
        self.assertFails("gates")

    def test_duplicate_json_key(self):
        with self.assertRaisesRegex(im.InspectError, "duplicate"):
            im.parse_json(b'{"a":1,"a":2}', "x")

    def test_nan_rejected(self):
        with self.assertRaisesRegex(im.InspectError, "non-finite"):
            im.parse_json(b'{"a":NaN}', "x")


def packed(mask):
    return np.packbits(mask.astype(bool), axis=1)


class TestUnits(unittest.TestCase):
    def test_grid_skips_only_empty_cells(self):
        h, w = 1200, 1600
        inp = np.zeros((h, w), bool)
        inp[0:10, 0:10] = True
        inp[1100:1110, 1500:1510] = True
        chg = np.zeros((h, w), bool)
        chg[1150, 1530] = True        # output change outside input, same cell (cells end at column 1535)
        chg[1150, 1550] = True        # output-only change beyond the input box, gets its own cell
        bb, grid, tiles = im.grid_tiles(packed(inp), packed(chg), h, w, 512)
        self.assertEqual(bb, (0, 0, 1151, 1551))
        self.assertEqual(grid, (3, 4))
        got = [(t.index, t.row, t.col, t.y, t.x, t.h, t.w, t.input_px, t.output_px, t.outside_px) for t in tiles]
        self.assertEqual(got, [(1, 0, 0, 0, 0, 512, 512, 100, 0, 0),
                               (2, 2, 2, 1024, 1024, 176, 512, 100, 1, 1),
                               (3, 2, 3, 1024, 1536, 176, 64, 0, 1, 1)])
        self.assertEqual(sum(t.output_px for t in tiles), int(chg.sum()))

    def test_grid_anchor_and_clipping(self):
        h, w = 600, 700
        inp = np.zeros((h, w), bool)
        inp[50, 100] = True
        inp[599, 699] = True
        _, grid, tiles = im.grid_tiles(packed(inp), packed(np.zeros_like(inp)), h, w, 512)
        self.assertEqual(grid, (2, 2))
        self.assertEqual([(t.y, t.x, t.h, t.w) for t in tiles], [(50, 100, 512, 512), (562, 612, 38, 88)])
        total = sum(t.input_px for t in tiles)
        self.assertEqual(total, 2)

    def test_grid_empty(self):
        z = np.zeros((10, 10), bool)
        self.assertEqual(im.grid_tiles(packed(z), packed(z), 10, 10, 512), (None, (0, 0), []))

    def test_grid_matches_bruteforce(self):
        rng = np.random.default_rng(5)
        h, w = 1100, 1700
        inp = rng.random((h, w)) < 0.00005
        chg = rng.random((h, w)) < 0.0001
        bb, _, tiles = im.grid_tiles(packed(inp), packed(chg), h, w, 512)
        ys, xs = np.nonzero(inp | chg)
        self.assertEqual(bb, (ys.min(), xs.min(), ys.max() + 1, xs.max() + 1))
        self.assertEqual(sum(t.output_px for t in tiles), int(chg.sum()))
        for t in tiles:
            sl = (slice(t.y, t.y + t.h), slice(t.x, t.x + t.w))
            self.assertEqual(t.input_px, int(inp[sl].sum()))
            self.assertEqual(t.output_px, int(chg[sl].sum()))
            self.assertEqual(t.outside_px, int((chg[sl] & ~inp[sl]).sum()))
        self.assertEqual(sum(t.input_px for t in tiles), int(inp.sum()))
        order = [(t.y, t.x) for t in tiles]
        self.assertEqual(order, sorted(order))

    def test_systematic_selection(self):
        self.assertEqual(im.systematic_selection(10, 4), [0, 3, 6, 9])
        self.assertEqual(im.systematic_selection(3, 24), [0, 1, 2])
        self.assertEqual(im.systematic_selection(5, 1), [0])
        for n in range(1, 60):
            for m in range(2, 30):
                s = im.systematic_selection(n, m)
                self.assertEqual(len(s), min(n, m))
                self.assertEqual(len(set(s)), len(s))
                self.assertEqual(s, sorted(s))
                self.assertEqual(s[0], 0)
                self.assertEqual(s[-1], n - 1)

    def test_pool_any(self):
        m = np.zeros((7, 11), bool)
        m[0, 0] = m[6, 10] = m[3, 5] = True
        p = im.pool_any(packed(m), 7, 11, 3)
        exp = np.zeros((3, 4), bool)
        exp[0, 0] = exp[2, 3] = exp[1, 1] = True
        np.testing.assert_array_equal(p, exp)

    def test_analyse_counts_and_banding(self):
        rng = np.random.default_rng(1)
        b = rng.integers(0, 256, (37, 29), dtype=np.uint8)
        a = b.copy()
        a[rng.random(b.shape) < 0.2] ^= 7
        inp = np.where(rng.random(b.shape) < 0.3, 255, 0).astype(np.uint8)
        pk, n = im.analyse_input(inp, band=5)
        self.assertEqual(n, int((inp > 0).sum()))
        np.testing.assert_array_equal(np.unpackbits(pk, axis=1, count=29).astype(bool), inp > 0)
        chg, st = im.analyse_maps(b, a, pk, band=4)
        ne = a != b
        self.assertEqual(st["changed"], int(ne.sum()))
        self.assertEqual(st["up"], int((a > b).sum()))
        self.assertEqual(st["down"], int((a < b).sum()))
        self.assertEqual(st["outside"], int((ne & (inp == 0)).sum()))
        np.testing.assert_array_equal(im.unpack_region(chg, 29, 3, 4, 10, 9), ne[3:13, 4:13])

    def test_mask_png_exact_roundtrip(self):
        rng = np.random.default_rng(2)
        m = rng.random((50, 37)) < 0.3
        url = im.mask_png(m, im.GOLD)
        self.assertTrue(url.startswith("data:image/png;base64,"))
        img = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGBA")
        rgba = np.asarray(img)
        np.testing.assert_array_equal(rgba[..., 3] > 0, m)
        self.assertTrue((rgba[m][:, :3] == np.array(im.GOLD)).all())

    def test_gray_png_lossless(self):
        a = np.random.default_rng(3).integers(0, 256, (31, 17), dtype=np.uint8)
        url = im.gray_png(a)
        back = np.asarray(Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))))
        np.testing.assert_array_equal(back, a)

    def test_fmt_ratio_rounds_down(self):
        self.assertEqual(im.fmt_ratio(1.9996), "1.999×")
        self.assertEqual(im.fmt_ratio(6.4), "6.400×")
        self.assertEqual(im.fmt_ratio(2.3), "2.300×")

    def test_overview_factor(self):
        self.assertEqual(im.overview_factor(100, 200, 1600), 1)
        self.assertEqual(im.overview_factor(1000, 3201, 1600), 3)


if __name__ == "__main__":
    unittest.main()
