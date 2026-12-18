# SPDX-License-Identifier: MIT
"""Synthetic CPU tests for the Rapido Live reference, metrics and scoring gates."""
import copy
import hashlib
import json
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from . import live_bench as lb
from . import live_score as ls
from .infer import blend, starts, Z0, Z1

NAMES = ("PHerc0841-w00", "PHerc0814-212701")
SHAPE = [28, 1100, 1300]


def fake_forward(calls=None):
    def forward(x):
        if calls is not None:
            calls.append(1)
        return torch.sigmoid(x[0, 0].mean(0, keepdim=True) * 0.7 + x[0, 0, 3:4] * 0.1)
    return forward


class TestReference(unittest.TestCase):
    def test_sample_matches_exact_fractions(self):
        rng = np.random.default_rng(1)
        raw = rng.integers(0, 256, (28, 5, 7), dtype=np.uint8)
        off = np.array([[-80, -79, -17, -16, -9, -8, -1], [0, 1, 7, 8, 9, 15, 16],
                        [17, 33, 79, 80, -48, 48, 24]] * 2, np.int16)[:5]
        got = lb.ref_sample(raw, off)
        for k, z in enumerate(range(Z0, Z1)):
            for y in range(5):
                for x in range(7):
                    pos = Fraction(16 * z + int(off[y, x]), 16)
                    lo = pos.numerator // pos.denominator
                    f = pos - lo
                    b = raw[min(lo + 1, 27), y, x]
                    v = (1 - f) * int(raw[lo, y, x]) + f * int(b)
                    self.assertEqual(got[k, y, x], int(v + Fraction(1, 2)), (z, y, x))  # half up

    def test_sample_region_and_range(self):
        rng = np.random.default_rng(2)
        raw = rng.integers(0, 256, (28, 9, 9), dtype=np.uint8)
        off = rng.integers(-80, 81, (9, 9)).astype(np.int16)
        np.testing.assert_array_equal(lb.ref_sample(raw, off[2:6, 3:8], 2, 3), lb.ref_sample(raw, off)[:, 2:6, 3:8])
        np.testing.assert_array_equal(lb.ref_sample(raw, np.zeros((9, 9), np.int16)), raw[Z0:Z1])
        for bad in (97, -97):
            with self.assertRaises(ValueError):
                lb.ref_sample(raw, np.full((2, 2), bad, np.int16))

    def test_stamp_formula_clamp_and_edges(self):
        off = np.zeros((50, 60), np.int16)
        box, prev = lb.ref_stamp(off, 2, 57, 10, 3)
        self.assertEqual(box, (0, 47, 13, 60))
        self.assertFalse(prev.any())
        for y in range(50):
            for x in range(60):
                d2 = (y - 2) ** 2 + (x - 57) ** 2
                want = round(16 * 3 * max(0.0, 1 - d2 / 100) ** 2)  # Python round: half to even
                self.assertEqual(off[y, x], want)
        self.assertEqual(off[2, 57], 48)
        lb.ref_stamp(off, 2, 57, 10, 3)
        self.assertEqual(off[2, 57], 80)  # clamped total
        lb.ref_stamp(off, 2, 57, 10, -5)
        lb.ref_stamp(off, 2, 57, 10, -5)
        self.assertEqual(off[2, 57], -80)

    def test_memo_reference_equals_blend_with_empty_tiles(self):
        raw = np.random.default_rng(3).integers(1, 256, (28, 400, 800), dtype=np.uint8)
        raw[:, :, 380:] = 0
        raw[23:, :, 380:] = 200  # outside planes 6..22: empty until a positive shift reaches it
        calls = []
        ref = lb.Reference(raw, fake_forward(calls), "cpu")
        with ThreadPoolExecutor(1) as pool:
            first = ref.refresh()
            self.assertEqual(first, 4)  # rows y=0,16; x=0 and x=192 nonempty; x=384, x=416 empty
            img = ref.image()
            np.testing.assert_array_equal(img, blend(ref.slab, fake_forward(), pool, "cpu")[0])
            self.assertEqual(ref.refresh(), 0)
            box, offmask, fresh = ref.stamp(200, 600, 96, 5)
            self.assertEqual(fresh, 6)  # x=192 changes, x=384 and x=416 become nonempty, both rows
            self.assertTrue(offmask.any())
            new = ref.image()
            np.testing.assert_array_equal(new, blend(ref.slab, fake_forward(), pool, "cpu")[0])
            n, outside = lb.changes(img, new, box, offmask)
            self.assertEqual(n, int((img != new).sum()))
            self.assertEqual(outside, int(((img != new) & ~np.pad(offmask, ((box[0], 400 - box[2]),
                                                                         (box[1], 800 - box[3])))).sum()))
            self.assertEqual(ref.resample_mismatches(), 0)
            np.testing.assert_array_equal(ref.slab, lb.ref_sample(raw, ref.off))
            box, _, fresh = ref.stamp(100, 100, 24, -2)
            np.testing.assert_array_equal(ref.image(), blend(ref.slab, fake_forward(), pool, "cpu")[0])
            self.assertEqual(fresh, 2)  # only the x=0 tiles overlap
            _, _, count = ref.stamp(100, 100, 24, 1, cached=False)
            self.assertEqual(count, 2)
            self.assertEqual(len(calls), 12)  # No cached inference on the final edit.
            ref.slab[0, 0, 0] ^= 1
            self.assertEqual(ref.resample_mismatches(), 1)
        self.assertEqual(len(calls), 4 + 6 + 2)


class TestWorkload(unittest.TestCase):
    def test_sites_blob_ties_and_ignored_planes(self):
        raw = np.zeros(SHAPE, np.uint8)
        raw[0] = 255  # planes outside 6..22 never count
        sites = lb.choose_sites(raw)
        self.assertEqual(len(sites), 30)
        self.assertEqual((sites[0]["y"], sites[0]["x"], sites[0]["nonzero"]), (192, 192, 0))
        self.assertEqual([(s["row"], s["col"]) for s in sites], [(r, c) for r in range(5) for c in range(6)])
        raw[6:23, 500:520, 690:710] = 1
        s = lb.choose_sites(raw)[2 * 6 + 3]
        self.assertEqual((s["y"], s["x"], s["nonzero"]), (512, 704, 17 * 400))
        raw[:] = 0
        raw[6:23, 540:548, 700:708] = 9  # equal counts at y=512 and y=576: nearer centre (576) wins
        s = lb.choose_sites(raw)[2 * 6 + 3]
        self.assertEqual((s["y"], s["x"], s["nonzero"]), (576, 704, 17 * 32))
        with self.assertRaises(ValueError):
            lb.choose_sites(np.zeros((28, 400, 1300), np.uint8))

    def test_plan_and_metrics(self):
        plan = lb.stamp_plan([dict(y=i, x=i) for i in range(30)])
        self.assertEqual([p["radius"] for p in plan[:4]], [24, 48, 96, 24])
        self.assertEqual([p["delta"] for p in plan[:6]], [2, -3, -1, 3, -2, 2])
        vals = [float(v) for v in range(30, 0, -1)]
        self.assertEqual(lb.p95(vals), 29.0)
        self.assertEqual(lb.median(vals), 15.5)
        self.assertEqual(lb.grid(1100), list(range(192, 908, 64)))


def h(s):
    return hashlib.sha256(s.encode()).hexdigest()


def make_report(i, name, out, expect, rng):
    hh, ww = SHAPE[1:]
    init, last = (rng.integers(0, 256, (hh, ww), dtype=np.uint8) for _ in range(2))
    files = lb.names(name)
    tiffs = dict(initial=lb.save_tiff(out / files["initial"], init), last=lb.save_tiff(out / files["last"], last))
    st0 = dict(image_sha256=lb.digest(init), slab_sha256=h(name + "slab0"), offsets_sha256=h(name + "off0"))
    sites = lb.choose_sites(np.zeros(SHAPE, np.uint8))
    stamps = []
    for p in lb.stamp_plan(sites):
        k = p["index"]
        s = dict(image_sha256=lb.digest(last) if k == 30 else h(f"{name}img{k}"),
                 slab_sha256=h(f"{name}slab{k}"), offsets_sha256=h(f"{name}off{k}"))
        stamps.append(dict(p, seconds=0.1, calls=4, invalidated=6, changed_pixels=100 + k, outside_pixels=k % 2,
                           last_box=[10, 20, 400, 500], **s, cache_bytes=1000, history_bytes=10 * min(k, 3),
                           undo_depth=min(k, 3),
                           reference=dict(s, changed_pixels=100 + k, outside_pixels=k % 2, expected_calls=4)))
    undos = []
    for j in range(3):
        r = 29 - j
        src = stamps[r]["reference"]
        undos.append(dict(index=j + 1, restores_stamp=r, seconds=0.01, calls=0, invalidated=0,
                          changed_pixels=src["changed_pixels"], outside_pixels=src["outside_pixels"],
                          **{k: stamps[r - 1][k] for k in lb.HASHES}, cache_bytes=1000, history_bytes=10 * (2 - j),
                          undo_depth=2 - j))
    rep = dict(format=lb.FORMAT, surface=name, surface_index=i, shape=SHAPE, protocol=expect["protocol"],
               checkpoint_sha256=expect["checkpoint"], code=expect["code"], versions=dict(python="3"),
               recipe=lb.RECIPE, input=dict(inventory_verified=True, files=5, volume_sha256=h("vol")),
               cold=dict(verify_s=1.0, read_s=1.0, model_s=1.0, warmup_s=1.0, first_map_s=1.0,
                         entry_to_first_map_s=6.0),
               initial=dict(st0, cache_bytes=900, history_bytes=0, undo_depth=0, refresh_tiff=f"{name}.0.update.tif",
                            refresh_tiff_sha256=h("t"), refresh_decoded_sha256=st0["image_sha256"],
                            reference=dict(st0, expected_calls=20)),
               sites=sites, stamps=stamps, undos=undos, undo_exhausted_raises=True,
               final_blend=dict(seconds=5.0, tiles_total=len(starts(hh)) * len(starts(ww)), tiles_computed=10,
                                image_sha256=lb.digest(last)),
               full_resample_mismatched_voxels=0, tiffs=tiffs,
               memory=dict(peak_rss_before_checks=10, peak_rss_after_checks=11, initial_cache_bytes=900,
                           max_cache_bytes=1000, max_history_bytes=30))
    rep["checks"] = lb.compute_checks(rep)
    return rep


class TestScore(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        (root / "parent.json").write_text("{}")
        (root / "live.md").write_text("live protocol")
        spec = dict(parent=lb.sha256_file(root / "parent.json"), sha256=h("ck"),
                    surfaces=[dict(name=n, shape=SHAPE) for n in NAMES])
        (root / "refresh.json").write_text(json.dumps(spec))
        self.out = root / "out"
        self.out.mkdir()
        self.live = root / "live.md"
        code = {n + ".py": h(n) for n in lb.CODE}
        self.patches = [mock.patch.object(ls, "baseline", lambda name: (h("vol"),h("t"))),
                        mock.patch.object(ls, "PROTOCOL", root / "refresh.json"),
                        mock.patch.object(ls, "PARENT", root / "parent.json"),
                        mock.patch.object(ls, "code_hashes", lambda: code)]
        for p in self.patches:
            p.start()
        self.expect = dict(protocol=dict(live_sha256=lb.sha256_file(self.live),
                                         refresh_sha256=lb.sha256_file(root / "refresh.json"),
                                         parent_sha256=spec["parent"]), checkpoint=spec["sha256"], code=code)
        rng = np.random.default_rng(0)
        self.reps = []
        for i, n in enumerate(NAMES):
            rep = make_report(i, n, self.out, self.expect, rng)
            self.reps.append(rep)
            self.write(i)

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def write(self, i, rep=None):
        f = lb.names(NAMES[i])
        p = self.out / f["report"]
        p.unlink(missing_ok=True)
        p.write_text(json.dumps(rep or self.reps[i]))
        for j, k in enumerate(("initial", "last", "report")):  # fixed protocol-order modification times
            t = 1_700_000_000_000_000_000 + (10 * i + j) * 1_000_000_000
            os.utime(self.out / f[k], ns=(t, t))

    def edit(self, i, fn, recheck=False):
        rep = copy.deepcopy(self.reps[i])
        fn(rep)
        if recheck:
            rep["checks"] = lb.compute_checks(rep)
        self.write(i, rep)
        return rep

    def score(self):
        return ls.score(self.out, self.live)

    def test_pass_and_single_exclusive_score(self):
        r = self.score()
        self.assertEqual(r["verdict"], "PASS")
        self.assertTrue(all(all(s["gates"].values()) for s in r["surfaces"]))
        self.assertEqual(r["surfaces"][0]["median_s"], 0.1)
        self.assertEqual(ls.main([str(self.out), "--protocol", str(self.live)]), 0)
        self.assertTrue((self.out / "score.json").exists())
        with self.assertRaises(SystemExit):
            ls.main([str(self.out), "--protocol", str(self.live)])

    def test_timing_gates_stop(self):
        def slow(rep):
            for s in rep["stamps"][:16]:
                s["seconds"] = 1.5
        self.edit(1, slow)
        g = self.score()["surfaces"][1]["gates"]
        self.assertFalse(g["median_le_1s"])
        self.assertTrue(g["p95_le_2s"])
        self.edit(1, lambda rep: [rep["stamps"][k].update(seconds=2.5) for k in (0, 1)])
        r = self.score()
        self.assertFalse(r["surfaces"][1]["gates"]["p95_le_2s"] or r["verdict"] == "PASS")
        self.edit(1, lambda rep: rep["final_blend"].update(seconds=0.5))
        r = self.score()
        self.assertFalse(r["surfaces"][1]["gates"]["uncached_blend_ge_10x_median"])
        self.assertEqual(r["verdict"], "STOP")

    def test_too_few_changing_stamps_stop(self):
        def flat(rep):
            for s in rep["stamps"][:7]:
                s["changed_pixels"] = s["outside_pixels"] = 0
                s["reference"].update(changed_pixels=0, outside_pixels=0)
        self.edit(0, flat, recheck=True)
        r = self.score()
        self.assertEqual(r["surfaces"][0]["stamps_changing_output"], 23)
        self.assertEqual(r["verdict"], "STOP")

    def test_failed_checks_stop_and_tampered_flags_invalid(self):
        bad = lambda rep: rep["stamps"][5].update(outside_pixels=rep["stamps"][5]["outside_pixels"] + 1)
        self.edit(0, bad)
        with self.assertRaises(ls.Invalid):
            self.score()
        self.edit(0, bad, recheck=True)
        r = self.score()
        self.assertFalse(r["surfaces"][0]["gates"]["updates_agree"])
        self.assertEqual(r["verdict"], "STOP")
        for fn in (lambda rep: rep["stamps"][-1].update(calls=0),
                   lambda rep: rep["undos"][1].update(calls=1),
                   lambda rep: rep.update(undo_exhausted_raises=False),
                   lambda rep: rep["initial"].update(refresh_decoded_sha256=h("other")),
                   lambda rep: rep.update(full_resample_mismatched_voxels=3),
                   lambda rep: rep["final_blend"].update(image_sha256=h("other"))):
            self.edit(0, fn, recheck=True)
            self.assertEqual(self.score()["verdict"], "STOP")

    def test_structure_fails_closed(self):
        for fn in (lambda rep: rep["stamps"][3].update(delta=1),
                   lambda rep: rep["stamps"].pop(),
                   lambda rep: rep["undos"][0].update(restores_stamp=28),
                   lambda rep: rep.update(shape=[28, 1100, 1301]),
                   lambda rep: rep["recipe"].update(history=4),
                   lambda rep: rep.update(score=1),
                   lambda rep: rep["sites"][0].update(y=193),
                   lambda rep: rep["code"].update({"live.py": h("x")}),
                   lambda rep: rep.update(surface_index=1),
                   lambda rep: rep["input"].update(volume_sha256=h("bad")),
                   lambda rep: rep["initial"].update(refresh_tiff_sha256=h("bad")),
                   lambda rep: rep["tiffs"]["last"].update(sha256=h("x"))):
            self.edit(0, fn, recheck=False)
            with self.assertRaises((ls.Invalid, KeyError, TypeError)):
                self.score()
        self.write(0)
        (self.out / f"{NAMES[0]}.partial.json").write_text("{}")
        with self.assertRaises(ls.Invalid):
            self.score()
        (self.out / f"{NAMES[0]}.partial.json").unlink()
        (self.out / lb.names(NAMES[1])["last"]).unlink()
        with self.assertRaises(ls.Invalid):
            self.score()
        self.assertEqual(ls.main([str(self.out), "--protocol", str(self.live)]), 2)
        self.assertFalse((self.out / "score.json").exists())


if __name__ == "__main__":
    unittest.main()
