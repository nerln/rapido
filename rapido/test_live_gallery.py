# SPDX-License-Identifier: MIT
"""Synthetic tests for the offline Rapido Live gallery (no real data, no network)."""
import base64
import contextlib
import hashlib
import io
import json
import re
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from . import live_gallery as lg
from .live_bench import names, digest
from .live_score import SCORE_FORMAT, Invalid

NAMES = ("PHerc0841-w00", "PHerc0814-212701")
SHAPE = [28, 420, 450]
URL = re.compile(r'src="data:image/png;base64,([A-Za-z0-9+/=]+)"')


def sha(b):
    return hashlib.sha256(b).hexdigest()


def tiff(path, img):
    Image.fromarray(img).save(path, "TIFF")
    with Image.open(path) as im:
        dec = np.array(im)
    return dict(name=path.name, sha256=sha(path.read_bytes()), bytes=path.stat().st_size,
                decoded_sha256=digest(dec))


def make_evidence(out, seed=0):
    rng = np.random.default_rng(seed)
    reports, surfaces, images = {}, [], {}
    for i, name in enumerate(NAMES):
        f = names(name)
        h, w = SHAPE[1:]
        ini = rng.integers(0, 256, (h, w), dtype=np.uint8)
        last = ini.copy()
        last[200:260, 210:280] ^= 7
        sites = [dict(row=k // 6, col=k % 6, y=192 + (k % 5) * 7, x=192 + (k % 6) * 11, nonzero=1) for k in range(30)]
        stamps = [dict(index=k + 1, y=s["y"], x=s["x"], radius=(24, 48, 96)[k % 3], delta=(2, -3, -1, 3, -2)[k % 5],
                       seconds=0.01 * (k + 1), calls=k % 4, changed_pixels=100 + k, outside_pixels=k,
                       image_sha256=digest(ini) if k < 29 else digest(last)) for k, s in enumerate(sites)]
        rep = dict(surface=name, shape=SHAPE, sites=sites, stamps=stamps,
                   initial=dict(image_sha256=digest(ini)),
                   tiffs=dict(initial=tiff(out / f["initial"], ini), last=tiff(out / f["last"], last)))
        raw = json.dumps(rep).encode()
        (out / f["report"]).write_bytes(raw)
        reports[f["report"]] = sha(raw)
        surfaces.append(dict(name=name, median_s=(0.15 + 0.16)/2, p95_s=0.29))
        images[name] = (ini, last, stamps)
    score = dict(format=SCORE_FORMAT, verdict="PASS", reports=reports, surfaces=surfaces)
    (out / "score.json").write_text(json.dumps(score))
    return images


def rehash(out, name):
    """Re-pin a modified report in score.json (simulates a consistent but wrong record)."""
    p = out / "score.json"
    sc = json.loads(p.read_text())
    r = names(name)["report"]
    sc["reports"][r] = sha((out / r).read_bytes())
    p.write_text(json.dumps(sc))


def decode(b64):
    return np.array(Image.open(io.BytesIO(base64.b64decode(b64))))


class TestGallery(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.out, self.gal = root / "out", root / "gallery"
        self.out.mkdir()
        self.images = make_evidence(self.out)

    def tearDown(self):
        self.tmp.cleanup()

    def html(self):
        lg.write(self.out, self.gal)
        return (self.gal / "index.html").read_text(encoding="utf-8")

    def assert_invalid(self):
        with self.assertRaises(Invalid):
            lg.write(self.out, self.gal)
        self.assertFalse((self.gal / "index.html").exists())

    def test_exact_crops_mask_and_order(self):
        text = self.html()
        urls = URL.findall(text)
        self.assertEqual(len(urls), 2 * 30 * 3)
        for i, name in enumerate(NAMES):
            ini, last, stamps = self.images[name]
            for k in (0, 17, 29):
                y, x = stamps[k]["y"], stamps[k]["x"]
                a, b, m = (decode(u) for u in urls[(i * 30 + k) * 3:(i * 30 + k) * 3 + 3])
                np.testing.assert_array_equal(a, ini[y - 192:y + 192, x - 192:x + 192])
                np.testing.assert_array_equal(b, last[y - 192:y + 192, x - 192:x + 192])
                np.testing.assert_array_equal(m.astype(bool), a != b)
                self.assertTrue((a != b).any())
        ids = re.findall(r'<section class="site" id="surface-(\d)-site-(\d\d)"', text)
        self.assertEqual(ids, [(str(i), f"{k:02d}") for i in range(2) for k in range(1, 31)])
        self.assertIn('id="surface-1-site-07-h"><span class="no">Site 07 / 30</span>(y, x) = (199, 192)', text)
        self.assertIn("<dt>Δ depth</dt><dd>-1 layer</dd>", text)
        self.assertIn('r="96"', text)

    def test_offline_rights_and_no_paths(self):
        text = self.html()
        self.assertNotIn(self.tmp.name, text)
        self.assertNotIn("<script", text)
        ids = re.findall(r' id="([^"]+)"', text)
        self.assertEqual(len(ids),len(set(ids)))
        self.assertIn("default-src 'none'; img-src data:", text)
        self.assertEqual(sorted(set(re.findall(r'(?:src|href)="(https?:[^"]+)"', text))),
                         sorted([lg.LICENCE, lg.SOURCE, lg.READER]))
        self.assertNotRegex(text, r'src="(?!data:)')
        for s in ("BEFORE ANY edit vs AFTER ALL 30 edits", "one edit at that site only", "CC BY-NC 4.0",
                  "Vesuvius Challenge – CT Scans of Herculaneum Papyri", "Limitations", 'id="gold"'):
            self.assertIn(s, text)

    def test_deterministic(self):
        self.assertEqual(lg.build(self.out), lg.build(self.out))

    def test_report_hash_differs_from_score(self):
        p = self.out / names(NAMES[1])["report"]
        p.write_bytes(p.read_bytes() + b" ")
        self.assert_invalid()

    def test_tiff_file_hash(self):
        p = self.out / names(NAMES[0])["last"]
        with Image.open(p) as im:
            img = np.array(im)
        img[0, 0] ^= 1
        Image.fromarray(img).save(p, "TIFF")
        self.assert_invalid()

    def test_decoded_hash_must_match_report_images(self):
        p = self.out / names(NAMES[0])["report"]
        rep = json.loads(p.read_text())
        rep["stamps"][-1]["image_sha256"] = rep["initial"]["image_sha256"]
        p.write_text(json.dumps(rep))
        rehash(self.out, NAMES[0])
        self.assert_invalid()

    def test_missing_evidence(self):
        for f in ("score.json", names(NAMES[1])["initial"], names(NAMES[0])["report"]):
            with self.subTest(f):
                tmp = Path(self.tmp.name) / f"c-{f}"
                tmp.mkdir()
                make_evidence(tmp)
                (tmp / f).unlink()
                with self.assertRaises(Invalid):
                    lg.build(tmp)

    def test_cli_refuses_overwrite_without_paths(self):
        self.assertEqual(lg.main([str(self.out), str(self.gal)]), 0)
        before = (self.gal / "index.html").read_bytes()
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(lg.main([str(self.out), str(self.gal)]), 2)
        self.assertNotIn(self.tmp.name, err.getvalue())
        self.assertEqual((self.gal / "index.html").read_bytes(), before)

    def test_reject_bad_score_or_nested_gallery(self):
        with self.assertRaises(Invalid):
            lg.write(self.out, self.out / "nested")
        with self.assertRaises(Invalid):
            lg.write(self.out, self.gal, "0"*64)
        p = self.out / "score.json"
        rep = json.loads(p.read_bytes())
        rep["surfaces"][0]["median_s"] = 0.001
        p.write_text(json.dumps(rep))
        self.assert_invalid()

    def test_gallery_cannot_be_output_dir(self):
        with self.assertRaises(Invalid):
            lg.write(self.out, self.out)
        self.assertFalse((self.out / "index.html").exists())


if __name__ == "__main__":
    unittest.main()
