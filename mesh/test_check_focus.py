"""Synthetic tests for check_focus.py. No torch, CT, network or real data.

    python -m unittest -v test_check_focus       (from mesh/)

audit.py and lock.py are imported from ../evidence/focus/protocol (the published protocol), never from an
installed module; test_local_protocol_modules asserts this.

A small public candidate is produced by the real producers at a 32 px view (focus_trial.summarize, compact
and save_png; focus_gallery.build; audit.score), so the checker is tested against their actual schemas.
Then single fields are altered and the checker must fail.
"""
import ast
import contextlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
PROTOCOL = HERE.parent / "evidence" / "focus" / "protocol"        # local audit.py and lock.py, never installed
sys.path[:0] = [str(HERE), str(PROTOCOL), str(HERE.parent)]
for _name in ("audit", "lock"):                                    # drop any copy imported from elsewhere
    _m = sys.modules.get(_name)
    if _m is not None and Path(getattr(_m, "__file__", "") or "").resolve().parent != PROTOCOL.resolve():
        del sys.modules[_name]
import audit  # noqa: E402
import check_focus as cf  # noqa: E402
import focus_gallery as fg  # noqa: E402
import focus_trial as ft  # noqa: E402

V, T, S, FULL_CALLS = 32, 16, 8, 10_000
HW = {"343": (160, 400), "306": (160, 320)}
SMALL = {"343": tuple((20 * j, 5 + j) for j in range(18)), "306": tuple((40 * j, 100 - 7 * j) for j in range(6))}
PATCHES = [(cf, "VIEW", V), (cf, "TILE", T), (cf, "STRIDE", S), (cf, "STARTS", SMALL), (ft, "VIEW", V),
           (fg, "VIEW", V), (fg, "STARTS", SMALL), (audit, "VIEW", V), (audit, "T", T)]
H64 = lambda s: ft.sha_bytes(s.encode())  # noqa: E731
CK, FREEZE = H64("checkpoint"), H64("freeze")
VERSIONS = dict(python="3.12.9", torch="2.15.0", numpy="2.5.4", zarr="3.4.2", pillow="13.0.0", macos="27.3",
                machine="arm64")
CODE = {"focus": H64("focus.py"), "focus_trial": H64("focus_trial.py"), "mesh_render.dylib": H64("dylib")}
SAVED, TMP, REPO = [], None, None


def pattern(seed, hw):
    yy, xx = np.mgrid[:hw[0], :hw[1]]
    return ((yy * (3 + seed % 5) + xx * (2 + seed % 3) + seed) % 256).astype(np.uint8)


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return ft.sha_bytes(data)


def subject(key, data, png, inputs):
    H, W = HW[key]
    deps = SimpleNamespace(tile=T, starts=lambda n: [*range(0, n - T, S), n - T])
    after, ct1 = pattern(int(key), (H, W)), pattern(int(key) + 17, (H, W))
    for tag, a in (("after", after), ("ct1", ct1)):
        buf = io.BytesIO()
        Image.fromarray(a).save(buf, format="TIFF")
        inputs[f"run/{key}.{tag}.tif"] = write(data / "run" / f"{key}.{tag}.tif", buf.getvalue())
    inputs[f"ct/{key}/.zarray"] = meta = write(data / "ct" / key / ".zarray", b'{"compressor":null}')
    n = len(SMALL[key])
    revised = [f"0/{i}/0" for i in range(n)] + [f"1/{i}/0" for i in range(10)]
    inputs[f"{key}-ct.json"] = write(data / f"{key}-ct.json", json.dumps(
        [dict(path=f"ct/{key}/{k}", bytes=128 ** 3, zero_fill=False, sha256="0" * 64) for k in revised]).encode())
    lru, seen, rows, fetched, reads = OrderedDict(), set(), [], [], []
    for i, (site, (x, y)) in enumerate([*zip(fg.SITES[key], SMALL[key]), (fg.SITES[key][0], SMALL[key][0])]):
        req = i < n
        tiles = ft.tiles_of(deps, x, y, V, V, H, W)
        missing = [t for t in tiles if tuple(t) not in lru]
        for t in tiles:
            lru[tuple(t)] = True
            lru.move_to_end(tuple(t))
        got = [f"0/{i}/0"] if req else []
        ref_w, ct_w = after[y:y + V, x:x + V], ct1[y:y + V, x:x + V]
        f = dict(tiles=len(tiles), calls=len(missing), counted_calls=len(missing), hits=len(tiles) - len(missing),
                 empty=0, fresh_empty_origins=[], keys=len(got), new_keys=len(set(got) - seen), fetches=len(got),
                 key_reads=len(got), keys_sha256=ft.keys_sha(got), plan_tiles=len(tiles), plan_keys=len(got),
                 plan_needed=len(got), nonzero=int(np.count_nonzero(ref_w)))
        seen |= set(got)
        row = dict(i=i, role="request" if req else "return", site=site, x=x, y=y, w=V, h=V, focus=f, tiles=tiles,
                   fetched=got, plan_keys=got, diff=dict(map=ft.diff(ref_w, ref_w), center=ft.diff(ct_w, ct_w)),
                   sha=dict(focus=ft.digest(ref_w), reference=ft.digest(ref_w), ct=ft.digest(ct_w),
                            reference_ct=ft.digest(ct_w)),
                   png={k: ft.save_png(png / f"{key}_{i:02d}_{k}.png", a)
                        for k, a in (("focus", ref_w), ("reference", ref_w), ("ct", ct_w))},
                   ok=dict.fromkeys(("tiles", "keys", "calls", "empty", "fresh_empty", "hits", "audit_center"), True))
        if req:
            crop = ref_w.copy()
            crop[0, :i + 1] ^= 0x10
            crop[1, 0] ^= 0x01
            row["ablation"] = dict(keys=1, keys_sha256=ft.keys_sha(got), center=ft.diff(ct_w, ct_w), tiles=9, calls=9,
                                   counted_calls=9, map=ft.diff(crop, ref_w), sha=ft.digest(crop),
                                   png=ft.save_png(png / f"{key}_{i:02d}_ablation.png", crop))
            row["ok"].update(ablation_center=True, ablation_counts=True)
        rows.append(row)
        fetched.append(set(got))
        reads.append(dict(x=x, y=y, w=V, h=V, ret=not req, tiles=tiles, hits=f["hits"], cold_keys=1,
                          needed_keys=len(got), needed_sha256=ft.sha_bytes("\n".join(got).encode())))
    keys = sorted(seen)
    rc = lambda inv: dict(ok=True, chunks=len(keys), raw_bytes=len(keys) * 128 ** 3, network_bytes=0,  # noqa: E731
                          metadata_sha256=meta, invocations=inv, key_reads=len(keys), keys=keys)
    receipts = dict(focus=rc(n), audit=rc(2 * n), ablation=rc(n))
    s = SimpleNamespace(H=H, W=W, full_calls=FULL_CALLS, full_blocks=len(revised), full_tiles=len(deps.starts(H))
                        * len(deps.starts(W)))
    agg, checks = ft.summarize(s, rows, fetched, receipts, True)
    assert all(checks.values()), checks
    head = dict(key=key, name=fg.NAMES[key], view=V, cache_tiles=512, device="mps", pixel_hw=[H, W],
                ct_shape=[256, 256, 256], inventory_blocks=len(revised), inventory_sha256=ft.keys_sha(revised),
                revised_blocks=len(revised), revised_keys=revised, receipts=receipts)
    rec = ft.compact(dict(head, rows=rows)).encode()
    rec_sha = write(png.parent / f"records_{key}.json", rec)
    rep = dict(key=key, name=fg.NAMES[key], freeze_sha256=FREEZE, checkpoint=CK, pixel_shape=[H, W],
               chunks=len(revised), tiffs={f"{key}.{t}.tif": inputs[f"run/{key}.{t}.tif"] for t in ("after", "ct1")},
               checksums=dict(full=dict(image=ft.digest(after))), full=dict(calls=FULL_CALLS))
    inputs[f"run/{key}.json"] = write(data / "run" / f"{key}.json", json.dumps(rep, indent=2).encode())
    fs = dict(pixel_hw=[H, W], after_decoded_sha256=ft.digest(after), ct1_decoded_sha256=ft.digest(ct1),
              inventory_keys=len(revised), inventory_sha256=ft.sha_bytes("\n".join(revised).encode()),
              revised_keys=len(revised), revised_sha256=ft.sha_bytes("\n".join(revised).encode()),
              centres_on_valid_cells=n, reads=reads, unique_pixels=1, changed_box_pixels=2, changed_box_covered=1,
              forecast=dict(full_calls=FULL_CALLS, revised_keys=len(revised)))
    return dict(agg, checks=checks, passed=True, records_sha256=rec_sha), fs


def build(base):
    """Trial output, freeze, audit and gallery -> the public candidate tree under base/repo."""
    data, results, repo = base / "data", base / "work" / "results", base / "repo"
    (results / "png").mkdir(parents=True)
    inputs = {"sources.json": write(data / "sources.json", b"[]")}
    verdict_subjects, fz_subjects = {}, {}
    for key in fg.KEYS:
        verdict_subjects[key], fz_subjects[key] = subject(key, data, results / "png", inputs)
    reports = {f"{k}.json": inputs[f"run/{k}.json"] for k in fg.KEYS}
    inputs["run/score.json"] = write(data / "run" / "score.json", json.dumps(
        dict(verdict="PASS", freeze_sha256=FREEZE, reports=reports), indent=2).encode())
    inputs.update(letters=H64("letters"), checkpoint=CK)
    fz = dict(protocol="PLAN.md", work={"letters343.json": H64("letters")},
              code={cf.code_name(m): h for m, h in CODE.items()}, checkpoint=dict(name="CHECKPOINT", sha256=CK),
              fixtures={f"DATA/{n}": h for n, h in inputs.items() if n not in ("letters", "checkpoint")},
              versions=VERSIONS, lru=512, view=V, subjects=fz_subjects)
    frozen = (json.dumps(fz, indent=1, sort_keys=True) + "\n").encode()
    verdict = dict(verdict="PASS", checks=dict(inputs_unchanged=True, code_unchanged=True), subjects=verdict_subjects,
                   inputs=inputs, code=CODE, versions={k: VERSIONS[k] for k in ("python", "numpy", "torch", "pillow")},
                   plan=dict(view=V, cache_tiles=512, device="mps", ge_levels=8, order=list(fg.KEYS)))
    write(results / "verdict.json", ft.compact(verdict).encode())
    res = dict(protocol="PLAN.md", verdict="STOP", frozen_sha256=ft.sha_bytes(frozen))
    res.update(audit.score(json.loads(frozen), data, results, "0"))
    assert res["verdict"] == "PASS", res["gates"]
    ids = {k: np.pad(np.ones((HW[k][0] // 20 - 2, HW[k][1] // 20 - 2), np.uint8), 1) for k in fg.KEYS}
    gallery = fg.build(SimpleNamespace(load_pair=lambda k, root: (None, (None, ids[k]))), data, results, base / "gal")
    for name, b in gallery.items():
        write(repo / "figures" / "focus" / name, b)
    write(repo / "mesh" / "focus.html", (HERE / "focus.html").read_bytes())
    write(repo / "evidence" / "focus" / "frozen.json", frozen)
    write(repo / "evidence" / "focus" / "verdict.json", (results / "verdict.json").read_bytes())
    write(repo / "evidence" / "focus" / "audit.json", (json.dumps(res, indent=1, sort_keys=True) + "\n").encode())
    for k in fg.KEYS:
        write(repo / "evidence" / "focus" / f"{k}.json", (results / f"records_{k}.json").read_bytes())
        write(repo / "evidence" / "mesh" / f"{k}.json", (data / "run" / f"{k}.json").read_bytes())
    write(repo / "evidence" / "mesh" / "score.json", (data / "run" / "score.json").read_bytes())
    return repo


def setUpModule():
    global TMP, REPO
    SAVED[:] = [(m, n, getattr(m, n)) for m, n, _ in PATCHES]
    for m, n, v in PATCHES:
        setattr(m, n, v)
    TMP = Path(tempfile.mkdtemp())
    REPO = build(TMP)


def tearDownModule():
    for m, n, v in SAVED:
        setattr(m, n, v)
    shutil.rmtree(TMP)


def tree(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def run(root):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = cf.main([str(root)])
    return code, json.loads(buf.getvalue())


class CheckFocusTest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.repo = self.dir / "repo"
        shutil.copytree(REPO, self.repo)

    def tearDown(self):
        shutil.rmtree(self.dir)

    def edit(self, rel, fn):
        p = self.repo / rel
        p.write_bytes(fn(p.read_bytes()))

    def failed(self, *needles):
        code, out = run(self.repo)
        self.assertEqual(code, 1)
        self.assertFalse(out["ok"])
        text = " | ".join(out["failures"])
        for s in needles:
            self.assertIn(s, text)
        return text

    # -------------------------------------------------------------- pass

    def test_pristine_passes_and_writes_nothing(self):
        before = tree(self.dir)
        code, out = run(self.repo)
        self.assertEqual(code, 0, out["failures"])
        self.assertEqual(tree(self.dir), before)
        a, b = out["subjects"]["343"], out["subjects"]["306"]
        self.assertEqual((a["requests"], b["requests"], a["embedded_pngs_decoded"]), (18, 6, 72))
        self.assertEqual(a["focus"]["pixels_differing_from_full"], 0)
        self.assertEqual(a["independent_crop"]["pixels_differing_from_full"], sum(i + 2 for i in range(18)))
        self.assertEqual(a["independent_crop"]["by_ge8"], sum(i + 1 for i in range(18)))
        self.assertEqual((a["returned"]["calls"], a["returned"]["ct_blocks"]), (0, 0))
        self.assertEqual(a["focus"]["unique_ct_blocks"], 18)
        self.assertTrue(all(a["rule_on_recorded_counts"].values()))
        self.assertIn("no inference", out["scope"])

    def test_imports_are_stdlib_numpy_pil(self):
        mods = set()
        for node in ast.walk(ast.parse((HERE / "check_focus.py").read_text())):
            if isinstance(node, ast.Import):
                mods |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                mods.add(node.module.split(".")[0])
        self.assertLessEqual(mods, {"base64", "contextlib", "hashlib", "io", "json", "re", "sys", "collections",
                                    "pathlib", "numpy", "PIL"})

    def test_local_protocol_modules(self):
        for m in (audit, sys.modules["lock"]):
            self.assertEqual(Path(m.__file__).resolve(), (PROTOCOL / f"{m.__name__}.py").resolve())
        for m in (cf, fg, ft):
            self.assertEqual(Path(m.__file__).resolve().parent, HERE)

    def test_credits_match_gallery(self):
        self.assertEqual(json.dumps(cf.CREDITS), json.dumps(fg.CREDITS))
        self.assertEqual(cf.SUMMARY_SCHEMA, json.loads((self.repo / "figures/focus/summary.json").read_bytes())["schema"])

    def test_usage(self):
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cf.main([]), 2)

    # -------------------------------------------------------------- alterations

    def test_missing_file(self):
        (self.repo / "evidence" / "focus" / "audit.json").unlink()
        self.failed("audit.json is missing")

    def test_summary_total(self):
        def f(d):
            d["subjects"][0]["totals"]["focus_calls"] += 1
            return d
        self.edit("figures/focus/summary.json", lambda b: cf.indented(f(json.loads(b)), False))
        self.failed("summary.json differs")

    def test_verdict_first_view(self):
        def f(d):
            d["subjects"]["343"]["first"]["calls"] += 1
            return d
        self.edit("evidence/focus/verdict.json", lambda b: cf.compact(f(json.loads(b))))
        self.failed("verdict.json 343 aggregates")

    def test_audit_total(self):
        def f(d):
            d["subjects"]["306"]["totals"]["unique_blocks"] -= 1
            return d
        self.edit("evidence/focus/audit.json", lambda b: cf.indented(f(json.loads(b)), True))
        self.failed("audit.json differs")

    def test_record_return_call(self):
        def f(d):
            d["rows"][-1]["focus"]["calls"] = d["rows"][-1]["focus"]["counted_calls"] = 1
            return d
        self.edit("evidence/focus/306.json", lambda b: cf.compact(f(json.loads(b))))
        self.failed("306.json SHA-256 differs", "return view is not free")

    def test_report_byte(self):
        self.edit("evidence/mesh/343.json", lambda b: b + b"\n")
        self.failed("evidence/mesh/343.json SHA-256")

    def test_template_changed(self):
        self.edit("mesh/focus.html", lambda b: b.replace(b"<title>", b"<title>x", 1))
        self.failed("outside the data payload")

    def test_embedded_focus_pixel(self):
        html = (self.repo / "figures/focus/index.html").read_bytes()
        tpl = (self.repo / "mesh/focus.html").read_bytes()
        pre, post = tpl.decode().split(cf.PLACEHOLDER)
        doc = json.loads(html.decode()[len(pre):-len(post)])
        v = doc["subjects"][1]["views"][2]
        a = cf.png(cf.uri_png(v["ink"])).copy()
        a[3, 3] ^= 1
        v["ink"] = fg.data_uri(fg.png_bytes(a))
        v["label"] = v["label"].replace("Site", "Letter")
        self.edit("figures/focus/index.html", lambda b: fg.build_html(tpl, doc))
        self.failed("embedded focus PNG differs", "Focus differs from the full reference in 1 px",
                    "view 3 differs", "say 'letter'")

    def test_overview_panel(self):
        ov = cf.png((self.repo / "figures/focus/overview.png").read_bytes()).copy()
        ov[:, cf.M + 2 * (V + cf.G) + 5] ^= 1              # one column inside every Focus panel
        new = fg.png_bytes(ov)
        self.edit("figures/focus/overview.png", lambda b: new)

        def f(d):                                           # keep the summary hash consistent
            d["files"]["overview_png_sha256"] = ft.sha_bytes(new)
            return d
        self.edit("figures/focus/summary.json", lambda b: cf.indented(f(json.loads(b)), False))
        text = self.failed("overview.png lacks the exact first-view panels of 343")
        self.assertNotIn("summary.json", text)

    # -------------------------------------------------------------- credits and attribution

    def summary(self, fn):
        self.edit("figures/focus/summary.json", lambda b: cf.indented(fn(json.loads(b)), False))

    def sync_summary(self, name, data):
        """Keep summary.json's file hash consistent so only the intended check can fail."""
        def f(d):
            d["files"][name] = ft.sha_bytes(data)
            return d
        self.summary(f)

    def html_doc(self):
        tpl = (self.repo / "mesh/focus.html").read_bytes()
        pre, post = tpl.decode().split(cf.PLACEHOLDER)
        html = (self.repo / "figures/focus/index.html").read_bytes().decode()
        return tpl, json.loads(html[len(pre):-len(post)])

    def put_html(self, tpl, doc):
        new = fg.build_html(tpl, doc)
        self.edit("figures/focus/index.html", lambda b: new)
        self.sync_summary("index_html_sha256", new)

    def test_html_credit_link_changed(self):
        tpl, doc = self.html_doc()
        doc["credits"]["sources"][3]["href"] = "https://huggingface.co/someone-else/reader-v3"
        self.put_html(tpl, doc)
        text = self.failed("index.html credits differ from the known attribution")
        self.assertNotIn("summary.json", text)

    def test_html_credits_removed(self):
        tpl, doc = self.html_doc()
        del doc["credits"]
        self.put_html(tpl, doc)
        self.failed("index.html payload keys", "index.html credits differ")

    def test_html_credits_reordered(self):
        tpl, doc = self.html_doc()
        doc["credits"] = dict(reversed(list(doc["credits"].items())))
        self.put_html(tpl, doc)
        self.failed("index.html credits differ")

    def test_html_extra_payload_link(self):
        tpl, doc = self.html_doc()
        doc["tracker"] = "https://example.invalid/pixel.png"
        self.put_html(tpl, doc)
        self.failed("index.html payload keys", "external resources outside the credits")

    def test_html_link_outside_credits(self):
        tpl, doc = self.html_doc()
        doc["subjects"][0]["views"][0]["label"] += " https://example.invalid"
        self.put_html(tpl, doc)
        self.failed("external resources outside the credits", "view 1 differs")

    def test_summary_credit_text_changed(self):
        def f(d):
            d["credits"]["endorsement"] = "The credited projects endorse these images."
            return d
        self.summary(f)
        self.failed("summary.json credits differ from the known attribution", "summary.json differs")

    def test_summary_credits_dropped_old_schema(self):
        def f(d):
            d["schema"] = "rapido-focus-gallery-summary/1"
            del d["credits"]
            return d
        self.summary(f)
        self.failed("summary.json schema is not", "summary.json credits differ")

    def test_summary_key_order(self):
        def f(d):
            credits = d.pop("credits")
            d["credits"] = credits
            return d
        self.summary(f)
        text = self.failed("summary.json key order differs")
        self.assertNotIn("summary.json differs", text)

    def test_summary_letter_outside_credits(self):
        def f(d):
            d["subjects"][1]["views"][0]["position"] = "letter 1"
            return d
        self.summary(f)
        self.failed("summary.json says 'letter' outside the credits", "summary.json differs")

    def test_summary_link_outside_credits(self):
        def f(d):
            d["note"] += " https://example.invalid"
            return d
        self.summary(f)
        self.failed("summary.json names external addresses outside the credits")

    def test_overview_credits_erased(self):
        ov = cf.png((self.repo / "figures/focus/overview.png").read_bytes()).copy()
        _, doc = self.html_doc()
        focus = cf.png(cf.uri_png(doc["subjects"][1]["views"][0]["ink"]))
        x = cf.M + 2 * (V + cf.G)
        y = next(y for y in range(ov.shape[0] - V + 1) if np.array_equal(ov[y:y + V, x:x + V], focus))
        ov[y + V:] = cf.BG                                  # everything below the last panel row
        new = fg.png_bytes(ov)
        self.edit("figures/focus/overview.png", lambda b: new)
        self.sync_summary("overview_png_sha256", new)
        text = self.failed("overview.png lacks the credit text rows")
        self.assertNotIn("first-view panels", text)
        self.assertNotIn("summary.json", text)


if __name__ == "__main__":
    unittest.main()
