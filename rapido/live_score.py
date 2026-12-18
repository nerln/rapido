# SPDX-License-Identifier: MIT
"""Verify both Rapido Live raw reports and score them once.

    python -m rapido.live_score OUTPUT_DIR [--protocol FILE]      (run from the repository root)

Read-only except OUTPUT_DIR/score.json, created exclusively. Any inconsistency raises before
scoring and nothing is written (fail closed). Requires exactly both scrolls in protocol order, their
shapes, the frozen recipe, the stamp/undo count sequence, matching code and protocol hashes, TIFF
files and every correctness flag recomputed from the raw fields.
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

from .infer import starts, sha256_file
from .live_bench import (FORMAT, PROTOCOL, PARENT, LIVE_PROTOCOL, RECIPE, REPORT_KEYS, CHECKS, HASHES,
                         baseline, bounds, grid, median, p95, names, compute_checks, code_hashes, decode_tiff, digest)

SCORE_FORMAT = "rapido.live_score/1"
MEDIAN_S, P95_S, BLEND_RATIO, MIN_CHANGED = 1.0, 2.0, 10.0, 24
HEX = re.compile(r"[0-9a-f]{64}\Z")
COUNTS = ("calls", "invalidated", "changed_pixels", "outside_pixels")
LIVE = (*HASHES, "cache_bytes", "history_bytes", "undo_depth")
STAMP_KEYS = {"index", "y", "x", "radius", "delta", "seconds", *COUNTS, "last_box", *LIVE, "reference"}
REF_KEYS = {*HASHES, "changed_pixels", "outside_pixels", "expected_calls"}
UNDO_KEYS = {"index", "restores_stamp", "seconds", *COUNTS, *LIVE}
INITIAL_KEYS = {*LIVE, "refresh_tiff", "refresh_tiff_sha256", "refresh_decoded_sha256", "reference"}
COLD_KEYS = {"verify_s", "read_s", "model_s", "warmup_s", "first_map_s", "entry_to_first_map_s"}
MEMORY_KEYS = {"peak_rss_before_checks", "peak_rss_after_checks", "initial_cache_bytes", "max_cache_bytes",
               "max_history_bytes"}


class Invalid(RuntimeError):
    """The record is incomplete or inconsistent; no score."""


def need(cond, msg):
    if not cond:
        raise Invalid(msg)


def reject_constant(c):
    raise Invalid(f"non-finite JSON constant {c}")


def is_int(v, lo=0):
    return type(v) is int and v >= lo


def is_sec(v):
    return type(v) in (int, float) and math.isfinite(v) and v > 0


def hexes(d, keys, where):
    for k in keys:
        need(isinstance(d.get(k), str) and HEX.match(d[k]), f"{where}: {k} is not a SHA-256")


def check_sites(sites, h, w, where):
    need(isinstance(sites, list) and len(sites) == RECIPE["rows"] * RECIPE["cols"], f"{where}: site count")
    by, bx = bounds(h, RECIPE["rows"]), bounds(w, RECIPE["cols"])
    gy, gx = set(grid(h)), set(grid(w))
    for k, s in enumerate(sites):
        r, c = divmod(k, RECIPE["cols"])
        need(set(s) == {"row", "col", "y", "x", "nonzero"} and s["row"] == r and s["col"] == c, f"{where}: site order")
        need(s["y"] in gy and s["x"] in gx and by[r] <= s["y"] < by[r + 1] and bx[c] <= s["x"] < bx[c + 1],
             f"{where}: site {k} off grid or outside its cell")
        need(is_int(s["nonzero"]) and s["nonzero"] <= (RECIPE["planes"][1] - RECIPE["planes"][0])
             * RECIPE["window"] ** 2, f"{where}: site {k} count")


def check_live(d, where, depth):
    hexes(d, HASHES, where)
    need(all(is_int(d[k]) for k in ("cache_bytes", "history_bytes")) and d["undo_depth"] == depth,
         f"{where}: bytes or undo depth")
    need(all(is_int(d[k]) for k in COUNTS) and d["outside_pixels"] <= d["changed_pixels"], f"{where}: counts")
    need(is_sec(d["seconds"]), f"{where}: seconds")


def check_report(rep, i, surf, expect, out):
    name, shape = surf["name"], surf["shape"]
    h, w = shape[1:]
    need(isinstance(rep, dict) and set(rep) == REPORT_KEYS, f"{name}: report keys")
    need(rep["format"] == FORMAT and rep["surface"] == name and rep["surface_index"] == i, f"{name}: identity")
    need(rep["shape"] == shape, f"{name}: shape")
    need(rep["recipe"] == RECIPE, f"{name}: recipe differs")
    need(rep["protocol"] == expect["protocol"], f"{name}: protocol hashes")
    need(rep["checkpoint_sha256"] == expect["checkpoint"], f"{name}: checkpoint")
    need(rep["code"] == expect["code"], f"{name}: code differs from disk")
    need(rep["input"].get("inventory_verified") is True and is_int(rep["input"].get("files"), 1), f"{name}: input")
    hexes(rep["input"], ("volume_sha256",), name)
    need(set(rep["cold"]) == COLD_KEYS and all(is_sec(v) for v in rep["cold"].values()), f"{name}: cold timing")

    ini = rep["initial"]
    need(set(ini) == INITIAL_KEYS and ini["refresh_tiff"] == f"{name}.0.update.tif", f"{name}: initial keys")
    need((rep["input"]["volume_sha256"], ini["refresh_tiff_sha256"]) == baseline(name),
         f"{name}: mismatched Refresh volume or TIFF")
    hexes(ini, (*HASHES, "refresh_tiff_sha256"), f"{name} initial")
    need(ini["undo_depth"] == 0 and ini["history_bytes"] == 0 and is_int(ini["cache_bytes"]), f"{name}: initial state")
    need(set(ini["reference"]) == {*HASHES, "expected_calls"} and is_int(ini["reference"]["expected_calls"]),
         f"{name}: initial reference")
    check_sites(rep["sites"], h, w, name)

    st, rr, dd, n = rep["stamps"], RECIPE["radii"], RECIPE["deltas"], RECIPE["stamps"]
    need(isinstance(st, list) and len(st) == n, f"{name}: stamp count")
    for k, s in enumerate(st):
        at = f"{name} stamp {k + 1}"
        need(isinstance(s, dict) and set(s) == STAMP_KEYS, f"{at}: keys")
        site = rep["sites"][k]
        need(s["index"] == k + 1 and (s["y"], s["x"]) == (site["y"], site["x"])
             and s["radius"] == rr[k % len(rr)] and s["delta"] == dd[k % len(dd)], f"{at}: sequence")
        check_live(s, at, min(k + 1, RECIPE["history"]))
        b = s["last_box"]
        need(isinstance(b, list) and len(b) == 4 and all(is_int(v) for v in b)
             and b[0] <= b[2] <= h and b[1] <= b[3] <= w, f"{at}: last_box")
        ref = s["reference"]
        need(set(ref) == REF_KEYS and all(is_int(ref[k2]) for k2 in ("changed_pixels", "outside_pixels", "expected_calls"))
             and ref["outside_pixels"] <= ref["changed_pixels"], f"{at}: reference")
        hexes(ref, HASHES, at)

    un = rep["undos"]
    need(isinstance(un, list) and len(un) == RECIPE["undos"], f"{name}: undo count")
    for j, u in enumerate(un):
        at = f"{name} undo {j + 1}"
        need(isinstance(u, dict) and set(u) == UNDO_KEYS and u["index"] == j + 1
             and u["restores_stamp"] == n - 1 - j, f"{at}: sequence")
        check_live(u, at, RECIPE["history"] - 1 - j)
    need(type(rep["undo_exhausted_raises"]) is bool, f"{name}: undo exhaustion flag")

    fb = rep["final_blend"]
    need(set(fb) == {"seconds", "tiles_total", "tiles_computed", "image_sha256"} and is_sec(fb["seconds"]),
         f"{name}: final blend")
    need(fb["tiles_total"] == len(starts(h)) * len(starts(w)) and is_int(fb["tiles_computed"])
         and fb["tiles_computed"] <= fb["tiles_total"], f"{name}: final blend tile counts")
    hexes(fb, ("image_sha256",), name)
    need(is_int(rep["full_resample_mismatched_voxels"]), f"{name}: resample count")
    need(set(rep["memory"]) == MEMORY_KEYS and all(is_int(v) for v in rep["memory"].values())
         and rep["memory"]["peak_rss_before_checks"] > 0
         and rep["memory"]["peak_rss_after_checks"] >= rep["memory"]["peak_rss_before_checks"], f"{name}: memory")

    files = names(name)
    tf = rep["tiffs"]
    need(isinstance(tf, dict) and set(tf) == {"initial", "last"}, f"{name}: tiffs")
    for k in ("initial", "last"):
        t, p = tf[k], out / files[k]
        need(set(t) == {"name", "sha256", "bytes", "decoded_sha256"} and t["name"] == files[k], f"{name}: {k} TIFF record")
        need(sha256_file(p) == t["sha256"] and p.stat().st_size == t["bytes"], f"{name}: {k} TIFF hash")
        img = decode_tiff(p)
        need(img.shape == (h, w) and img.dtype.str == "|u1", f"{name}: {k} TIFF shape")
        need(digest(img) == t["decoded_sha256"], f"{name}: {k} TIFF decoded hash")
        del img

    need(isinstance(rep["checks"], dict) and set(rep["checks"]) == set(CHECKS), f"{name}: check keys")
    need(rep["checks"] == compute_checks(rep), f"{name}: stored checks disagree with raw fields")


def surface_score(rep):
    st = rep["stamps"]
    sec = [s["seconds"] for s in st]
    med, q95 = median(sec), p95(sec)
    blend = rep["final_blend"]["seconds"]
    changed = sum(s["reference"]["changed_pixels"] > 0 for s in st)
    gates = dict(rep["checks"], changed_stamps_ge_24=changed >= MIN_CHANGED, median_le_1s=med <= MEDIAN_S,
                 p95_le_2s=q95 <= P95_S, uncached_blend_ge_10x_median=blend >= BLEND_RATIO * med)
    return dict(name=rep["surface"], shape=rep["shape"], median_s=med, p95_s=q95, uncached_blend_s=blend,
                blend_over_median=blend / med, stamps_changing_output=changed,
                cold_entry_to_first_map_s=rep["cold"]["entry_to_first_map_s"],
                live_calls=[s["calls"] for s in st], reference_expected_calls=[s["reference"]["expected_calls"] for s in st],
                steps_matching_calls=sum(s["calls"] == s["reference"]["expected_calls"] for s in st),
                undo_seconds=[u["seconds"] for u in rep["undos"]], memory=rep["memory"], gates=gates)


def score(out, live_protocol=LIVE_PROTOCOL):
    out = Path(out)
    spec = json.loads(PROTOCOL.read_text())
    need(sha256_file(PARENT) == spec["parent"], "parent protocol hash")
    surfaces = spec["surfaces"]
    need([s["name"] for s in surfaces] == ["PHerc0841-w00", "PHerc0814-212701"], "protocol surface order")
    expected = {f for s in surfaces for k, f in names(s["name"]).items() if k != "partial"}
    present = {p.name for p in out.iterdir() if not p.name.startswith(".")}
    need("score.json" not in present, "score.json already exists")
    need(present == expected, f"outputs differ: missing {sorted(expected - present)}, "
                              f"unexpected {sorted(present - expected)}")
    expect = dict(protocol=dict(live_sha256=sha256_file(live_protocol), refresh_sha256=sha256_file(PROTOCOL),
                                parent_sha256=spec["parent"]), checkpoint=spec["sha256"], code=code_hashes())
    reps, mt = [], []
    for i, surf in enumerate(surfaces):
        f = names(surf["name"])
        raw = (out / f["report"]).read_bytes()
        rep = json.loads(raw, parse_constant=reject_constant)
        check_report(rep, i, surf, expect, out)
        reps.append((rep, sha256_file(out / f["report"])))
        mt.append([(out / f[k]).stat().st_mtime_ns for k in ("initial", "last", "report")])
    need(reps[0][0]["versions"] == reps[1][0]["versions"], "environment differs between scrolls")
    need(all(m[0] <= m[1] <= m[2] for m in mt) and mt[0][2] <= mt[1][0], "files written out of protocol order")
    res = [surface_score(r) for r, _ in reps]
    verdict = "PASS" if all(all(s["gates"].values()) for s in res) else "STOP"
    return dict(format=SCORE_FORMAT, verdict=verdict,
                rule="PASS only if both surfaces satisfy every check and gate; a failed gate is STOP, no retuning.",
                protocol=expect["protocol"], checkpoint_sha256=expect["checkpoint"], code=expect["code"],
                reports={names(s["name"])["report"]: h for s, (_, h) in zip(surfaces, reps)},
                versions=reps[0][0]["versions"], surfaces=res)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m rapido.live_score", description=__doc__.split("\n")[0])
    ap.add_argument("output", type=Path)
    ap.add_argument("--protocol", type=Path, default=LIVE_PROTOCOL)
    a = ap.parse_args(argv)
    dest = a.output / "score.json"
    if dest.exists():
        ap.error("score.json already exists")
    try:
        report = score(a.output, a.protocol)
    except (Invalid, KeyError, TypeError, ValueError, OSError) as e:
        print(f"INVALID: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    with open(dest, "x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print("VERDICT", report["verdict"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
