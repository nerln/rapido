"""Score the 12 saved Rapido maps once, as specified in protocol-rapido.json.

    python -m rapido.score MAPS MANIFESTS OUT.json [--villa VILLADIR] [--protocol FILE]

MAPS holds {name}.{round}.{mode}.tif plus .tif.json (infer receipt) and .wall.json (benchmark).
MANIFESTS/{name}.json needs "reference_sha256" = SHA-256 of the file bytes of VILLADIR/{name}.tif,
which is the exact Villa crop of the protocol ROI. Invalid inputs raise ValueError.
Verdict: STOP if any check fails; else PASS with --villa; else UNVERIFIED (Villa checks not run).
"""
import argparse
import hashlib
import json
import math
import re
import sys
from fractions import Fraction
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image

from .benchmark import sequence

TILE, STRIDE, SLAB = 384, 192, [6, 23]
MODES = {"reference": "reference", "metal": "metal_stem"}  # schedule mode -> receipt mode


def starts(n):
    return [*range(0, n - TILE, STRIDE), n - TILE]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def need(cond, msg):
    if not cond:
        raise ValueError(msg)


def pos(x, what):
    need(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > 0,
         f"{what} must be a positive finite number")
    return x


def read_tif(path):
    with Image.open(path) as im:
        need(im.mode == "L", f"{Path(path).name} is not 8-bit grayscale")
        return np.array(im)


def metrics(a, b):
    """Exact byte comparison of two equal-length uint8 vectors."""
    d = np.abs(a.astype(np.int16) - b.astype(np.int16))
    n, diff = int(d.size), int(np.count_nonzero(d))
    total = int(d.sum(dtype=np.int64))
    return dict(pixels=n, equal=n - diff, differing=diff, max_abs=int(d.max()) if n else 0,
                sum_abs=total, mean_abs=total / n if n else 0.0,
                threshold_flips=int(np.count_nonzero((a >= 128) != (b >= 128))))


def both(a, b):
    """(full metrics, nonzero-union metrics) of two same-shape maps."""
    a, b = a.ravel(), b.ravel()
    u = (a > 0) | (b > 0)
    return metrics(a, b), metrics(a[u], b[u])


def accepts(m):
    """Exact integers: equal/pixels >= 99.9 percent and max abs error <= 1."""
    return m["equal"] * 1000 >= m["pixels"] * 999 and m["max_abs"] <= 1


def load_run(maps, spec, surf, rnd, mode):
    key = f"{surf['name']}.{rnd}.{mode}"
    tif = maps / (key + ".tif")
    rec = maps / (key + ".tif.json")
    wall = maps / (key + ".wall.json")
    for p in (tif, rec, wall):
        need(p.is_file(), f"missing {p.name}")
    w, r = json.loads(wall.read_text()), json.loads(rec.read_text())
    wall_s = pos(w.get("seconds"), f"{key} wall seconds")
    need(w.get("hashes") == {tif.name: sha(tif), rec.name: sha(rec)}, f"{key}: wall.json hashes mismatch")
    shape = surf["shape"]
    need(r.get("mode") == MODES[mode], f"{key}: receipt mode {r.get('mode')!r}")
    infer_s = pos(r.get("seconds_zarr_to_tiff"), f"{key} seconds_zarr_to_tiff")
    total_s = pos(r.get("seconds_total"), f"{key} seconds_total")
    need(wall_s >= total_s >= infer_s, f"{key}: inconsistent seconds")
    rss = r.get("peak_rss_bytes")
    need(isinstance(rss, int) and not isinstance(rss, bool) and rss > 0, f"{key}: bad peak_rss_bytes")
    need(r.get("checkpoint_sha256") == spec["sha256"], f"{key}: checkpoint hash differs from protocol")
    need((r.get("dtype"), r.get("batch"), r.get("device")) == ("float32", 1, "mps"), f"{key}: wrong dtype/batch/device")
    want = dict(volume_zyx=shape, slab_z=SLAB, output_yx=shape[1:], tile=TILE, stride=STRIDE)
    dims = r.get("dimensions", {})
    for k, v in want.items():
        need(dims.get(k) == v, f"{key}: dimensions.{k} is {dims.get(k)!r}, expected {v!r}")
    n_total = len(starts(shape[1])) * len(starts(shape[2]))
    n_done = r.get("tiles_computed")
    need(r.get("tiles_total") == n_total, f"{key}: tiles_total differs from tiling recipe")
    need(isinstance(n_done, int) and not isinstance(n_done, bool) and 0 <= n_done <= n_total,
         f"{key}: bad tiles_computed")
    need(r.get("tiff_sha256") == sha(tif) and r.get("tiff_file_bytes") == tif.stat().st_size,
         f"{key}: receipt does not match TIFF file")
    img = read_tif(tif)
    need(img.shape == tuple(shape[1:]), f"{key}: TIFF shape {img.shape}")
    need(r.get("decoded_sha256") == hashlib.sha256(img.tobytes()).hexdigest()
         and r.get("decoded_bytes") == img.nbytes, f"{key}: receipt does not match decoded pixels")
    run = dict(name=surf["name"], round=rnd, mode=mode, compute_seconds=infer_s, wall_seconds=wall_s,
               process_seconds=total_s, peak_rss_bytes=rss, tiles_total=n_total, tiles_computed=n_done,
               shape=list(img.shape))
    return run, img, wall.stat().st_mtime_ns


def load_villa(villa, manifests, surf):
    name = surf["name"]
    ref = json.loads((manifests / (name + ".json")).read_text()).get("reference_sha256")
    need(isinstance(ref, str) and re.fullmatch(r"[0-9a-f]{64}", ref), f"{name}: bad reference_sha256")
    path = villa / (name + ".tif")
    need(path.is_file() and sha(path) == ref, f"{name}: Villa TIFF missing or hash differs from manifest")
    y0, y1, x0, x1 = surf["villa_roi"]
    h, w = surf["shape"][1:]
    need(0 <= y0 < y1 <= h and 0 <= x0 < x1 <= w, f"{name}: invalid villa_roi")
    img = read_tif(path)
    need(img.shape == (y1 - y0, x1 - x0), f"{name}: Villa TIFF shape {img.shape} differs from ROI")
    return img


def score(maps, manifests, villa, spec):
    runs, imgs, mtimes = {}, {}, []
    for name, rnd, mode in sequence(spec):
        surf = next(s for s in spec["surfaces"] if s["name"] == name)
        run, img, mt = load_run(maps, spec, surf, rnd, mode)
        runs[name, rnd, mode], imgs[name, rnd, mode] = run, img
        mtimes.append(mt)
    need(len(runs) == 12, "schedule does not contain 12 runs")
    need(mtimes == sorted(mtimes), "wall.json modification times contradict the schedule order")
    expected = {f"{n}.{r}.{m}.{x}" for n, r, m in runs for x in ("tif", "tif.json", "wall.json")}
    extra = sorted(p.name for p in maps.iterdir() if p.name not in expected)
    need(not extra, f"unexpected files in maps directory: {extra}")

    checks, pairs, villa_out, secs, walls = {}, [], [], {}, {}
    for surf in spec["surfaces"]:
        name = surf["name"]
        v = load_villa(villa, manifests, surf) if villa else None
        y0, y1, x0, x1 = surf["villa_roi"]
        for rnd in (1, 2, 3):
            ref, met = runs[name, rnd, "reference"], runs[name, rnd, "metal"]
            full, nz = both(imgs[name, rnd, "reference"], imgs[name, rnd, "metal"])
            same = ref["tiles_total"] == met["tiles_total"] and ref["tiles_computed"] == met["tiles_computed"] \
                and ref["shape"] == met["shape"]
            ok = same and accepts(full)
            checks[f"{name}.{rnd}.metal_vs_reference"] = ok
            pairs.append(dict(name=name, round=rnd, tiles_and_shapes_identical=same, full=full,
                              nonzero_union=nz, passed=ok))
            if v is not None:
                for mode in ("reference", "metal"):
                    f, u = both(imgs[name, rnd, mode][y0:y1, x0:x1], v)
                    checks[f"{name}.{rnd}.{mode}_vs_villa"] = accepts(f)
                    villa_out.append(dict(name=name, round=rnd, mode=mode, roi=[y0, y1, x0, x1],
                                          full_roi=f, nonzero_union_roi=u, passed=accepts(f)))
        for key, store in (("compute_seconds", secs), ("wall_seconds", walls)):
            store[name] = {m: median(runs[name, r, m][key] for r in (1, 2, 3)) for m in MODES}
        # exact: ref/metal >= 3/2 using the binary values of the floats
        sp = Fraction(secs[name]["reference"]) * 2 >= Fraction(secs[name]["metal"]) * 3
        wl = walls[name]["metal"] < walls[name]["reference"]
        checks[f"{name}.speedup>=1.5"], checks[f"{name}.median_wall_shorter"] = sp, wl
    ratios = {n: secs[n]["reference"] / secs[n]["metal"] for n in secs}
    failed = sorted(k for k, ok in checks.items() if not ok)
    verdict = "STOP" if failed else ("PASS" if villa else "UNVERIFIED")
    return dict(verdict=verdict, villa_checked=bool(villa), failed_checks=failed, checks=checks,
                median_compute_seconds=secs, median_wall_seconds=walls, median_ratio_reference_over_metal=ratios,
                runs=[runs[k] for k in runs], pairs=pairs, vs_villa=villa_out)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m rapido.score")
    ap.add_argument("maps")
    ap.add_argument("manifests")
    ap.add_argument("out")
    ap.add_argument("--villa")
    ap.add_argument("--protocol", default="protocol-rapido.json")
    a = ap.parse_args(argv)
    out = Path(a.out)
    need(not out.exists(), f"refusing to overwrite {out}")
    spec = json.loads(Path(a.protocol).read_text())
    result = score(Path(a.maps), Path(a.manifests), Path(a.villa) if a.villa else None, spec)
    result["protocol_sha256"] = sha(a.protocol)
    text = json.dumps(result, indent=2, allow_nan=False)
    with open(out, "x") as f:  # "x": never overwrite
        f.write(text)
    print(result["verdict"], result["failed_checks"])
    return result


if __name__ == "__main__":
    main(sys.argv[1:])
