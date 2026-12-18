# SPDX-License-Identifier: MIT
"""Rapido Live fixed workload for one scroll (Rapido Live protocol, 18 December 2026).

    python -m rapido.live_bench DATA_DIR CHECKPOINT PREVIOUS_DIR OUTPUT_DIR NAME [--protocol FILE]

Run from the repository root, once per scroll, in protocol order. Writes, exclusively, into the
existing OUTPUT_DIR: <NAME>.json (raw report), <NAME>.live.initial.tif and <NAME>.live.last.tif.
PREVIOUS_DIR is the output of python -m rapido.edit_archive MAPS.
On a technical interruption a partial report <NAME>.partial.json is preserved instead.
The report holds no score, no local paths and no personal data; the console shows stages only.
"""
from time import perf_counter

T0 = perf_counter()  # Python entry (after interpreter start-up)

import argparse
import gc
import hashlib
import json
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .infer import TILE, Z0, Z1, DEPTH_IN, hann_weight, normalize, starts, sha256_file, peak_rss_bytes

FORMAT = "rapido.live_bench/1"
PROTOCOL = Path("protocol-refresh.json")
PARENT = Path("protocol-rapido.json")
LIVE_PROTOCOL = Path("protocol-live.md")
CODE = ("reader", "normalize", "infer", "metal", "refresh", "refresh_bench", "live", "live_bench", "live_score")
RECIPE = dict(rows=5, cols=6, margin=192, grid=64, window=64, planes=[Z0, Z1], radii=[24, 48, 96],
              deltas=[2, -3, -1, 3, -2], stamps=30, history=3, clamp_q4=80, undos=3)
REPORT_KEYS = {"format", "surface", "surface_index", "shape", "protocol", "checkpoint_sha256", "code",
               "versions", "recipe", "input", "cold", "initial", "sites", "stamps", "undos",
               "undo_exhausted_raises", "final_blend", "full_resample_mismatched_voxels", "tiffs",
               "memory", "checks"}
CHECKS = ("inventory_verified", "initial_matches_refresh", "initial_matches_reference", "updates_agree",
          "undos_agree", "final_blend_agrees", "full_resample_agrees", "tiffs_round_trip")
HASHES = ("image_sha256", "slab_sha256", "offsets_sha256")
BAND = 256


def baseline(name):
    """Pin all previous inputs and code to the archived Refresh evidence."""
    root = Path("evidence/refresh")
    pins = {
        "score.json": "11c6f09f685bbd33f671c8112dae94d63fac4f5c66a82edc9e82c08ffb052f9e",
        "inputs.json": "0977e15d6d1cd9b20745c4ba19b415c20ac6ca875848acfc6c654d49ce702293",
        "frozen.sha256": "458c395ccfa81e4cc23c527c4913d350b530864f0a195b0d52ecac44ca3597e0",
    }
    for file, sha in pins.items():
        if sha256_file(root / file) != sha:
            raise ValueError(f"Refresh evidence changed: {file}")
    for line in (root / "frozen.sha256").read_text().splitlines():
        sha, file = line.split()
        if sha256_file(file) != sha:
            raise ValueError(f"Refresh source or input changed: {file}")
    inputs = json.loads((root / "inputs.json").read_text())
    rows = json.loads((root / "score.json").read_text())["runs"]
    tiff, = [r["tiff_sha256"] for r in rows if r["key"] == f"{name}.0.update"]
    return inputs[f"{name}.0"]["sha256"], tiff


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).data).hexdigest()


def stage(msg):
    print("stage", msg, flush=True)  # no numbers on the console


def names(name):
    return dict(report=f"{name}.json", partial=f"{name}.partial.json",
                initial=f"{name}.live.initial.tif", last=f"{name}.live.last.tif")


# ---- deterministic workload ----------------------------------------------------------------------

def bounds(n, k):
    return [i * n // k for i in range(k + 1)]


def grid(n, margin=192, step=64):
    """Global grid positions at least `margin` pixels from both edges (p >= margin, n-1-p >= margin)."""
    return list(range(margin, n - margin, step))


def choose_sites(raw):
    """30 dicts (row, col, y, x, nonzero) in row-major cell order; raises if a cell has no candidate."""
    h, w = raw.shape[1:]
    by, bx = bounds(h, RECIPE["rows"]), bounds(w, RECIPE["cols"])
    gy, gx, half = grid(h), grid(w), RECIPE["window"] // 2
    out = []
    for r in range(RECIPE["rows"]):
        ys = [y for y in gy if by[r] <= y < by[r + 1]]
        for c in range(RECIPE["cols"]):
            xs = [x for x in gx if bx[c] <= x < bx[c + 1]]
            if not ys or not xs:
                raise ValueError(f"cell {r},{c} has no eligible grid pixel")
            best = min((-int(np.count_nonzero(raw[Z0:Z1, y - half:y + half, x - half:x + half])),
                        (2 * y - by[r] - by[r + 1]) ** 2 + (2 * x - bx[c] - bx[c + 1]) ** 2, y, x)
                       for y in ys for x in xs)
            out.append(dict(row=r, col=c, y=best[2], x=best[3], nonzero=-best[0]))
    return out


def stamp_plan(sites):
    rr, dd = RECIPE["radii"], RECIPE["deltas"]
    return [dict(index=k + 1, y=s["y"], x=s["x"], radius=rr[k % len(rr)], delta=dd[k % len(dd)])
            for k, s in enumerate(sites)]


def p95(values):
    """Nearest-rank 95th percentile: ceil(0.95 n)-th smallest (29th of 30)."""
    v = sorted(values)
    return v[(95 * len(v) + 99) // 100 - 1]


def median(values):
    return float(statistics.median(values))


# ---- independent reference -----------------------------------------------------------------------

def ref_stamp(off, y, x, r, delta, clamp=80):
    """Add a radial Q4 stamp to int16 field `off` in place. Returns ((y0,x0,y1,x1), previous values)."""
    h, w = off.shape
    y0, y1, x0, x1 = max(0, y - r), min(h, y + r + 1), max(0, x - r), min(w, x + r + 1)
    yy = np.arange(y0, y1, dtype=np.float64)[:, None] - y
    xx = np.arange(x0, x1, dtype=np.float64)[None, :] - x
    wgt = np.maximum(0.0, 1.0 - (yy * yy + xx * xx) / float(r * r)) ** 2
    add = np.rint(16.0 * delta * wgt)  # nearest even
    prev = off[y0:y1, x0:x1].copy()
    off[y0:y1, x0:x1] = np.clip(prev.astype(np.float64) + add, -clamp, clamp).astype(np.int16)
    return (y0, x0, y1, x1), prev


def ref_sample(raw, off, y0=0, x0=0):
    """Planes 6..22 resampled from raw [28,H,W] uint8 at Q4 offsets `off` (a region at y0,x0).

    Linear interpolation across depth only, exact integer arithmetic, rounded half up.
    """
    h, w = off.shape
    sub = raw[:, y0:y0 + h, x0:x0 + w]
    if sub.shape[1:] != (h, w):
        raise ValueError("region exceeds the volume")
    o = off.astype(np.int64)
    base, frac = np.floor_divide(o, 16), np.remainder(o, 16)
    out = np.empty((Z1 - Z0, h, w), np.uint8)
    for k, z in enumerate(range(Z0, Z1)):
        lo = z + base
        if lo.size and (lo.min() < 0 or lo.max() > DEPTH_IN - 1):
            raise ValueError("offset leaves the volume")
        hi = np.minimum(lo + 1, DEPTH_IN - 1)  # its weight is zero whenever the clamp applies
        a = np.take_along_axis(sub, lo[None], 0)[0].astype(np.int64)
        b = np.take_along_axis(sub, hi[None], 0)[0].astype(np.int64)
        out[k] = (a * (16 - frac) + b * frac + 8) // 16
    return out


class Reference:
    """Separate offset field, slab and per-position memo of predictions keyed by raw tile SHA-256.

    The memo keeps only the latest prediction per tile position and is filled by its own forward
    calls. Every image blends the entire grid in rapido.infer order with infer.blend's float32 ops.
    """

    def __init__(self, raw, forward, device):
        import torch
        self.torch, self.raw, self.forward, self.device = torch, raw, forward, device
        h, w = raw.shape[1:]
        self.off = np.zeros((h, w), np.int16)
        self.slab = np.array(raw[Z0:Z1], order="C")
        self.tiles = [(y, x) for y in starts(h) for x in starts(w)]
        self.weight = hann_weight()
        self.memo = {}
        self.buf = np.empty((Z1 - Z0, TILE, TILE), np.uint8)
        self.tmp = np.empty((TILE, TILE), np.float32)
        self.total = np.zeros((h, w), np.float32)
        self.norm = np.zeros((h, w), np.float32)

    def refresh(self, box=None, *, count_only=False):
        """Re-key tiles overlapping box (all if None); infer only new nonempty keys. Count new nonempty keys, optionally without inference."""
        fresh = 0
        for y, x in self.tiles:
            if box is not None and (y >= box[2] or y + TILE <= box[0] or x >= box[3] or x + TILE <= box[1]):
                continue
            np.copyto(self.buf, self.slab[:, y:y + TILE, x:x + TILE])
            key = hashlib.sha256(self.buf.data).hexdigest()
            old = self.memo.get((y, x))
            if old is not None and old[0] == key:
                continue
            if count_only:
                fresh += int(self.buf.any())
                continue
            pred = None
            if self.buf.any():
                with self.torch.inference_mode():
                    t = self.torch.from_numpy(normalize(self.buf))[None, None].to(self.device)
                    pred = self.forward(t).float().cpu().numpy()[0]
                if pred.shape != (TILE, TILE) or pred.dtype != np.float32 or not np.isfinite(pred).all():
                    raise ValueError("invalid reference prediction")
                fresh += 1
            self.memo[y, x] = (key, pred)
        return fresh

    def image(self):
        self.total.fill(0)
        self.norm.fill(0)
        for y, x in self.tiles:
            pred = self.memo[y, x][1]
            if pred is None:
                continue
            np.multiply(self.weight, pred, out=self.tmp)
            self.total[y:y + TILE, x:x + TILE] += self.tmp
            self.norm[y:y + TILE, x:x + TILE] += self.weight
        out = np.zeros_like(self.total)
        np.divide(self.total, self.norm, out=out, where=self.norm > 0)
        return (np.clip(out, 0, 1) * 255).astype(np.uint8)

    def stamp(self, y, x, r, delta, *, cached=True):
        """Apply one stamp; returns (box, changed-offset mask inside box, fresh calls)."""
        box, prev = ref_stamp(self.off, y, x, r, delta)
        y0, x0, y1, x1 = box
        self.slab[:, y0:y1, x0:x1] = ref_sample(self.raw, self.off[y0:y1, x0:x1], y0, x0)
        return box, self.off[y0:y1, x0:x1] != prev, self.refresh(box, count_only=not cached)

    def resample_mismatches(self):
        """Voxels where a full-grid resample from raw differs from the maintained slab (banded)."""
        bad = 0
        for y in range(0, self.off.shape[0], BAND):
            band = ref_sample(self.raw, self.off[y:y + BAND], y, 0)
            bad += int(np.count_nonzero(band != self.slab[:, y:y + BAND]))
        return bad


def changes(prev, img, box, offmask):
    """(changed output pixels, changed pixels outside the actually changed offsets)."""
    d = prev != img
    n = int(np.count_nonzero(d))
    y0, x0, y1, x1 = box
    return n, n - int(np.count_nonzero(d[y0:y1, x0:x1] & offmask))


def state(img, slab, off):
    return dict(image_sha256=digest(img), slab_sha256=digest(slab), offsets_sha256=digest(off))


def compute_checks(rep):
    """Correctness gate flags derived from raw report fields (shared with rapido.live_score)."""
    ini, st, un, n = rep["initial"], rep["stamps"], rep["undos"], RECIPE["stamps"]
    same = lambda a, b: all(a[k] == b[k] for k in HASHES)
    upd = len(st) == n and all(same(s, s["reference"]) and s["calls"] == s["reference"]["expected_calls"]
                               and s["changed_pixels"] == s["reference"]["changed_pixels"]
                               and s["outside_pixels"] == s["reference"]["outside_pixels"] for s in st)
    und = (upd and len(un) == RECIPE["undos"] and rep["undo_exhausted_raises"] is True
           and all(u["restores_stamp"] == n - 1 - i and u["calls"] == 0
                   and same(u, st[u["restores_stamp"] - 1]["reference"])
                   and u["changed_pixels"] == st[u["restores_stamp"]]["reference"]["changed_pixels"]
                   and u["outside_pixels"] == st[u["restores_stamp"]]["reference"]["outside_pixels"]
                   for i, u in enumerate(un))
           and un[-1]["undo_depth"] == 0)
    t = rep["tiffs"]
    return dict(
        inventory_verified=rep["input"]["inventory_verified"] is True,
        initial_matches_refresh=ini["image_sha256"] == ini["refresh_decoded_sha256"],
        initial_matches_reference=same(ini, ini["reference"]),
        updates_agree=bool(upd), undos_agree=bool(und),
        final_blend_agrees=len(st) == n and rep["final_blend"]["image_sha256"] == st[-1]["image_sha256"]
        == st[-1]["reference"]["image_sha256"],
        full_resample_agrees=rep["full_resample_mismatched_voxels"] == 0,
        tiffs_round_trip=len(st) == n and t["initial"]["decoded_sha256"] == ini["image_sha256"]
        and t["last"]["decoded_sha256"] == st[-1]["image_sha256"])


# ---- run -----------------------------------------------------------------------------------------

def code_hashes():
    here = Path(__file__).resolve().parent
    return {n + ".py": sha256_file(here / (n + ".py")) for n in CODE}


def decode_tiff(path):
    from PIL import Image
    with Image.open(path) as im:
        if im.mode != "L":
            raise ValueError(f"{Path(path).name}: PIL mode {im.mode}, expected L")
        return np.array(im)


def save_tiff(path, img):
    from .infer import save_tiff as exclusive_save
    exclusive_save(path, img)
    dec = decode_tiff(path)
    return dict(name=path.name, sha256=sha256_file(path), bytes=path.stat().st_size,
                decoded_sha256=digest(dec) if dec.shape == img.shape else "shape mismatch")


def timed(fn, sync):
    sync()
    t = perf_counter()
    r = fn()
    sync()
    return r, perf_counter() - t


def counts(res):
    return {k: int(res[k]) for k in ("calls", "invalidated", "changed_pixels", "outside_pixels")}


def live_state(s):
    return dict(state(s.image, s.slab, s.offsets), cache_bytes=int(s.cache_bytes),
                history_bytes=int(s.history_bytes), undo_depth=int(s.undo_depth))


def run(data, ck, previous, out, name, live_protocol, rep):
    import torch
    import zarr
    from .infer import make_forward, prepare, blend, sync as device_sync
    from .live import Session
    from .reader import load_v3
    from .refresh import versions
    from .refresh_bench import filelist

    spec = json.loads(PROTOCOL.read_text())
    order = [s["name"] for s in spec["surfaces"]]
    if name not in order:
        raise ValueError("unknown surface")
    surf = spec["surfaces"][order.index(name)]
    files = names(name)
    if any((out / f).exists() for f in files.values()):
        raise FileExistsError("refusing to overwrite an existing output")
    expected_volume, expected_tiff = baseline(name)
    prev_tif = previous / f"{name}.0.update.tif"
    if sha256_file(prev_tif) != expected_tiff:
        raise ValueError("previous TIFF differs from the Refresh archive")
    ck_sha = sha256_file(ck)
    if ck_sha != spec["sha256"] or sha256_file(PARENT) != spec["parent"]:
        raise ValueError("wrong checkpoint or parent protocol")
    rep.update(format=FORMAT, surface=name, surface_index=order.index(name), shape=surf["shape"],
               protocol=dict(live_sha256=sha256_file(live_protocol), refresh_sha256=sha256_file(PROTOCOL),
                             parent_sha256=spec["parent"]),
               checkpoint_sha256=ck_sha, code=code_hashes(), versions=versions(), recipe=RECIPE)
    sync = lambda: device_sync("mps")

    stage("verify inputs")
    t = perf_counter()
    z = data / (name + ".zarr")
    listed = filelist(z)
    if listed != json.loads((Path("manifests") / (name + ".json")).read_text())["files"]:
        raise ValueError("input files disagree with the public inventory")
    verify_s = perf_counter() - t
    t = perf_counter()
    raw = np.ascontiguousarray(zarr.open_group(str(z), mode="r")["0"][:])
    if list(raw.shape) != surf["shape"] or raw.dtype != np.uint8:
        raise ValueError("wrong shape or dtype")
    read_s = perf_counter() - t
    h, w = raw.shape[1:]
    rep["input"] = dict(inventory_verified=True, files=len(listed), volume_sha256=digest(raw))

    if rep["input"]["volume_sha256"] != expected_volume:
        raise ValueError("input volume differs from Refresh")
    stage("model")
    t = perf_counter()
    model = load_v3(str(ck), "mps")
    model.eval()
    forward = make_forward(model, False)
    model_s = perf_counter() - t
    t = perf_counter()
    with torch.inference_mode():
        g = torch.Generator().manual_seed(0)
        fake = torch.randint(0, 256, (Z1 - Z0, TILE, TILE), generator=g, dtype=torch.uint8).numpy()
        for _ in range(2):
            forward(prepare(fake, 0, 0).to("mps")).cpu()
    sync()
    warm_s = perf_counter() - t

    with ThreadPoolExecutor(max_workers=1) as pool:
        stage("initial map")
        t = perf_counter()
        session = Session(raw, forward, pool, device="mps", history=RECIPE["history"])
        sync()
        first_s = perf_counter() - t
        rep["cold"] = dict(verify_s=verify_s, read_s=read_s, model_s=model_s, warmup_s=warm_s,
                           first_map_s=first_s, entry_to_first_map_s=perf_counter() - T0)
        prev_img = decode_tiff(prev_tif)
        rep["initial"] = dict(live_state(session), refresh_tiff=prev_tif.name,
                              refresh_tiff_sha256=sha256_file(prev_tif),
                              refresh_decoded_sha256=digest(prev_img) if prev_img.shape == (h, w) else "shape mismatch")
        del prev_img
        rep["tiffs"] = tiffs = dict(initial=save_tiff(out / files["initial"], session.image))

        stage("sites")
        rep["sites"] = sites = choose_sites(raw)

        stage("live stamps")  # all live edits in succession, before any reference work
        rep["stamps"] = stamps = []
        for p in stamp_plan(sites):
            res, sec = timed(lambda: session.brush(p["y"], p["x"], p["radius"], p["delta"]), sync)
            if session.last_box is None:
                raise RuntimeError("STOP: stamp did not change the offset field")
            stamps.append(dict(p, seconds=sec, **counts(res), last_box=[int(v) for v in session.last_box],
                               **live_state(session)))
        tiffs["last"] = save_tiff(out / files["last"], session.image)

        stage("undo")
        rep["undos"] = undos = []
        for i in range(RECIPE["undos"]):
            res, sec = timed(session.undo, sync)
            undos.append(dict(index=i + 1, restores_stamp=RECIPE["stamps"] - 1 - i, seconds=sec, **counts(res),
                              **live_state(session)))
        try:
            session.undo()
            rep["undo_exhausted_raises"] = False
        except ValueError:
            rep["undo_exhausted_raises"] = True
        mem = dict(peak_rss_before_checks=peak_rss_bytes(),
                   initial_cache_bytes=rep["initial"]["cache_bytes"],
                   max_cache_bytes=max(s["cache_bytes"] for s in stamps + undos),
                   max_history_bytes=max(s["history_bytes"] for s in stamps + undos))
        del session
        gc.collect()

        stage("reference")
        ref = Reference(raw, forward, "mps")
        fresh = ref.refresh()
        img = ref.image()
        rep["initial"]["reference"] = dict(state(img, ref.slab, ref.off), expected_calls=fresh)
        for s in stamps:
            last = s["index"] == RECIPE["stamps"]
            box, offmask, fresh = ref.stamp(s["y"], s["x"], s["radius"], s["delta"], cached=not last)
            if last:
                stage("uncached blend")  # model and pool already warm
                (new, nt, nc), sec = timed(lambda: blend(ref.slab, forward, pool, "mps"), sync)
                rep["final_blend"] = dict(seconds=sec, tiles_total=int(nt), tiles_computed=int(nc),
                                          image_sha256=digest(new))
            else:
                new = ref.image()
            n, outside = changes(img, new, box, offmask)
            img = new
            s["reference"] = dict(state(img, ref.slab, ref.off), changed_pixels=n, outside_pixels=outside,
                                  expected_calls=fresh)
    rep["full_resample_mismatched_voxels"] = ref.resample_mismatches()
    mem["peak_rss_after_checks"] = peak_rss_bytes()
    rep["memory"] = mem
    rep["checks"] = compute_checks(rep)
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m rapido.live_bench", description=__doc__.split("\n")[0])
    for a in ("data", "checkpoint", "previous", "output"):
        ap.add_argument(a, type=Path)
    ap.add_argument("name")
    ap.add_argument("--protocol", type=Path, default=LIVE_PROTOCOL)
    a = ap.parse_args(argv)
    if not a.output.is_dir():
        ap.error("OUTPUT_DIR must exist")
    if not a.name or "/" in a.name or a.name.startswith("."):
        ap.error("invalid NAME")
    files = names(a.name)
    rep = {}
    try:
        run(a.data, a.checkpoint, a.previous, a.output, a.name, a.protocol, rep)
        if set(rep) != REPORT_KEYS:
            raise RuntimeError("report keys incomplete")
    except BaseException as e:
        if not isinstance(e, FileExistsError):
            rep["interrupted"] = dict(error=type(e).__name__)  # no message: it may hold local paths
            try:
                with open(a.output / files["partial"], "x") as f:
                    json.dump(rep, f, indent=1, allow_nan=False, default=str)
            except OSError:
                pass
        raise
    with open(a.output / files["report"], "x") as f:
        json.dump(rep, f, indent=1, allow_nan=False)
    stage("complete")


if __name__ == "__main__":
    main(sys.argv[1:])
