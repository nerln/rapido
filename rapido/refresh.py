# SPDX-License-Identifier: MIT
"""Exact incremental refresh of the tiled Reader V3 map after local edits to the Zarr slab.

    python -m rapido.refresh INPUT.zarr CHECKPOINT OUTPUT.tif [--base PRIOR.tif] [--box]

No --base: full generation (infer.blend) plus a manifest of SHA256 hashes of disjoint 17xHxW cells.
Cell edges are the sorted unique tile starts AND ends per axis, so cells cover each voxel once and every
384 tile is a union of whole cells. With --base the whole revised slab is re-read and the manifest is
compared with the integrity-checked sidecar of the prior run (no logits are stored). Every tile that
contains a changed cell is invalidated; their union is the write mask (tile normalization and the
network spread a change over the whole tile). All nonempty tiles overlapping the mask are recomputed
in the original row-major order with infer.blend's dtype, weights and arithmetic, and only mask pixels
are pasted into the verified prior TIFF. --box pastes the bounding rectangle of the mask instead
(ablation; still exact). A mask that covers the whole map simply recomputes every tile.
OUTPUT.tif.refresh.json is always written (exclusively); any provenance mismatch fails closed.
"""
import argparse
import hashlib
import json
import platform
import sys
import subprocess
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from . import infer

TILE = infer.TILE
FORMAT = "rapido.refresh/1"
SUFFIX = ".refresh.json"
SELF = "sidecar_body_sha256"
SOURCES = ("refresh.py", "infer.py", "reader.py", "metal.py", "normalize.py")


class ProvenanceError(RuntimeError):
    """Prior output/sidecar is corrupt or does not match this run."""


def need(cond, msg):
    if not cond:
        raise ProvenanceError(msg)


# ---- grid and manifest -------------------------------------------------------------------------

def bounds(n):
    """Cell edges on one axis: sorted unique tile starts and ends (includes 0 and the flush end n)."""
    s = infer.starts(n)
    return sorted({*s, *(v + TILE for v in s)})


def tiles(h, w):
    return [(y, x) for y in infer.starts(h) for x in infer.starts(w)]


def manifest(vol):
    ys, xs = bounds(vol.shape[1]), bounds(vol.shape[2])
    cells = [[hashlib.sha256(np.ascontiguousarray(vol[:, y0:y1, x0:x1]).data).hexdigest()
              for x0, x1 in zip(xs, xs[1:])] for y0, y1 in zip(ys, ys[1:])]
    return dict(ys=ys, xs=xs, cells=cells)


def invalidated(old, new, h, w):
    """(bool write mask, tile count): union of all tiles containing a changed cell."""
    need(old["ys"] == new["ys"] and old["xs"] == new["xs"], "cell grid mismatch")
    diff = np.array(old["cells"]) != np.array(new["cells"])
    mask, n = np.zeros((h, w), bool), 0
    if diff.any():
        ys, xs = new["ys"], new["xs"]
        for y, x in tiles(h, w):
            a, b, c, d = ys.index(y), ys.index(y + TILE), xs.index(x), xs.index(x + TILE)
            if diff[a:b, c:d].any():
                mask[y:y + TILE, x:x + TILE] = True
                n += 1
    return mask, n


# ---- exact update ------------------------------------------------------------------------------

@torch.inference_mode()
def refresh(vol, forward, pool, device, base=None, box=False):
    """Returns (uint8 map, manifest, stats). base = (prior uint8 map, prior manifest) or None (full)."""
    man = manifest(vol)
    h, w = vol.shape[1:]
    if base is None:
        img, total, done = infer.blend(vol, forward, pool, device)
        return img, man, dict(mode="full", tiles_total=total, tiles_invalidated=total,
                              tiles_selected=total, tiles_computed=done, pixels_rewritten=h * w)
    old_img, old_man = base
    need(old_img.shape == (h, w) and old_img.dtype == np.uint8, "prior map shape/dtype mismatch")
    allt = tiles(h, w)
    mask, inval = invalidated(old_man, man, h, w)
    stats = dict(mode="box" if box else "update", tiles_total=len(allt), tiles_invalidated=inval,
                 tiles_selected=0, tiles_computed=0, pixels_rewritten=0)
    if not mask.any():
        return old_img.copy(), man, stats  # nothing changed
    if box:
        r, c = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
        mask[r[0]:r[-1] + 1, c[0]:c[-1] + 1] = True
    sel = [(y, x) for y, x in allt if mask[y:y + TILE, x:x + TILE].any()]
    weight = infer.hann_weight()
    total = np.zeros((h, w), "f")
    norm = np.zeros_like(total)
    done = 0
    nxt = pool.submit(infer.prepare, vol, *sel[0])
    for i, (y, x) in enumerate(sel):
        cur = nxt.result()
        nxt = pool.submit(infer.prepare, vol, *sel[i + 1]) if i + 1 < len(sel) else None
        if cur is None:
            continue  # empty tile: no contribution
        p = forward(cur.to(device)).float().cpu().numpy()[0]
        del cur
        if p.shape != (TILE, TILE) or not np.isfinite(p).all():
            raise ValueError("Invalid prediction")
        sl = np.s_[y:y + TILE, x:x + TILE]
        m = mask[sl]
        total[sl][m] += (weight * p)[m]  # same float32 ops as infer.blend, restricted to the mask
        norm[sl][m] += weight[m]
        done += 1
    out = np.zeros_like(total)
    np.divide(total, norm, out=out, where=norm > 0)
    new = (np.clip(out, 0, 1) * 255).astype("u1")
    img = old_img.copy()
    img[mask] = new[mask]
    stats.update(tiles_selected=len(sel), tiles_computed=done, pixels_rewritten=int(mask.sum()))
    return img, man, stats


# ---- provenance --------------------------------------------------------------------------------

def code_fingerprint():
    d = Path(__file__).resolve().parent
    return {n: infer.sha256_file(d / n) for n in SOURCES}


def versions():
    import PIL
    import zarr
    return dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                zarr=zarr.__version__, pillow=PIL.__version__, macos=platform.mac_ver()[0],
                machine=platform.machine(),
                processor=(subprocess.check_output(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
                            text=True).strip() if sys.platform == "darwin" else platform.machine()),
                fast_math=os.environ.get("PYTORCH_MPS_FAST_MATH", ""),
                prefer_metal=os.environ.get("PYTORCH_MPS_PREFER_METAL", ""))


def binding(ckpt_sha, shape, device):
    b = dict(format=FORMAT, code=code_fingerprint(), checkpoint_sha256=ckpt_sha, volume_zyx=list(shape),
             slab_z=[infer.Z0, infer.Z1], dtype="float32", batch=1, device=device, tile=TILE,
             stride=infer.STRIDE, versions=versions())
    return json.loads(json.dumps(b))


def digest(body):
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def sidecar_path(tif):
    tif = Path(tif)
    return tif.with_name(tif.name + SUFFIX)


def load_base(tif, bind):
    """Verify prior TIFF + sidecar against the current binding. Returns (img, manifest, tiff_sha, sidecar_sha)."""
    tif = Path(tif)
    try:
        raw = sidecar_path(tif).read_bytes()
        side = json.loads(raw)
        need(side[SELF] == digest({k: v for k, v in side.items() if k != SELF}), "sidecar checksum mismatch")
        need(side["binding"] == bind, "binding mismatch (code, weights, shape, dtype, device or versions)")
        tiff_sha = infer.sha256_file(tif)
        need(tiff_sha == side["tiff_sha256"], "prior TIFF checksum mismatch")
        from PIL import Image
        with Image.open(tif) as im:
            img = np.asarray(im)
        need(hashlib.sha256(img.tobytes()).hexdigest() == side["decoded_sha256"], "prior decoded checksum mismatch")
        h, w = bind["volume_zyx"][1:]
        need(img.dtype == np.uint8 and img.shape == (h, w), "prior map shape/dtype mismatch")
        man = side["manifest"]
        need(man["ys"] == bounds(h) and man["xs"] == bounds(w), "manifest grid mismatch")
        c = man["cells"]
        need(len(c) == len(man["ys"]) - 1 and all(
            len(r) == len(man["xs"]) - 1 and all(isinstance(v, str) and len(v) == 64 for v in r) for r in c),
            "manifest malformed")
    except ProvenanceError:
        raise
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        raise ProvenanceError(f"unusable prior output: {type(e).__name__}") from e
    return img, man, tiff_sha, hashlib.sha256(raw).hexdigest()


# ---- CLI ---------------------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m rapido.refresh")
    ap.add_argument("input")
    ap.add_argument("checkpoint")
    ap.add_argument("output")
    ap.add_argument("--base")
    ap.add_argument("--box", action="store_true")
    a = ap.parse_args(argv)
    if a.box and not a.base:
        ap.error("--box requires --base")
    out = Path(a.output)
    side_path = sidecar_path(out)
    for p in (out, side_path):
        if p.exists():
            ap.error(f"refusing to overwrite {p.name}")
    if a.base and Path(a.base).resolve() == out.resolve():
        ap.error("base must differ from output")

    device = infer.DEVICE
    ckpt_sha = infer.sha256_file(a.checkpoint)
    model = infer.load_v3(a.checkpoint, device)
    model.eval()
    with torch.inference_mode():
        forward = infer.make_forward(model, False)
        g = torch.Generator().manual_seed(0)  # two synthetic warmups, excluded from timing
        fake = torch.randint(0, 256, (infer.Z1 - infer.Z0, TILE, TILE), generator=g, dtype=torch.uint8).numpy()
        for _ in range(2):
            forward(infer.prepare(fake, 0, 0).to(device)).cpu()
        infer.sync(device)

    with ThreadPoolExecutor(max_workers=1) as pool:
        t = perf_counter()
        vol, shape = infer.read_volume(a.input)
        bind = binding(ckpt_sha, shape, device)
        prior = load_base(a.base, bind) if a.base else None
        img, man, stats = refresh(vol, forward, pool, device, prior and prior[:2], a.box)
        infer.sync(device)
        infer.save_tiff(out, img)
        seconds = perf_counter() - t

    from PIL import Image
    with Image.open(out) as im:
        decoded = np.asarray(im)
    if not np.array_equal(decoded, img):
        raise RuntimeError("TIFF round trip mismatch")
    side = dict(stats, seconds_zarr_to_tiff=seconds, peak_rss_bytes=infer.peak_rss_bytes(),
                checkpoint_sha256=ckpt_sha, tiff_sha256=infer.sha256_file(out),
                decoded_sha256=hashlib.sha256(decoded.tobytes()).hexdigest(),
                base_tiff_sha256=prior[2] if prior else None,
                base_sidecar_sha256=prior[3] if prior else None,
                binding=bind, manifest=man)
    side[SELF] = digest(side)
    with open(side_path, "x") as f:
        json.dump(side, f, indent=2, allow_nan=False)
    return side


if __name__ == "__main__":
    main(sys.argv[1:])
