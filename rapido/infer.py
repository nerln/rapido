# SPDX-License-Identifier: MIT
"""Tiled Reader V3 inference on a Zarr volume -> uint8 TIFF, with a JSON receipt.

    python -m rapido.infer INPUT.zarr CHECKPOINT OUTPUT.tif [--reference] [--receipt JSON]

Default forward: sigmoid(model.network(metal_stem(model.depth_fusion)(x)))[:, 0].
--reference: model(x). Float32, batch 1, MPS.
"""
import argparse
import hashlib
import json
import platform
import resource
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .metal import metal_stem
from .reader import load_v3

T0 = perf_counter()  # approximates "start of main"; main() resets it when called as a function
TILE, STRIDE, Z0, Z1, DEPTH_IN = 384, 192, 6, 23, 28
DEVICE = "mps"


def sync(device=None):
    if (device or DEVICE) == "mps":
        torch.mps.synchronize()


def starts(n):
    """Tile origins with stride 192 plus a final flush tile."""
    if n < TILE:
        raise ValueError(f"axis of {n} is smaller than the {TILE} tile")
    return [*range(0, n - TILE, STRIDE), n - TILE]


def hann_weight():
    w = torch.hann_window(TILE, periodic=False)
    window = torch.outer(w, w)
    return torch.clamp(window / window.max(), min=.001).numpy()


def normalize(tile):
    # Quantiles via the byte histogram. No per-voxel sorting.
    counts = np.bincount(tile.ravel(), minlength=256)
    def quantile(vals, q):
        order = np.argsort(vals)
        position = (tile.size-1)*q
        idx = np.searchsorted(counts[order].cumsum(), [int(position), int(np.ceil(position))], side="right")
        a,b = vals[order[idx]]
        return a+(b-a)*(position-int(position))
    x = np.arange(256, dtype=float)
    y = np.clip(x, quantile(x,.01), quantile(x,.99)).astype('f').astype(float)
    center = quantile(y,.5)
    scale = 1.4826*quantile(abs(y-center),.5)
    if scale < 1e-6:
        scale = np.std(tile) or 1.
    return ((y-center)/scale).astype('f')[tile]


def prepare(vol, y, x):
    """Worker thread: normalized CPU tensor 1,1,17,384,384, or None for an empty tile."""
    raw = vol[:, y:y + TILE, x:x + TILE]
    if not raw.any():
        return None
    return torch.from_numpy(normalize(raw))[None, None]


@torch.inference_mode()
def blend(vol, forward, pool, device=None):
    """Weighted tile blending. Returns (uint8 map, total tiles, computed tiles).

    At most two prepared tiles exist at once: the one being computed and the one being prefetched.
    """
    device = device or DEVICE
    h, w = vol.shape[1:]
    tiles = [(y, x) for y in starts(h) for x in starts(w)]
    weight = hann_weight()
    total = np.zeros((h, w), "f")
    norm = np.zeros_like(total)
    computed = 0
    nxt = pool.submit(prepare, vol, *tiles[0])
    for i, (y, x) in enumerate(tiles):
        cur = nxt.result()
        nxt = pool.submit(prepare, vol, *tiles[i + 1]) if i + 1 < len(tiles) else None
        if cur is None:
            continue  # empty tile: no contribution at all
        p = forward(cur.to(device)).float().cpu().numpy()[0]
        del cur
        if p.shape != (TILE, TILE) or not np.isfinite(p).all():
            raise ValueError("Invalid prediction")
        box = np.s_[y:y + TILE, x:x + TILE]
        total[box] += weight * p
        norm[box] += weight
        computed += 1
    out = np.zeros_like(total)
    np.divide(total, norm, out=out, where=norm > 0)
    return (np.clip(out, 0, 1) * 255).astype("u1"), len(tiles), computed  # truncating cast


def make_forward(model, reference):
    if reference:
        return model
    fast = metal_stem(model.depth_fusion)
    return lambda x: torch.sigmoid(model.network(fast(x)))[:, 0]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def peak_rss_bytes():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r if sys.platform == "darwin" else r * 1024  # bytes on macOS, KiB on Linux


def read_volume(path):
    import zarr
    arr = zarr.open_group(str(path), mode="r")["0"]
    if arr.ndim != 3 or arr.shape[0] != DEPTH_IN or arr.dtype != np.uint8:
        raise ValueError(f"expected uint8 array 0 of shape ({DEPTH_IN},Y,X), got {arr.dtype} {arr.shape}")
    return np.ascontiguousarray(arr[Z0:Z1]), tuple(arr.shape)  # single load of the useful slab


def save_tiff(path, img):
    from PIL import Image
    with open(path, "xb") as f:  # "x": refuse overwrite
        Image.fromarray(img).save(f, format="TIFF", compression="raw")


def main(argv=None):
    global T0
    if argv is not None:
        T0 = perf_counter()
    ap = argparse.ArgumentParser(prog="python -m rapido.infer")
    ap.add_argument("input")
    ap.add_argument("checkpoint")
    ap.add_argument("output")
    ap.add_argument("--reference", action="store_true")
    ap.add_argument("--receipt")
    a = ap.parse_args(argv)
    out = Path(a.output)
    receipt_path = Path(a.receipt) if a.receipt else out.with_name(out.name + ".json")
    if out.resolve()==receipt_path.resolve():
        ap.error("receipt must differ from TIFF output")
    for p in (out, receipt_path):
        if p.exists():
            ap.error(f"refusing to overwrite {p.name}")

    model = load_v3(a.checkpoint, DEVICE)
    model.eval()
    with torch.inference_mode():
        forward = make_forward(model, a.reference)
        # Two warmups on synthetic data (normalization + forward); excluded from the timing.
        g = torch.Generator().manual_seed(0)
        fake = torch.randint(0, 256, (Z1 - Z0, TILE, TILE), generator=g, dtype=torch.uint8).numpy()
        for _ in range(2):
            forward(prepare(fake, 0, 0).to(DEVICE)).cpu()
        sync()

    with ThreadPoolExecutor(max_workers=1) as pool:
        t = perf_counter()
        vol, shape = read_volume(a.input)
        img, n_tiles, n_done = blend(vol, forward, pool)
        sync()
        save_tiff(out, img)
        infer_s = perf_counter() - t

    from PIL import Image
    import PIL
    import zarr
    with Image.open(out) as im:
        decoded = np.asarray(im)
    if not np.array_equal(decoded, img):
        raise RuntimeError("TIFF round trip mismatch")
    receipt = dict(
        mode="reference" if a.reference else "metal_stem",
        seconds_zarr_to_tiff=infer_s,
        seconds_total=perf_counter() - T0,
        tiles_total=n_tiles,
        tiles_computed=n_done,
        patches_per_second=n_done / infer_s if n_done else 0.0,
        peak_rss_bytes=peak_rss_bytes(),
        tiff_sha256=sha256_file(out),
        tiff_file_bytes=out.stat().st_size,
        decoded_sha256=hashlib.sha256(decoded.tobytes()).hexdigest(),
        decoded_bytes=int(decoded.nbytes),
        checkpoint_sha256=sha256_file(a.checkpoint),
        model=dict(cls=type(model).__name__, parameters=sum(p.numel() for p in model.parameters())),
        dimensions=dict(volume_zyx=list(shape), slab_z=[Z0, Z1], output_yx=list(img.shape),
                        tile=TILE, stride=STRIDE),
        dtype="float32", batch=1, device=DEVICE,
        versions=dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                      zarr=zarr.__version__, pillow=PIL.__version__, macos=platform.mac_ver()[0],
                      machine=platform.machine()),
    )
    with open(receipt_path, "x") as f:
        json.dump(receipt, f, indent=2, allow_nan=False)
    return receipt


if __name__ == "__main__":
    main(sys.argv[1:])
