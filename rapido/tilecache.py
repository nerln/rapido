# SPDX-License-Identifier: MIT
"""Disk float32 per-tile cache: an honest comparator to the cache-free incremental path.

    python -m rapido.tilecache INPUT.zarr CHECKPOINT OUTPUT.tif --cache DIR

Same tiling, Hann blending, empty-tile skip, CPU prefetch (one worker), two warmups and sync as
rapido.infer, including the same accelerated forward. Each unique non-empty raw 17x384x384
uint8 tile is stored once, as uncompressed float32 probabilities followed by a SHA-256 trailer, under
a name derived from sha256(fingerprint || raw bytes). The fingerprint covers the checkpoint hash,
all model, inference and cache sources, backend, versions and geometry, so a changed model/code/backend
never hits an old tile. Existing cache files are never overwritten or deleted; a corrupt one is an error.
"""
import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from . import infer
from .infer import TILE, STRIDE, Z0, Z1, DEPTH_IN, sync, starts, hann_weight, normalize, sha256_file, save_tiff
from .refresh import versions
DEVICE = "mps"
_PAYLOAD = TILE * TILE * 4
_DIGEST = 32


def fingerprint(checkpoint_sha, device, code_paths=None):
    """Hex digest of everything besides the raw tile that determines p."""
    here = Path(__file__).resolve()
    if code_paths is None:
        code_paths = [here.with_name(n) for n in ("reader.py", "normalize.py", "metal.py", "infer.py", "refresh.py", "tilecache.py")]
    code = [[Path(p).name, sha256_file(p)] for p in code_paths]
    meta = dict(weights=checkpoint_sha, code=code, device=device, dtype="float32", batch=1,
                forward="metal_stem", versions=versions(),
                tile=TILE, stride=STRIDE, z=[Z0, Z1], format=1)
    return hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()


class TileCache:
    def __init__(self, root, fp):
        self.root, self.fp = Path(root), fp.encode()
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, key):
        return self.root / f"{key}.f32"

    def get(self, key):
        """Verified float32 (TILE, TILE) array or None on a miss. A corrupt entry raises."""
        try:
            with open(self.path(key), "rb") as f:
                blob = f.read()
        except FileNotFoundError:
            return None
        body, digest = blob[:_PAYLOAD], blob[_PAYLOAD:]
        if len(blob) != _PAYLOAD + _DIGEST or hashlib.sha256(key.encode()+body).digest() != digest:
            raise RuntimeError(f"corrupt cache entry {self.path(key).name}; remove it manually")
        p = np.frombuffer(body, "<f4").reshape(TILE, TILE)
        return p.astype("f", copy=False)

    def put(self, key, p):
        """Write-once. An existing entry (e.g. from a duplicate tile) is left untouched."""
        body = np.ascontiguousarray(p, "<f4").tobytes()
        tmp = self.root / f".{key}.{os.getpid()}.tmp"
        with open(tmp, "xb") as f:
            f.write(body)
            f.write(hashlib.sha256(key.encode()+body).digest())
            f.flush()

        try:
            os.link(tmp, self.path(key))
        except FileExistsError:
            pass
        finally:
            os.unlink(tmp)

    def nbytes(self):
        return sum(e.stat().st_size for e in self.root.iterdir() if e.name.endswith(".f32"))


def hash_tile(cache, raw):
    """Key of a (17,384,384) view without materializing it contiguous: hash each z-plane row block."""
    h = hashlib.sha256(cache.fp)
    for plane in raw:
        h.update(np.ascontiguousarray(plane) if not plane.flags.c_contiguous else plane)
    return h.hexdigest()


def prepare(vol, y, x, cache):
    """Worker: None (empty), ('hit', key, p) or ('miss', key, normalized tensor)."""
    raw = vol[:, y:y + TILE, x:x + TILE]
    if not raw.any():
        return None
    key = hash_tile(cache, raw)
    p = cache.get(key)
    if p is not None:
        return "hit", key, p
    return "miss", key, torch.from_numpy(normalize(raw))[None, None]


@torch.inference_mode()
def blend(vol, forward, pool, cache, device):
    """Returns (uint8 map, tiles_total, computed (misses), hits)."""
    h, w = vol.shape[1:]
    tiles = [(y, x) for y in starts(h) for x in starts(w)]
    weight = hann_weight()
    total = np.zeros((h, w), "f")
    norm = np.zeros_like(total)
    computed = hits = 0
    nxt = pool.submit(prepare, vol, *tiles[0], cache)
    for i, (y, x) in enumerate(tiles):
        cur = nxt.result()
        nxt = pool.submit(prepare, vol, *tiles[i + 1], cache) if i + 1 < len(tiles) else None
        if cur is None:
            continue
        kind, key, data = cur
        if kind == "hit":
            p, hits = data, hits + 1
        else:
            p = cache.get(key)  # an identical tile may have been stored while this one was prefetched
            if p is not None:
                hits += 1
            else:
                p = forward(data.to(device)).float().cpu().numpy()[0]
                if p.shape != (TILE, TILE) or not np.isfinite(p).all():
                    raise ValueError("Invalid prediction")
                cache.put(key, p)
                computed += 1
        del cur, data
        box = np.s_[y:y + TILE, x:x + TILE]
        total[box] += weight * p
        norm[box] += weight
    out = np.zeros_like(total)
    np.divide(total, norm, out=out, where=norm > 0)
    return (np.clip(out, 0, 1) * 255).astype("u1"), len(tiles), computed, hits


def default_model(checkpoint, device):
    from .reader import load_v3
    return infer.make_forward(load_v3(checkpoint, device).eval(), False)


def run(input, checkpoint, output, cache_dir, load_model=default_model, device=DEVICE):
    out = Path(output)
    receipt_path = out.with_name(out.name + ".cache.json")
    for p in (out, receipt_path):
        if p.exists():
            raise FileExistsError(f"refusing to overwrite {p}")
    ck_sha = sha256_file(checkpoint)
    model = load_model(checkpoint, device)
    cache = TileCache(cache_dir, fingerprint(ck_sha, device))
    with torch.inference_mode():
        g = torch.Generator().manual_seed(0)
        fake = torch.randint(0, 256, (Z1 - Z0, TILE, TILE), generator=g, dtype=torch.uint8).numpy()
        for _ in range(2):
            model(torch.from_numpy(normalize(fake))[None, None].to(device)).cpu()
        sync(device)
    with ThreadPoolExecutor(max_workers=1) as pool:
        t = perf_counter()
        img, n_tiles, computed, hits = blend(infer.read_volume(input)[0], model, pool, cache, device)
        sync(device)
        save_tiff(out, img)
        seconds = perf_counter() - t
    receipt = dict(tiles_total=n_tiles, tiles_computed=computed, tiles_hits=hits,
                   seconds_zarr_to_tiff=seconds, cache_bytes=cache.nbytes(),
                   tiff_sha256=sha256_file(out), checkpoint_sha256=ck_sha)
    with open(receipt_path, "x") as f:
        json.dump(receipt, f, indent=2, allow_nan=False)
    return receipt


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m rapido.tilecache")
    ap.add_argument("input")
    ap.add_argument("checkpoint")
    ap.add_argument("output")
    ap.add_argument("--cache", required=True, help="cache directory (created if missing, reused if present)")
    a = ap.parse_args(argv)
    return run(a.input, a.checkpoint, a.output, a.cache)


if __name__ == "__main__":
    main(sys.argv[1:])
