"""Local metadata checks and freeze for the Rapido Focus trial (PLAN.md).

    PYTHONPATH=REPO:REPO/mesh python lock.py REPO DATA CHECKPOINT [--freeze]

Run from the evidence folder WORK (this file's folder, outside REPO). Reads no CT block, loads no
model, imports only mesh_inputs and layout from REPO. Images: raw SHA-256 and decoded digest only.
Records logical names (REPO/..., DATA/..., CHECKPOINT), never local paths. Without --freeze it
prints the record; with --freeze it writes WORK/frozen.json exclusively. Any failed check refuses.
"""
import argparse
import hashlib
import importlib
import importlib.metadata as md
import json
import os
import platform
from collections import OrderedDict
from decimal import Decimal
from fractions import Fraction
from math import floor
from pathlib import Path

import numpy as np
from PIL import Image

WORK = Path(__file__).resolve().parent
TILE, STRIDE, PX, SIDE, CHUNK, LRU = 384, 192, 20, 640, 128, 512
DYLIB = "3ffa9f2f8fa2deedfd320cba26b1a204bb96c5b0ab2ea0276e6258c5e7e0c1ce"
LETTERS = "d431a5db05dccc811d2fbf5205c1c068c9121a46d7a676ef1967f4c192d3aad1"
CHECKPOINT = "ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a"
VERSIONS = dict(python="3.12.9", torch="2.15.0", numpy="2.5.4", zarr="3.4.2", pillow="13.0.0",
                macos="27.3", machine="arm64")
WORK_FILES = ["PLAN.md", "letters343.json", "lock.py", "run.zsh", "audit.py"]
REQUIRED = ["mesh/focus.py", "mesh/layout.py", "mesh/mesh_inputs.py", "mesh/mesh_render.py",
            "mesh/mesh_render.cpp", "mesh/mesh_render.dylib", "rapido/infer.py"]
BOX306 = [114, 248, 170, 389]  # saved changed-node box, y0 x0 y1 x1 in cells, half-open
STARTS = {  # frozen (x, y) window starts in PLAN.md order, before the extra return
    "343": [(4897, 549), (4549, 578), (4373, 644), (4018, 665), (3404, 698), (2803, 776),
            (2445, 825), (1927, 960), (1492, 976), (1180, 1015), (945, 1064), (771, 975),
            (516, 1062), (2626, 1456), (2276, 1546), (1916, 1545), (1637, 1566), (1413, 1489)],
    "306": [(5110, 2240), (6050, 2240), (6990, 2240), (6990, 2800), (6050, 2800), (5110, 2800)],
}


def need(ok, what):
    if not ok:
        raise SystemExit(f"REFUSE: {what}")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).data).hexdigest()


def list_sha(keys):
    return hashlib.sha256("\n".join(keys).encode()).hexdigest()


def starts(n):
    return [*range(0, n - TILE, STRIDE), n - TILE]


def pin_code(repo):
    files = [p for d, exts in (("mesh", ("py", "cpp", "dylib", "sh")), ("rapido", ("py",)))
             for e in exts for p in (repo / d).glob(f"*.{e}")]
    need(all(p.is_file() and not p.is_symlink() for p in files), "code files must be regular files")
    pins = {p.relative_to(repo).as_posix(): sha(p) for p in sorted(files)}
    need(not set(REQUIRED) - set(pins), f"missing code: {sorted(set(REQUIRED) - set(pins))}")
    dylibs = [k for k in pins if k.endswith(".dylib")]
    need(dylibs == ["mesh/mesh_render.dylib"] and pins[dylibs[0]] == DYLIB, "dylib set or hash")
    need(b"fresh_empty_origins" in (repo / "mesh/focus.py").read_bytes(), "focus.py lacks fresh_empty_origins")
    return {f"REPO/{k}": v for k, v in pins.items()}


def environment():
    def version(name):
        try:
            return md.version(name)
        except md.PackageNotFoundError:
            return None
    env = dict(python=platform.python_version(), torch=version("torch"), numpy=version("numpy"),
               zarr=version("zarr"), pillow=version("pillow"), macos=platform.mac_ver()[0],
               machine=platform.machine())
    need(env == VERSIONS and np.__version__ == VERSIONS["numpy"], f"environment {env}")
    return env


def centres(key, ids_shape):
    if key == "343":
        doc = json.loads((WORK / "letters343.json").read_text(), parse_float=Decimal)
        sites = doc["letters"]
        need(doc["frame"] == "raw" and [s["id"] for s in sites] == list(range(1, 19)), "letters343 ids/frame")
        out = []
        for s in sites:
            x0, y0, x1, y1 = s["box"]
            need(x0 < x1 and y0 < y1, f"box order, site {s['id']}")
            out.append((floor((x0 + x1) / 2), floor((y0 + y1) / 2)))  # exact decimal midpoint
        return out
    y0, x0, y1, x1 = (v * PX for v in BOX306)
    cx = [floor(x0 + Fraction(k, 6) * (x1 - x0)) for k in (1, 3, 5)]
    top, bottom = (floor(y0 + Fraction(k, 4) * (y1 - y0)) for k in (1, 3))
    return [(x, top) for x in cx] + [(x, bottom) for x in reversed(cx)]


def tiles_of(x, y, H, W):
    rows = [t for t in starts(H) if t < y + SIDE and t + TILE > y]
    cols = [t for t in starts(W) if t < x + SIDE and t + TILE > x]
    return [(r, c) for r in rows for c in cols]


def support_keys(layout, geo, tiles, shape):
    """Conservative CT keys for a cold render of `tiles` (cells under them, global layout)."""
    if not tiles:
        return []
    c, nc, valid = geo
    selected = np.zeros(valid.shape, bool)
    for tile in tiles:
        r0, r1, c0, c1 = (v for a, t in enumerate(tile)
                          for v in (t // PX, min((t + TILE - 1) // PX, valid.shape[a] - 1) + 1))
        selected[r0:r1, c0:c1] = True
    cells = selected & valid
    return sorted(layout.chunk_keys([(c, nc, cells)], shape)) if cells.any() else []


def subject(key, data, score, ckpt, layout, mesh_inputs):
    run = data / "run"
    fixtures = {}
    rep_name = f"{key}.json"
    fixtures[f"DATA/run/{rep_name}"] = sha(run / rep_name)
    need(fixtures[f"DATA/run/{rep_name}"] == score["reports"][rep_name], f"{rep_name} vs score.json")
    rep = json.loads((run / rep_name).read_bytes())
    need(rep["key"] == key and rep["freeze_sha256"] == score["freeze_sha256"] and rep["checkpoint"] == ckpt,
         f"{rep_name} identity")
    need(all(rep["versions"][k] == v for k, v in VERSIONS.items()), f"{rep_name} versions")
    decoded = {}
    for tag in ("after", "ct1"):
        name = f"{key}.{tag}.tif"
        fixtures[f"DATA/run/{name}"] = sha(run / name)
        need(fixtures[f"DATA/run/{name}"] == rep["tiffs"][name], f"{name} vs report")
        with Image.open(run / name) as im:
            need(im.format == "TIFF", name)
            a = np.asarray(im)
        need(a.dtype == np.uint8 and list(a.shape) == rep["pixel_shape"], f"{name} dtype/shape")
        decoded[tag] = digest(a)
        del a
    sums = rep["checksums"]
    need(decoded["after"] == sums["full"]["image"] == sums["update"]["image"], f"{key}.after.tif decoded digest")

    pair = mesh_inputs.load_pair(key, data)  # checks source sizes, hashes and geometry hashes
    xyz, ids = pair[1]
    geo_rep = rep["geometry"]
    need(list(ids.shape) == geo_rep["shape"] and digest(ids) == geo_rep["states"][1]["id_sha256"], f"{key} geometry")
    H, W = PX * ids.shape[0], PX * ids.shape[1]
    need([H, W] == rep["pixel_shape"], f"{key} pixel shape")
    if key == "306":
        need(geo_rep["box_yxyx_exclusive"] == BOX306, "306 changed-node box")

    zarray = data / "ct" / key / ".zarray"
    fixtures[f"DATA/ct/{key}/.zarray"] = sha(zarray)
    shape = json.loads(zarray.read_bytes())["shape"]
    fixtures[f"DATA/{key}-ct.json"] = sha(data / f"{key}-ct.json")
    inventory = json.loads((data / f"{key}-ct.json").read_bytes())
    both = layout.chunk_keys([layout.layout(*s) for s in pair], shape)
    need([r["path"] for r in inventory] == [f"ct/{key}/{k}" for k in both] and len(both) == rep["chunks"],
         f"{key} inventory")
    need(all(r["bytes"] == CHUNK ** 3 and r["zero_fill"] is False for r in inventory), f"{key} inventory rows")
    geo = layout.layout(xyz, ids)
    revised = layout.chunk_keys([geo], shape)
    need(set(revised) <= set(both), f"{key} revised keys outside inventory")
    for k in revised:  # metadata only: presence and size, no block read
        p = data / "ct" / key / k
        need(p.is_file() and not p.is_symlink() and p.stat().st_size == CHUNK ** 3, f"{key} CT chunk {k}")

    found = centres(key, ids.shape)
    views = [(min(max(cx - SIDE // 2, 0), W - SIDE), min(max(cy - SIDE // 2, 0), H - SIDE)) for cx, cy in found]
    need(views == STARTS[key], f"{key} starts differ from PLAN.md: {views}")
    need(all(v == (cx - SIDE // 2, cy - SIDE // 2) for v, (cx, cy) in zip(views, found)), f"{key} clamped window")
    cells = geo[2]
    on_valid = [bool(cy // PX < cells.shape[0] and cx // PX < cells.shape[1] and cells[cy // PX, cx // PX])
                for cx, cy in found]

    cache, reads, fetched = OrderedDict(), [], set()
    for i, (x, y) in enumerate(views + views[:1]):
        tiles = tiles_of(x, y, H, W)
        missing = [t for t in tiles if t not in cache]
        needed = support_keys(layout, geo, missing, shape)
        for t in tiles:
            cache[t] = True
            cache.move_to_end(t)
        while len(cache) > LRU:
            cache.popitem(last=False)
        if i < len(views):
            fetched.update(needed)
        reads.append(dict(x=x, y=y, w=SIDE, h=SIDE, ret=i == len(views), tiles=[list(t) for t in tiles],
                          hits=len(tiles) - len(missing), cold_keys=len(support_keys(layout, geo, tiles, shape)),
                          needed_keys=len(needed), needed_sha256=list_sha(needed)))
    need(reads[-1]["hits"] == len(reads[-1]["tiles"]) and reads[-1]["needed_keys"] == 0, f"{key} return not cached")

    cover = np.zeros((H, W), bool)
    for x, y in views:
        cover[y:y + SIDE, x:x + SIDE] = True
    y0, x0, y1, x1 = (v * PX for v in geo_rep["box_yxyx_exclusive"])
    full_calls = rep["full"]["calls"]
    first, requested = reads[0], reads[:-1]
    unique_tiles = len({tuple(t) for r in requested for t in r["tiles"]})
    forecast = dict(
        full_calls=full_calls, revised_keys=len(revised),
        first_tiles=len(first["tiles"]), first_keys=first["cold_keys"],
        requested_tiles=sum(len(r["tiles"]) for r in requested), unique_tiles=unique_tiles,
        unique_keys=len(fetched),
        calls_first_below_25pct=len(first["tiles"]) < 0.25 * full_calls,  # calls <= tiles: by construction
        calls_total_below_full=unique_tiles < full_calls,
        keys_first_below_25pct=first["cold_keys"] < 0.25 * len(revised),  # geometric forecast
        keys_total_below_full=len(fetched) < len(revised))
    return fixtures, dict(
        pixel_hw=[H, W], ct_shape=shape, after_decoded_sha256=decoded["after"], ct1_decoded_sha256=decoded["ct1"],
        inventory_keys=len(both), inventory_sha256=list_sha(both),
        revised_keys=len(revised), revised_sha256=list_sha(revised),
        centres_xy=[list(c) for c in found], centres_on_valid_cells=sum(on_valid), on_valid=on_valid,
        reads=reads, unique_pixels=int(cover.sum()), changed_box_pixels=(y1 - y0) * (x1 - x0),
        changed_box_covered=int(cover[y0:y1, x0:x1].sum()), forecast=forecast)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("repo", type=Path)
    ap.add_argument("data", type=Path)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--freeze", action="store_true")
    a = ap.parse_args()
    repo, data = a.repo.resolve(), a.data.resolve()
    for name in ("results", "frozen.json"):
        need(not os.path.lexists(WORK / name), f"WORK/{name} already exists")
    need(repo != WORK and repo not in WORK.parents and WORK not in repo.parents, "WORK must be outside REPO")
    work = {name: sha(WORK / name) for name in WORK_FILES}
    need(work["letters343.json"] == LETTERS, "letters343.json digest")
    code = pin_code(repo)
    env = environment()
    ckpt = sha(a.checkpoint)
    need(ckpt == CHECKPOINT, "checkpoint digest")

    modules = [importlib.import_module(m) for m in ("layout", "mesh_inputs")]
    for m in modules:
        need(Path(m.__file__).resolve() == repo / "mesh" / f"{m.__name__}.py", f"{m.__name__} not imported from REPO/mesh")
    layout, mesh_inputs = modules

    fixtures = {"DATA/run/score.json": sha(data / "run/score.json"), "DATA/sources.json": sha(data / "sources.json")}
    score = json.loads((data / "run/score.json").read_bytes())
    score = dict(reports=score["reports"], freeze_sha256=score["freeze_sha256"])  # nothing else is read
    subjects = {}
    for key in ("306", "343"):
        fx, subjects[key] = subject(key, data, score, ckpt, layout, mesh_inputs)
        fixtures.update(fx)

    need(work == {name: sha(WORK / name) for name in WORK_FILES} and code == pin_code(repo), "files changed during lock")
    record = dict(protocol="PLAN.md", work=work, code=code, checkpoint=dict(name="CHECKPOINT", sha256=ckpt),
                  fixtures=fixtures, versions=env, lru=LRU, view=SIDE, subjects=subjects)
    text = json.dumps(record, indent=1, sort_keys=True) + "\n"
    if a.freeze:
        with open(WORK / "frozen.json", "x") as f:
            f.write(text)
        print("frozen", hashlib.sha256(text.encode()).hexdigest())
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
