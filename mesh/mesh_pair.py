"""Paired tifxyz surfaces -> Reader V3 ink before/after, with an incremental update.

    cd mesh && PYTHONPATH=.. python mesh_pair.py BEFORE_DIR AFTER_DIR CT_ZARR --dry-run
    cd mesh && PYTHONPATH=.. python mesh_pair.py BEFORE_DIR AFTER_DIR CT_ZARR \
        --checkpoint ../reader-v3.pth --out NEW_DIR

BEFORE_DIR and AFTER_DIR are local tifxyz folders (x.tif, y.tif, z.tif float32, -1 = invalid,
optional meta.json, no other TIFF) on the same node grid. CT_ZARR is a local, uncompressed uint8
zarr v2 level-0 array, 128^3 chunks, '/' separator. Geometry, rendering and inference come from
layout, mesh_render.Volume, mesh_ink.InkSession and rapido.infer unchanged. Nothing is fetched.
Exit codes: 0 ok, 1 a check failed, 2 refused before any output, 3 operational error (partial
output kept in NEW_DIR.partial, nothing deleted).
"""
import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import layout as L

FORMAT = "mesh_pair/2"
HERE = Path(__file__).resolve().parent
SCALE = 0.05            # tifxyz grid step of 20 level-0 voxels
PIXELS = 20             # rendered pixels per grid step (fixed by mesh_render)
CHUNK = 128
CHUNK_BYTES = CHUNK ** 3
MIN_NODES = 20          # 20 * 20 = 400 >= the 384-pixel Rapido tile
MAX_NODES = 50001       # mesh_render accepts at most 50000 cells per axis
MAX_OUTPUT_PIXELS = 2 ** 31 - 2 ** 20   # uint8 classic TIFF written and decoded by Pillow
TILE, STRIDE, PLANES = 384, 192, 17     # = rapido.infer TILE, STRIDE, Z1 - Z0 (checked before a run)
V3_SHA256 = "ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a"  # = rapido.reader pin
MID_PLANE = 8           # plane k = 8 of 0..16, offset +0.5 voxel along the normal
SPARSE_NORMALS = 0.25   # warn when more valid nodes than this lack a normal

GEOMETRY = dict(
    pixel_to_grid="pixel (r, c) samples grid position (row, col) = ((r + 0.5) / 20, (c + 0.5) / 20), "
                  "bilinear in the four corner nodes of its cell",
    last_rows_cols="the last 20 pixel rows and the last 20 pixel columns lie beyond the last cell and are 0",
    normal="n = normalize(d/dcol x d/drow), central differences on the node grid; nodes on the grid "
           "border or next to an invalid node have no normal",
    normal_per_pixel="each pixel uses the normal of its nearest corner node, not interpolated; pixels in "
                     "invalid cells or nearest a node without a normal are 0",
    planes="plane k = 0..16 is sampled at offset (k - 7.5) voxels along n, trilinear, rounded half up",
    zero="0 means both 'not rendered' and CT value 0",
)

LIMITATIONS = [
    "Same coordinate frame is not provable: only grid shape, scale metadata, volume IDs in meta.json "
    "(when both present), CT bounds and node displacement statistics are checked. Two surfaces from "
    "different volumes or transforms can pass every check.",
    "Node (i, j) is assumed to be the same parameter location in both surfaces. A re-flattened "
    "or re-parameterised revision still renders correctly but changes nearly every cell, so the "
    "update gains nothing. Grids of different size are refused.",
    "Single chart only: every valid node gets chart id 1. The normal sign follows grid order "
    "(d/dcol x d/drow); a transposed or mirrored grid reverses the order of the 17 planes, which "
    "Reader V3 depends on. Nothing detects or flips this; recto/verso is not asserted.",
    "Geometry is fixed by mesh_render (see 'geometry'): the last 20 pixel rows and columns, the "
    "one-node grid border and rings around holes render as 0, indistinguishable from CT value 0.",
    "Rendered zeros enter each tile's quantile normalisation, so opening or closing a hole changes "
    "predictions elsewhere in the same 384-pixel tile (prediction_pixels_outside_input). Not a bug.",
    "Default verification compares only the incrementally updated revised map with a full "
    "re-render and blend of the revised surface by the same compiled kernel and rapido.infer.blend. "
    "before.tif is not compared with anything. The kernel, the forward and the model are not "
    "validated against an independent sampler, reference forward, VC3D or any author image.",
    "Only x.tif, y.tif, z.tif and meta.json (format, scale, volume) are read. Folders with mask.tif "
    "or any other TIFF sidecar are refused, not interpreted.",
    "The CT is taken as given: level 0 is inferred from the store layout, content is hashed but "
    "not checked against any upstream manifest, and zero voxels are ordinary data.",
    "Ink maps are Reader V3 model outputs, not readings. No accuracy, legibility or novelty claim.",
    "Timings are single runs. The OS page cache is touched before each section but not controlled.",
]


class Refused(Exception):
    """A precondition failed. Nothing was rendered."""


def need(ok, msg):
    if not ok:
        raise Refused(msg)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).data).hexdigest()


# ---------------------------------------------------------------- tifxyz input

def _read_plane(path):
    try:
        from PIL import Image
    except ImportError:
        raise Refused("Pillow is required to read tifxyz planes")
    try:
        with Image.open(path) as im:
            need(getattr(im, "n_frames", 1) == 1, f"{path.name}: multi-page TIFF")
            need(im.mode == "F", f"{path.name}: expected a 2-D float32 image, got mode {im.mode}")
            w, h = im.size
            need(PIXELS ** 2 * h * w <= MAX_OUTPUT_PIXELS,
                 f"{path.name}: grid {h}x{w} gives more than {MAX_OUTPUT_PIXELS} output pixels")
            a = np.array(im)
    except (OSError, ValueError, Image.DecompressionBombError) as e:
        raise Refused(f"{path.name}: Pillow cannot decode this TIFF ({type(e).__name__})")
    need(a.ndim == 2 and a.dtype.kind == "f" and a.dtype.itemsize == 4,
         f"{path.name}: expected a 2-D float32 image, got {a.dtype} {a.shape}")
    return np.ascontiguousarray(a, dtype=np.float32)


def _read_meta(folder):
    p = Path(folder) / "meta.json"
    if not p.is_file():
        return None
    try:
        meta = json.loads(p.read_text())
    except ValueError:
        raise Refused("meta.json is not valid JSON")
    need(isinstance(meta, dict), "meta.json is not an object")
    need(meta.get("format", "tifxyz") == "tifxyz", "meta.json format is not tifxyz")
    return meta


def _scale_source(meta, assume_scale):
    scale = meta.get("scale") if meta else None
    if scale is not None:
        ok = (isinstance(scale, list) and len(scale) == 2 and
              all(isinstance(v, (int, float)) and not isinstance(v, bool) and abs(v - SCALE) <= 1e-6
                  for v in scale))
        need(ok, f"meta.json scale {scale!r} is not [0.05, 0.05]; this tool renders 20 voxels per step")
        return "metadata"
    need(assume_scale, "meta.json has no scale; pass --assume-scale-20 only if the grid step is 20 voxels")
    return "user flag"


@dataclass
class Surface:
    xyz: np.ndarray        # H x W x 3 float32, XYZ in level-0 voxels, invalid nodes zeroed
    ids: np.ndarray        # H x W uint8, 1 = valid
    info: dict = field(default_factory=dict)

    @property
    def mesh(self):
        return self.xyz, self.ids


def load_surface(folder, assume_scale=False):
    folder = Path(folder)
    need(folder.is_dir(), "surface folder not found")
    files = {f"{n}.tif": folder / f"{n}.tif" for n in "xyz"}
    for name, p in files.items():
        need(p.is_file(), f"{name} missing in surface folder")
    extra = sorted(p.name for p in folder.iterdir() if p.suffix.lower() in (".tif", ".tiff")
                   and p.name.lower() not in files and not p.name.startswith("._"))
    need("mask.tif" not in (n.lower() for n in extra),
         "mask.tif present: this tool does not apply masks and will not guess; "
         "copy x/y/z.tif and meta.json to a new folder only if the mask is irrelevant")
    need(not extra, f"TIFF sidecars present ({', '.join(extra)}): only x/y/z.tif are read and "
                    "sidecars are not interpreted; copy x/y/z.tif and meta.json to a new folder")
    meta = _read_meta(folder)
    if meta is not None:
        files["meta.json"] = folder / "meta.json"
    source = _scale_source(meta, assume_scale)
    planes = [_read_plane(files[f"{n}.tif"]) for n in "xyz"]
    need(planes[0].shape == planes[1].shape == planes[2].shape, "x/y/z images differ in shape")
    xyz = np.stack(planes, axis=-1)
    need(np.isfinite(xyz).all(), "non-finite coordinates (expected -1 for invalid nodes)")
    marker = xyz == -1
    valid = ~marker.any(-1)
    need(not (xyz[valid] < 0).any(), "negative coordinate on a valid node")
    zero = int((valid & (xyz == 0).all(-1)).sum())
    need(not zero, f"{zero} nodes are exactly (0, 0, 0), possibly an invalid marker from another "
                   "exporter; only -1 is accepted as invalid, re-export with -1")
    xyz[~valid] = 0
    h, w = valid.shape
    need(MIN_NODES <= min(h, w) and max(h, w) <= MAX_NODES,
         f"grid {h}x{w} outside the supported {MIN_NODES}..{MAX_NODES} nodes per axis")
    info = dict(files_sha256={k: sha256_file(p) for k, p in sorted(files.items())},
                decoded_xyz_sha256=digest(xyz), grid_hw=[h, w], valid_nodes=int(valid.sum()),
                partial_invalid_nodes=int((marker.any(-1) & ~marker.all(-1)).sum()),
                scale_source=source, median_step_voxels=_median_step(xyz, valid))
    if valid.any():
        info["bbox_xyz"] = [xyz[valid].min(0).tolist(), xyz[valid].max(0).tolist()]
    return Surface(xyz, valid.astype(np.uint8), info)


def _median_step(xyz, valid):
    steps = []
    for a, b, ok in ((xyz[:, 1:], xyz[:, :-1], valid[:, 1:] & valid[:, :-1]),
                     (xyz[1:], xyz[:-1], valid[1:] & valid[:-1])):
        steps.append(np.linalg.norm(a[ok].astype(np.float64) - b[ok], axis=1))
    s = np.concatenate(steps)
    return float(np.median(s)) if s.size else None


def _volume_check(before_dir, after_dir, warnings):
    """Refuse different meta.json volume IDs. The IDs themselves are never stored."""
    ids = [(m or {}).get("volume") for m in (_read_meta(before_dir), _read_meta(after_dir))]
    if ids[0] is not None and ids[1] is not None:
        need(ids[0] == ids[1], "before and after meta.json name different volumes")
        return "equal"
    if ids[0] is None and ids[1] is None:
        return "absent"
    warnings.append("only one meta.json names a volume; same scan not checked")
    return "one side only"


# ---------------------------------------------------------------- CT store

def open_ct(path):
    """Return (array dir, shape ZYX, .zarray sha256, level note) for a raw local level-0 array."""
    need("://" not in str(path), "CT must be a local directory, not a URL")
    root = Path(path)
    level = "array path"
    if not (root / ".zarray").is_file() and (root / "0" / ".zarray").is_file():
        root, level = root / "0", "group child '0'"
    need((root / ".zarray").is_file(), "no zarr v2 .zarray found (give the level-0 array or its group)")
    if level == "array path" and (root.parent / ".zgroup").is_file():
        need(root.name == "0", "CT array is not level 0 of its multiscale group")
    try:
        z = json.loads((root / ".zarray").read_text())
    except ValueError:
        raise Refused(".zarray is not valid JSON")
    need(z.get("zarr_format") == 2, "CT is not zarr v2")
    need(z.get("dtype") in ("|u1", "<u1", ">u1", "u1"), f"CT dtype {z.get('dtype')!r} is not uint8")
    need(z.get("compressor") is None, "CT chunks are compressed; only raw chunks can be mapped")
    need(z.get("filters") in (None, []), "CT has filters")
    need(list(z.get("chunks", [])) == [CHUNK] * 3, f"CT chunks {z.get('chunks')} are not 128^3")
    need(z.get("order", "C") == "C", "CT order is not C")
    need(z.get("dimension_separator") == "/", "CT dimension_separator is not '/'")
    shape = z.get("shape")
    need(isinstance(shape, list) and len(shape) == 3 and all(isinstance(n, int) and n > 0 for n in shape),
         "CT shape is not three positive integers")
    return root, tuple(shape), sha256_file(root / ".zarray"), level


def _physical_bytes():
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return None


def _starts(n):
    """Same tile origins as rapido.infer.starts, without importing torch (dry run)."""
    return [*range(0, n - TILE, STRIDE), n - TILE]


def estimate_bytes(hw, verify):
    """Rough process peak: slabs, cached predictions, blend buffers, images and masks, layouts, model."""
    h, w = PIXELS * hw[0], PIXELS * hw[1]
    p = h * w
    tiles = len(_starts(h)) * len(_starts(w))
    slabs = (3 if verify else 2) * PLANES * p
    per_pixel = 28 * p                  # float32 total/norm/out + clip temporaries, uint8 images, masks
    layouts = 4 * 200 * hw[0] * hw[1]   # up to four float64 layouts of ~192 B per node alive
    return int(slabs + tiles * TILE ** 2 * 4 + per_pixel + layouts + 2 ** 30)


# ---------------------------------------------------------------- preflight

@dataclass
class Plan:
    before: Surface
    after: Surface
    ct_root: Path
    ct_shape: tuple
    keys: list
    report: dict
    warnings: list


def frame_stats(a, b):
    both = (a.ids & b.ids).astype(bool)
    d = np.linalg.norm(b.xyz[both].astype(np.float64) - a.xyz[both], axis=1)
    moved = d[d > 0]
    return dict(common_valid_nodes=int(both.sum()), unchanged_nodes=int((d == 0).sum()),
                moved_nodes=int(moved.size),
                median_moved_displacement=float(np.median(moved)) if moved.size else 0.0,
                max_displacement=float(d.max()) if d.size else 0.0,
                nodes_only_before=int((a.ids.astype(bool) & ~b.ids.astype(bool)).sum()),
                nodes_only_after=int((b.ids.astype(bool) & ~a.ids.astype(bool)).sum()))


def preflight(before_dir, after_dir, ct_path, assume_scale=False, checkpoint=None, verify=True,
              max_memory=None, hash_ct=True):
    warnings = []
    before = load_surface(before_dir, assume_scale)
    after = load_surface(after_dir, assume_scale)
    need(before.ids.shape == after.ids.shape,
         f"grids differ: {before.info['grid_hw']} vs {after.info['grid_hw']}")
    volume_ids = _volume_check(before_dir, after_dir, warnings)
    pixels = PIXELS ** 2 * before.ids.size
    need(pixels <= MAX_OUTPUT_PIXELS, f"{pixels} output pixels exceed the {MAX_OUTPUT_PIXELS} limit")
    root, shape, zarray_sha, level = open_ct(ct_path)

    geos = [L.layout(*s.mesh) for s in (before, after)]
    for name, s, g in (("before", before, geos[0]), ("after", after, geos[1])):
        s.info["valid_cells"] = int(g[2].sum())
        s.info["nodes_without_normal"] = int((s.ids.astype(bool) & ~np.any(_node_normals(g), -1)).sum())
        need(s.info["valid_cells"] > 0, f"{name} surface has no renderable cell")
        if s.info["partial_invalid_nodes"]:
            warnings.append(f"{name}: {s.info['partial_invalid_nodes']} nodes had only some of x/y/z = -1; "
                            "treated as invalid")
        if s.info["nodes_without_normal"] > SPARSE_NORMALS * s.info["valid_nodes"]:
            warnings.append(f"{name}: {s.info['nodes_without_normal']} of {s.info['valid_nodes']} valid "
                            "nodes have no normal (border, holes, sparse grid); their pixels render as 0")
        step = s.info["median_step_voxels"]
        if step is not None and not 10 <= step <= 40:
            warnings.append(f"{name}: median node spacing {step:.1f} voxels is far from 20; "
                            "check the scale and the coordinate units")
    try:
        per = [L.chunk_keys([g], shape) for g in geos]
        keys = L.chunk_keys(geos, shape)
    except ValueError as e:
        raise Refused(f"trilinear support outside the CT ({e}); wrong volume or coordinate frame?")

    missing, wrong, linked = [], [], 0
    for k in keys:
        p = root / k
        if not p.is_file():
            missing.append(k)
        elif p.stat().st_size != CHUNK_BYTES:
            wrong.append(k)
        else:
            linked += p.is_symlink()
    need(not missing, f"{len(missing)} of {len(keys)} required CT chunks missing, e.g. {missing[:5]}")
    need(not wrong, f"{len(wrong)} required CT chunks are not {CHUNK_BYTES} bytes, e.g. {wrong[:5]}")

    frame = frame_stats(before, after)
    if frame["common_valid_nodes"] == 0:
        warnings.append("no node is valid in both surfaces; grid correspondence is doubtful")
    elif frame["unchanged_nodes"] == 0:
        warnings.append("no common node is unchanged: a frame shift, rescale or full re-fit is possible, "
                        "and the incremental update will likely re-render everything")
    if frame["common_valid_nodes"] and frame["unchanged_nodes"] == frame["common_valid_nodes"] and not (
            frame["nodes_only_before"] or frame["nodes_only_after"]):
        warnings.append("geometry is identical; expect zero changed pixels")

    est = estimate_bytes(before.ids.shape, verify)
    phys = _physical_bytes()
    limit = max_memory if max_memory is not None else (int(phys * 0.75) if phys else None)
    if limit is not None:
        need(est <= limit, f"estimated peak {est / 1e9:.1f} GB exceeds limit {limit / 1e9:.1f} GB; "
                           "use --no-verify, a smaller grid or --max-memory-gb")
    ck = None
    if checkpoint is not None:
        need(Path(checkpoint).is_file(), "checkpoint not found")
        ck = sha256_file(checkpoint)
        need(ck == V3_SHA256, "checkpoint is not the pinned Reader V3 weights")

    report = dict(
        format=FORMAT, checkpoint_sha256=ck,
        surfaces=dict(before=before.info, after=after.info), volume_ids=volume_ids, frame=frame,
        ct=dict(zarray_sha256=zarray_sha, shape_zyx=list(shape), level=level,
                chunks_required=len(keys), chunks_before=len(per[0]), chunks_after=len(per[1]),
                bytes_required=len(keys) * CHUNK_BYTES, symlinked_chunks=int(linked),
                chunk_keys_sha256=hashlib.sha256("\n".join(keys).encode()).hexdigest(),
                content_sha256=None),
        pixels_hw=[PIXELS * n for n in before.ids.shape], max_output_pixels=MAX_OUTPUT_PIXELS,
        geometry=GEOMETRY,
        memory=dict(estimated_peak_bytes=est, limit_bytes=limit, physical_bytes=phys),
        options=dict(verify=bool(verify), assume_scale_20=bool(assume_scale), hash_ct=bool(hash_ct)))
    return Plan(before, after, root, shape, keys, report, warnings)


def _node_normals(geo):
    """Per-node normal presence recovered from the per-cell corner normals (H x W x 3)."""
    _, nc, _ = geo
    h, w = nc.shape[0] + 1, nc.shape[1] + 1
    n = np.zeros((h, w, 3))
    n[:-1, :-1] = nc[:, :, 0]
    n[:-1, 1:] = np.where(nc[:, :, 1] != 0, nc[:, :, 1], n[:-1, 1:])
    n[1:, :-1] = np.where(nc[:, :, 2] != 0, nc[:, :, 2], n[1:, :-1])
    n[1:, 1:] = np.where(nc[:, :, 3] != 0, nc[:, :, 3], n[1:, 1:])
    return n != 0


# ---------------------------------------------------------------- environment

def runtime_problems():
    """Reasons a real MPS run cannot start in this environment ([] if none). No paths in messages."""
    problems, rapido_ok = [], False
    try:
        import torch
    except ImportError:
        torch = None
        problems.append("PyTorch is not importable")
    if torch is not None:
        if not (hasattr(torch, "mps") and hasattr(torch.mps, "compile_shader")):
            problems.append("torch.mps.compile_shader missing (rapido.metal needs PyTorch >= 2.6)")
        if not torch.backends.mps.is_available():
            problems.append("MPS is not available")
        try:
            from rapido import infer, metal, normalize, reader  # noqa: F401
        except ImportError as e:
            problems.append(f"rapido is not importable ({e.name}); run with PYTHONPATH=..")
        else:
            rapido_ok = True
            if (infer.TILE, infer.STRIDE, infer.Z1 - infer.Z0) != (TILE, STRIDE, PLANES):
                problems.append("rapido.infer tile constants differ from this tool")
    if not (HERE / "mesh_render.dylib").is_file():
        problems.append("mesh_render.dylib missing (run compile.sh)")
    else:
        try:
            import mesh_render
        except OSError:
            problems.append("mesh_render.dylib cannot be loaded (rebuild with compile.sh)")
        else:
            if Path(mesh_render.__file__).resolve().parent != HERE:
                problems.append("mesh_render is not imported from this directory")
    if Path(L.__file__).resolve().parent != HERE:
        problems.append("layout is not imported from this directory")
    if rapido_ok:
        import mesh_ink
        if Path(mesh_ink.__file__).resolve().parent != HERE:
            problems.append("mesh_ink is not imported from this directory")
    return problems


def _rapido_sibling():
    """True if the imported rapido package is ../rapido next to this directory."""
    import rapido
    return Path(rapido.__file__).resolve().parent == (HERE.parent / "rapido").resolve()


def code_hashes():
    """SHA-256 of renderer, inference and build inputs."""
    import mesh_render  # noqa: F401
    import rapido
    from rapido import infer, metal, normalize, reader  # noqa: F401
    pkg = Path(rapido.__file__).resolve().parent
    import mesh_ink
    # Some torch namespaces present synthetic __file__ values, e.g. "_classes.py".
    # Hash only actual renderer, session and Reader dependencies.
    files = {"mesh/mesh_pair.py": Path(__file__)}
    for module in (L, mesh_render, mesh_ink, rapido, infer, reader, normalize, metal):
        p = Path(module.__file__).resolve()
        if p.parent == HERE:
            files[f"mesh/{p.name}"] = p
        elif p.parent == pkg:
            files[f"rapido/{p.name}"] = p
        else:
            raise Refused("unexpected module location")
    out = {k: sha256_file(p) for k, p in sorted(files.items())}
    for name in ("mesh_render.dylib", "mesh_render.cpp", "compile.sh"):
        out[f"mesh/{name}"] = sha256_file(HERE / name) if (HERE / name).is_file() else None
    return dict(sorted(out.items()))


def _versions():
    import platform
    import PIL
    import torch
    return dict(python=platform.python_version(), numpy=np.__version__, pillow=PIL.__version__,
                torch=torch.__version__, macos=platform.mac_ver()[0], machine=platform.machine(),
                tiff_codec="Pillow")


# ---------------------------------------------------------------- run

def ct_content_sha256(root, keys):
    h = hashlib.sha256()
    for k in keys:
        h.update(k.encode() + b"\0")
        with open(root / k, "rb") as f:
            for block in iter(lambda: f.read(1 << 22), b""):
                h.update(block)
    return h.hexdigest()


def pretouch(vol):
    # One byte per 4096 of every mapped chunk, outside the clock (as in bench_mesh).
    return sum(int(a[::4096].sum(dtype=np.uint64)) for a in vol._maps)


def independent_counts(a, b):
    """Per-tile array_equal counts between an old and a new slab, independent of InkSession."""
    from rapido import infer
    c = dict(initial=0, full=0, update=0, invalidated=0, total=0)
    for y in infer.starts(a.shape[1]):
        for x in infer.starts(a.shape[2]):
            box = np.s_[:, y:y + infer.TILE, x:x + infer.TILE]
            differs = not np.array_equal(a[box], b[box])
            nonempty = bool(b[box].any())
            c["initial"] += int(a[box].any())
            c["full"] += int(nonempty)
            c["invalidated"] += int(differs)
            c["update"] += int(differs and nonempty)
            c["total"] += 1
    return c


def changed_pixels(a, b):
    out = np.zeros(a.shape[1:], bool)
    for i in range(a.shape[0]):
        out |= a[i] != b[i]
    return out


def mismatch_bytes(a, b):
    """Differing bytes between two slabs, one plane at a time (no slab-sized temporary)."""
    return sum(int(np.count_nonzero(a[i] != b[i])) for i in range(a.shape[0]))


def _read_tiff(path):
    """Decode with Pillow; the bomb guard is lifted only here, sizes are bounded in preflight."""
    from PIL import Image
    old = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = None
    try:
        with Image.open(path) as im:
            return np.asarray(im)
    finally:
        Image.MAX_IMAGE_PIXELS = old


_STAGE = "start"


def stage(s):
    global _STAGE
    _STAGE = s
    print("stage", s, flush=True)


def execute(plan, forward, out, device="mps", verify=True, hash_ct=True, label=None):
    """Initial map, incremental update and optional full check. Returns (report, ok)."""
    from mesh_ink import InkSession
    from mesh_render import Volume
    from rapido import infer

    out = Path(out)
    rep = dict(plan.report, label=label, device=device, code_sha256=code_hashes(),
               rapido_sibling=_rapido_sibling(), versions=_versions(),
               warnings=list(plan.warnings), limitations=LIMITATIONS)
    stage("map CT")
    vol = Volume(plan.ct_shape, [(tuple(map(int, k.split("/"))), plan.ct_root / k) for k in plan.keys])
    if hash_ct:
        stage("hash CT")
        rep["ct"] = dict(rep["ct"], content_sha256=ct_content_sha256(plan.ct_root, plan.keys))
    mesh0, mesh1 = plan.before.mesh, plan.after.mesh
    timing, touches = {}, []

    def clock():
        infer.sync(device)
        return time.perf_counter()

    with ThreadPoolExecutor(max_workers=1) as pool:
        stage("initial")
        touches.append(pretouch(vol))
        t0 = clock()
        geo0, slab0 = vol.full(mesh0)
        t1 = clock()
        session = InkSession(slab0, forward, pool, device)
        before = session.image
        t2 = clock()
        timing["initial"] = dict(render_s=t1 - t0, ink_s=t2 - t1, total_s=t2 - t0)
        inf = dict(initial=dict(calls=session.calls, invalidated=session.invalidated, total=session.total))

        stage("update")
        touches.append(pretouch(vol))
        t0 = clock()
        geo_t, trial, edited = vol.revise(geo0, slab0, mesh1)
        t1 = clock()
        after = session.update(trial)
        t2 = clock()
        timing["update"] = dict(render_s=t1 - t0, ink_s=t2 - t1, total_s=t2 - t0)
        inf["update"] = dict(calls=session.calls, invalidated=session.invalidated,
                             total=session.total, cache_bytes=session.cache_bytes)

        slab1 = complete = None
        if verify:
            stage("full")
            touches.append(pretouch(vol))
            t0 = clock()
            geo1, slab1 = vol.full(mesh1)
            t1 = clock()
            complete, total, calls = infer.blend(slab1, forward, pool, device)
            t2 = clock()
            timing["full"] = dict(render_s=t1 - t0, ink_s=t2 - t1, total_s=t2 - t0)
            timing["speedup_full_over_update"] = timing["full"]["total_s"] / timing["update"]["total_s"]
            inf["full"] = dict(calls=int(calls), total=int(total))

    stage("check")
    rep.update(timing=timing, inference=inf, page_checksum=touches[0],
               rss_peak_before_checks=infer.peak_rss_bytes())
    u, v = geo0[2], geo_t[2]
    rep["cells"] = dict(total=int(edited.size), rerendered=int(edited.sum()),
                        valid_before=int(u.sum()), valid_after=int(v.sum()),
                        appeared=int((v & ~u).sum()), disappeared=int((u & ~v).sum()))
    inputs = changed_pixels(slab0, trial)
    preds = before != after
    rep["diff"] = dict(input_pixels=int(inputs.sum()), prediction_pixels=int(preds.sum()),
                       prediction_pixels_outside_input=int((preds & ~inputs).sum()))
    exp = independent_counts(slab0, trial)
    rep["expected"] = exp
    checks = dict(
        ct_pages_stable=len(set(touches)) == 1,
        chunks_mapped=len(vol._maps) == len(plan.keys),
        initial_calls=inf["initial"]["calls"] == exp["initial"],
        update_invalidated=inf["update"]["invalidated"] == exp["invalidated"],
        update_calls=inf["update"]["calls"] == exp["update"],
        tile_total=inf["initial"]["total"] == exp["total"])
    if verify:
        rep["diff"]["slab_mismatch_bytes"] = mismatch_bytes(trial, slab1)
        rep["diff"]["map_mismatch_pixels"] = int(np.count_nonzero(after != complete))
        checks.update(slab_equal=rep["diff"]["slab_mismatch_bytes"] == 0,
                      map_equal=rep["diff"]["map_mismatch_pixels"] == 0,
                      full_calls=inf["full"]["calls"] == independent_counts(slab0, slab1)["full"],
                      full_total=inf["full"]["total"] == exp["total"])
    if not rep["diff"]["input_pixels"]:
        rep["warnings"].append("no rendered input pixel changed")
    rep["checksums"] = dict(initial=dict(slab=digest(slab0), image=digest(before)),
                            update=dict(slab=digest(trial), image=digest(after)))
    if verify:
        rep["checksums"]["full"] = dict(slab=digest(slab1), image=digest(complete))

    stage("write")
    images = [("before.tif", before), ("after.tif", after), ("ct_before_mid.tif", slab0[MID_PLANE]),
              ("ct_after_mid.tif", trial[MID_PLANE]), ("changed_input.tif", inputs.astype(np.uint8) * 255)]
    if verify and not checks["map_equal"]:
        images.append(("after_full.tif", complete))
    rep["outputs"] = {}
    for name, img in images:
        path = out / name
        infer.save_tiff(path, img)
        restored = _read_tiff(path)
        checks[f"roundtrip_{name}"] = bool(np.array_equal(restored, img))
        rep["outputs"][name] = dict(sha256=sha256_file(path), decoded_sha256=digest(restored),
                                    shape=list(img.shape))
    ok = all(checks.values())
    rep.update(checks=checks, verified=bool(verify and ok), ok=ok,
               rss_peak=infer.peak_rss_bytes())
    with (out / "report.json").open("x") as f:
        f.write(json.dumps(rep, indent=2, allow_nan=False) + "\n")
    return rep, ok


def load_forward(checkpoint, device="mps"):
    import torch
    from rapido import infer
    model = infer.load_v3(checkpoint, device)   # re-verifies the pinned SHA-256
    forward = infer.make_forward(model, False)
    with torch.inference_mode():
        rng = np.random.default_rng(42)
        for _ in range(2):
            a = rng.integers(0, 256, (infer.Z1 - infer.Z0, infer.TILE, infer.TILE), dtype=np.uint8)
            forward(infer.prepare(a, 0, 0).to(device)).cpu()
    infer.sync(device)
    return forward


# ---------------------------------------------------------------- CLI

def summary(plan):
    r = plan.report
    lines = []
    for name in ("before", "after"):
        s = r["surfaces"][name]
        lines.append(f"{name}: grid {s['grid_hw'][0]}x{s['grid_hw'][1]}, {s['valid_nodes']} valid nodes, "
                     f"{s['valid_cells']} cells, {s['nodes_without_normal']} nodes without normal, "
                     f"scale from {s['scale_source']}, median step {s['median_step_voxels']}")
    f, c = r["frame"], r["ct"]
    lines.append(f"frame: {f['common_valid_nodes']} common nodes, {f['unchanged_nodes']} unchanged, "
                 f"median move {f['median_moved_displacement']:.3f} vx, max {f['max_displacement']:.3f} vx, "
                 f"volume IDs {r['volume_ids']}")
    lines.append(f"CT: shape {c['shape_zyx']} ({c['level']}), {c['chunks_required']} chunks present "
                 f"({c['bytes_required'] / 1e9:.2f} GB)")
    lines.append(f"output: {r['pixels_hw'][0]}x{r['pixels_hw'][1]} px, estimated peak "
                 f"{r['memory']['estimated_peak_bytes'] / 1e9:.1f} GB")
    lines.append(f"checkpoint: {'pinned Reader V3' if r['checkpoint_sha256'] else 'not checked'}")
    lines += [f"WARNING: {w}" for w in plan.warnings]
    lines += ["limitations:"] + [f"  - {t}" for t in LIMITATIONS]
    return "\n".join(lines)


def _inside(path, root):
    path, root = Path(path).resolve(), Path(root).resolve()
    return path == root or root in path.parents


def _write_error(staging, exc):
    err = dict(format=FORMAT, ok=False, verified=False,
               error=dict(stage=_STAGE, type=type(exc).__name__))  # no message: it may hold paths
    try:
        with (staging / "error.json").open("x") as f:
            f.write(json.dumps(err, indent=2) + "\n")
    except OSError:
        pass


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mesh_pair.py", description=__doc__.split("\n")[0])
    ap.add_argument("before", help="earlier tifxyz folder")
    ap.add_argument("after", help="revised tifxyz folder on the same grid")
    ap.add_argument("ct", help="local raw uint8 zarr v2 level-0 array (or its group)")
    ap.add_argument("--checkpoint", help="pinned Reader V3 weights (required unless --dry-run)")
    ap.add_argument("--out", help="new output directory (must not exist)")
    ap.add_argument("--dry-run", action="store_true",
                    help="data preflight only, no rendering, writes nothing; reports if a run could start here")
    ap.add_argument("--no-verify", action="store_true", help="skip the full re-render and blend check")
    ap.add_argument("--assume-scale-20", action="store_true",
                    help="accept surfaces without a scale in meta.json as 20 voxels per step")
    ap.add_argument("--no-ct-hash", action="store_true", help="skip hashing required CT chunk contents")
    ap.add_argument("--max-memory-gb", type=float, help="refuse above this estimate (default 75%% of RAM)")
    ap.add_argument("--label", help="free text stored in report.json (no paths are stored)")
    a = ap.parse_args(argv)
    verify = not a.no_verify
    try:
        if not a.dry_run:
            need(a.checkpoint, "--checkpoint is required unless --dry-run")
            need(a.out, "--out is required unless --dry-run")
            out = Path(a.out)
            staging = out.with_name(out.name + ".partial")
            need(not out.exists(), "output directory already exists")
            need(not staging.exists(), "a .partial directory from an earlier run exists; choose another --out")
            need(out.parent.is_dir(), "parent of the output directory does not exist")
            need(not any(_inside(out, p) for p in (a.before, a.after, a.ct)),
                 "--out is inside an input folder or the CT store")
        problems = runtime_problems()
        if not a.dry_run:
            need(not problems, "cannot run here: " + "; ".join(problems))
        plan = preflight(a.before, a.after, a.ct, a.assume_scale_20, a.checkpoint, verify,
                         None if a.max_memory_gb is None else int(a.max_memory_gb * 1e9),
                         not a.no_ct_hash)
        print(summary(plan), flush=True)
        if not problems and not _rapido_sibling():
            print("WARNING: rapido is not imported from ../rapido; code_sha256 hashes what was imported",
                  flush=True)
        if a.dry_run:
            print(json.dumps(dict(plan.report, warnings=plan.warnings, runtime_problems=problems),
                             indent=2, allow_nan=False))
            print("dry run: data preflight passed, nothing rendered or written", flush=True)
            print("runnable here: yes" if not problems else
                  "runnable here: NO (" + "; ".join(problems) + ")", flush=True)
            return 0
        try:
            staging.mkdir()
        except FileExistsError:
            raise Refused("a .partial directory appeared concurrently; choose another --out")
    except Refused as e:
        print(f"REFUSED: {e}", file=sys.stderr, flush=True)
        return 2
    try:
        stage("load model")
        forward = load_forward(a.checkpoint, "mps")
        rep, ok = execute(plan, forward, staging, "mps", verify, not a.no_ct_hash, a.label)
    except Exception as e:
        traceback.print_exc()
        _write_error(staging, e)
        print(f"ERROR in stage '{_STAGE}' ({type(e).__name__}); partial output kept in {staging.name}",
              file=sys.stderr, flush=True)
        return 3
    if out.exists():   # never replace something that appeared during the run
        print(f"ERROR: {out.name} appeared during the run; results kept in {staging.name}",
              file=sys.stderr, flush=True)
        return 3
    try:
        os.rename(staging, out)
    except OSError as e:
        print(f"ERROR: could not rename {staging.name} ({type(e).__name__}); results kept there",
              file=sys.stderr, flush=True)
        return 3
    t = rep["timing"]
    print(f"update {t['update']['total_s']:.2f} s, calls {rep['inference']['update']['calls']}, "
          f"input px {rep['diff']['input_pixels']}, prediction px {rep['diff']['prediction_pixels']}")
    if verify:
        print(f"full {t['full']['total_s']:.2f} s, speedup {t['speedup_full_over_update']:.2f}x, "
              f"slab equal {rep['checks']['slab_equal']}, map equal {rep['checks']['map_equal']}")
    failed = [k for k, v in rep["checks"].items() if not v]
    print("FAILED checks: " + ", ".join(failed) if failed else
          ("verified" if verify else "done (not verified against a full run)"), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
