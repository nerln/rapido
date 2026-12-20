"""Same-device exactness check of focus.Focus with the pinned Reader V3 on synthetic data.

    cd mesh && sh build_focus.sh
    PYTHONPATH=.. python focus_device.py --device cuda --checkpoint V3.pt --out NEW.json

One deterministic synthetic mesh (30x34 nodes, 20 px per cell -> 600x680 px) and one
deterministic integer CT are built once. On the selected device, the original
Volume.full + rapido.infer.blend reference is compared byte for byte with three Focus
requests (cold, moving/overlapping to the global flush column, return). Both sides use the
same forward: the Metal stem on MPS, the reference model(x) on cpu/cuda. Weights only via
infer.load_v3. No real scroll, no network, no subprocess, no timing. Preregistered rules
are in DEVICE.md. The output must not exist and is reserved at start-up; nothing is retried.
On MPS the result is a smoke test only (no deterministic mode).
"""
import argparse
import hashlib
import importlib
import json
import os
import platform
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

SCHEMA = 1
NODES = (30, 34)                       # mesh rows, cols
PIXELS = 20                            # rendered pixels per cell
HEIGHT, WIDTH = PIXELS * NODES[0], PIXELS * NODES[1]     # 600, 680
CT_SHAPE = (192, 288, 320)             # z, y, x
CHUNK = 128
MID = 8                                # center plane of the 17-plane slab
TILE = 384
A = (0, 0, 180, 180)                   # x, y, w, h
B = (120, 40, 560, 140)                # overlaps A, ends on the right edge (flush column)
REQUESTS = (("A_cold", A), ("B_move_overlap_flush", B), ("C_return", A))
EXPECT = {                             # preregistered: tiles, hits, calls, fetch calls
    "A_cold": dict(tiles=[[0, 0]], hits=0, calls=1, fetches=1),
    "B_move_overlap_flush": dict(tiles=[[0, 0], [0, 192], [0, 296]], hits=1, calls=2, fetches=1),
    "C_return": dict(tiles=[[0, 0]], hits=1, calls=0, fetches=0),
}
ROW_STARTS, COL_STARTS = [0, 192, 216], [0, 192, 296]


# ------------------------------------------------------------------ synthetic inputs

def make_mesh():
    """One valid chart. Only + and * in float64, so the float32 result is platform independent."""
    i, j = np.mgrid[:NODES[0], :NODES[1]].astype(np.float64)
    x = 20 + 8 * j + 0.1 * i
    y = 20 + 8 * i + 0.1 * j
    z = 150 + 0.3 * j - 0.2 * i + 0.01 * (j - 16.5) * (j - 16.5) - 0.01 * (i - 14.5) * (i - 14.5)
    xyz = np.ascontiguousarray(np.stack([x, y, z], -1).astype(np.float32))
    return xyz, np.ones(NODES, np.uint8)


def _tri(t, p):
    return np.abs(t % (2 * p) - p)


def make_ct():
    """Integer-only texture, sheet band and checker 'ink': identical bytes on every platform."""
    nz, ny, nx = CT_SHAPE
    y = np.arange(ny, dtype=np.int64)[:, None]
    x = np.arange(nx, dtype=np.int64)[None, :]
    yu, xu = y.astype(np.uint64), x.astype(np.uint64)
    checker = ((x // 24 + y // 24) % 2) * 30
    ct = np.empty(CT_SHAPE, np.uint8)
    for z in range(nz):
        h = (xu * np.uint64(0x9E3779B1)) ^ (yu * np.uint64(0x85EBCA77)) ^ np.uint64((z * 0xC2B2AE3D) & 0xFFFFFFFF)
        h ^= h >> np.uint64(13)
        h = (h * np.uint64(0x27D4EB2F)) & np.uint64(0xFFFFFFFF)
        noise = (h >> np.uint64(24)).astype(np.int64) % 41
        v = 50 + 2 * _tri(x + 2 * y + 3 * z, 37) + _tri(3 * x - y + (z * z) % 97, 23) + noise
        if 146 <= z <= 158:
            v = v + 40
        if 150 <= z <= 154:
            v = v - checker
        ct[z] = np.clip(v, 0, 255)
    return ct


def to_chunks(ct):
    full = np.pad(ct, [(0, -n % CHUNK) for n in ct.shape])
    out = {}
    for idx in np.ndindex(*(n // CHUNK for n in full.shape)):
        block = np.ascontiguousarray(full[tuple(slice(k * CHUNK, (k + 1) * CHUNK) for k in idx)])
        block.flags.writeable = False
        out["/".join(map(str, idx))] = block
    return out


# ------------------------------------------------------------------ counters

class Provider:
    """CT chunk provider with its own call log, independent of Focus statistics."""

    def __init__(self, chunks):
        self.chunks, self.calls = chunks, []

    def __call__(self, keys):
        self.calls.append(list(keys))
        return {k: self.chunks[k] for k in keys}


class Counted:
    """Forward wrapper with its own call counter."""

    def __init__(self, fn):
        self.fn, self.calls = fn, 0

    def __call__(self, x):
        self.calls += 1
        return self.fn(x)


# ------------------------------------------------------------------ helpers

def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def compare(got, want):
    if got.shape != want.shape or got.dtype != want.dtype:
        return dict(equal=False, mismatched_pixels=None, max_abs_diff=None)
    d = np.abs(got.astype(np.int16) - want.astype(np.int16))
    return dict(equal=bool(np.array_equal(got, want)), mismatched_pixels=int((d > 0).sum()),
                max_abs_diff=int(d.max()))


def release(v):
    m = re.match(r"(\d+)\.(\d+)", str(v))
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


def configure(torch, device):
    s = {}
    if device in ("cpu", "cuda"):
        torch.use_deterministic_algorithms(True)
    if device == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        mm, conv = torch.backends.cuda.matmul, getattr(torch.backends.cudnn, "conv", None)
        if hasattr(mm, "fp32_precision") and conv is not None and hasattr(conv, "fp32_precision"):
            mm.fp32_precision = "ieee"
            conv.fp32_precision = "ieee"
            s["fp32_precision"] = dict(cuda_matmul=mm.fp32_precision, cudnn_conv=conv.fp32_precision)
        else:
            mm.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            s["allow_tf32"] = dict(cuda_matmul=False, cudnn=False)
        s.update(cudnn_benchmark=torch.backends.cudnn.benchmark,
                 cudnn_deterministic=torch.backends.cudnn.deterministic,
                 cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"))
    s.update(deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
             torch_threads=torch.get_num_threads(), inference_mode=True, batch=1, dtype="float32",
             forward="metal_stem + network (MPS)" if device == "mps" else "reference model(x)")
    return s


def hardware(torch, device):
    hw = dict(system=platform.system(), kernel=platform.release(), machine=platform.machine(),
              logical_cpus=os.cpu_count(), wsl2="microsoft" in platform.release().lower())
    cpu = platform.processor() or None
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as f:
                cpu = next((l.split(":", 1)[1].strip() for l in f if l.startswith("model name")), cpu)
        except OSError:
            pass
        try:
            rel = platform.freedesktop_os_release()
            hw["distribution"] = dict(name=rel.get("NAME"), version_id=rel.get("VERSION_ID"))
        except OSError:
            pass
    if sys.platform == "darwin":
        hw["macos"] = platform.mac_ver()[0]
    hw["cpu"] = cpu
    try:
        hw["memory_bytes"] = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        pass
    if device == "cuda":
        p = torch.cuda.get_device_properties(0)
        hw["cuda_device"] = dict(index=0, count=torch.cuda.device_count(), name=p.name,
                                 capability=f"{p.major}.{p.minor}", total_memory_bytes=int(p.total_memory),
                                 multiprocessors=int(p.multi_processor_count))
    if device == "mps":
        hw["mps"] = dict(available=torch.backends.mps.is_available(), built=torch.backends.mps.is_built())
    return hw


def optional_version(name):
    """Reporting only: this check does not use pillow or scipy, so a missing one is recorded as null."""
    try:
        return str(importlib.import_module(name).__version__)
    except Exception:
        return None


def versions(torch):
    v = dict(python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__,
             pillow=optional_version("PIL"), scipy=optional_version("scipy"), torch_cuda=torch.version.cuda)
    if torch.cuda.is_available():
        v["cudnn"] = torch.backends.cudnn.version()
    return v


def arch_support(arch_list, major, minor):
    """Whether a torch CUDA arch list can run capability major.minor.

    Accepts sm_75 / compute_75 / 7.5 / 75 spellings (any case, arch-specific suffixes such as sm_90a).
    sm_XY runs on the same major with minor >= Y; compute_XY (PTX) runs on any capability >= X.Y;
    suffixed entries only on exactly X.Y. Returns True, False, or None when an entry is unrecognised
    (then the list is recorded but never used to reject).
    """
    ok, unknown = False, not arch_list               # an empty list proves nothing: record, don't reject
    for entry in arch_list:
        m = re.fullmatch(r"(sm|compute)?_?(\d+?)\.?(\d)([a-z]?)", str(entry).strip().lower())
        if not m:
            unknown = True
            continue
        kind, M, n, suffix = m.group(1) or "sm", int(m.group(2)), int(m.group(3)), m.group(4)
        if suffix:
            ok |= (M, n) == (major, minor)
        elif kind == "compute":
            ok |= (M, n) <= (major, minor)
        else:
            ok |= M == major and n <= minor
    return True if ok else None if unknown else False


# ------------------------------------------------------------------ main

def main(argv=None):
    ap = argparse.ArgumentParser(prog="focus_device.py", description=__doc__.split("\n")[0])
    ap.add_argument("--device", required=True, choices=("cpu", "cuda", "mps"))
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path, help="new JSON file, never overwritten")
    a = ap.parse_args(argv)
    if os.path.lexists(a.out):
        ap.error("refusing an existing output")
    if not a.out.parent.is_dir():
        ap.error("output directory does not exist")
    if sys.version_info < (3, 12):
        ap.error("Python 3.12 or later required")
    try:
        out = open(a.out, "x", encoding="utf-8")     # reserved now, written once at the end
    except FileExistsError:
        ap.error("refusing an existing output")
    except OSError as e:
        ap.error(f"cannot create output ({e.strerror})")   # no path in the message
    with out:
        return run(ap, a, out)


def run(ap, a, out):
    if a.device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # before any CUDA initialisation
    import torch
    if release(torch.__version__) < (2, 12):
        ap.error("torch 2.12 or later required")
    if a.device == "cuda" and not torch.cuda.is_available():
        ap.error("CUDA unavailable")
    if a.device == "mps" and not torch.backends.mps.is_available():
        ap.error("MPS unavailable")
    cuda_arch = None
    if a.device == "cuda":
        major, minor = torch.cuda.get_device_capability(0)
        arch_list = [str(x) for x in torch.cuda.get_arch_list()]
        supported = arch_support(arch_list, major, minor)
        cuda_arch = dict(torch_arch_list=arch_list, capability=f"{major}.{minor}", supported=supported)
        if supported is False:
            ap.error(f"this torch build has no kernels for the GPU's compute capability {major}.{minor} "
                     f"(arch list: {', '.join(arch_list)}); install a torch CUDA build whose "
                     f"arch list includes sm_{major}{minor}, then run once")
    settings = configure(torch, a.device)
    # Collected before any comparison, so a reporting problem cannot lose the single run.
    hw, vers = hardware(torch, a.device), versions(torch)
    if cuda_arch is not None:
        hw["cuda_device"]["arch"] = cuda_arch
    scope = ("smoke test only: MPS has no deterministic mode, so an R5 mismatch cannot be told apart "
             "from MPS noise; the CPU run is the only deterministic Mac reference"
             if a.device == "mps" else "deterministic same-device check")

    from focus import Focus
    from layout import chunk_keys
    from mesh_render import Volume
    from rapido import infer
    cuda = a.device == "cuda"

    # Inputs, built once.
    xyz, ids = make_mesh()
    ct = make_ct()
    chunks = to_chunks(ct)
    inputs = dict(nodes=list(NODES), pixels_hw=[HEIGHT, WIDTH], ct_zyx=list(CT_SHAPE), chunks=len(chunks),
                  mesh_xyz_sha256=sha(xyz), mesh_ids_sha256=sha(ids), ct_sha256=sha(ct))
    del ct

    model = infer.load_v3(a.checkpoint, a.device)          # pinned SHA-256, weights_only
    forward = infer.make_forward(model, a.device != "mps")
    inputs["checkpoint_sha256"] = infer.sha256_file(a.checkpoint)
    memory = {}
    if cuda:
        torch.cuda.synchronize()
        memory["after_load_allocated_bytes"] = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()

    # Reference: original Volume.full + original infer.blend.
    volume = Volume(CT_SHAPE, [(tuple(map(int, k.split("/"))), b) for k, b in chunks.items()])
    geo, slab = volume.full((xyz, ids))
    full_keys = sorted(chunk_keys([geo], CT_SHAPE))
    ref_forward = Counted(forward)
    with ThreadPoolExecutor(max_workers=1) as pool:
        ref_map, ref_total, ref_computed = infer.blend(slab, ref_forward, pool, a.device)
    if cuda:
        torch.cuda.synchronize()
        memory["reference_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        memory["reference_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        torch.cuda.reset_peak_memory_stats()
    reference = dict(tiles_total=ref_total, computed=ref_computed, forward_calls=ref_forward.calls,
                     chunk_keys=len(full_keys), ink_shape=list(ref_map.shape), slab_shape=list(slab.shape),
                     ink_sha256=sha(ref_map), center_sha256=sha(slab[MID]),
                     ink_unique=int(len(np.unique(ref_map))), ink_min=int(ref_map.min()), ink_max=int(ref_map.max()))

    # Focus: three requests on one session.
    provider, focus_forward = Provider(chunks), Counted(forward)
    session = Focus((xyz, ids), CT_SHAPE, provider, focus_forward, device=a.device)
    records, images = [], {}
    for name, win in REQUESTS:
        plan = session.plan(*win)
        f0, p0 = focus_forward.calls, len(provider.calls)
        ink, center, stats = session.read(*win)
        fetches = provider.calls[p0:]
        x, y, w, h = win
        images[name] = ink, center
        records.append(dict(
            name=name, window=list(win), plan=plan, stats=stats,
            counted=dict(forward_calls=focus_forward.calls - f0, fetch_calls=len(fetches), fetched=fetches),
            ink_sha256=sha(ink), center_sha256=sha(center),
            reference_ink_sha256=sha(ref_map[y:y + h, x:x + w]),
            reference_center_sha256=sha(slab[MID, y:y + h, x:x + w]),
            ink_vs_reference=compare(ink, ref_map[y:y + h, x:x + w]),
            center_vs_reference=compare(center, slab[MID, y:y + h, x:x + w])))
    if cuda:
        torch.cuda.synchronize()
        memory["focus_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        memory["focus_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()

    # Preregistered rules (DEVICE.md).
    r = {rec["name"]: rec for rec in records}
    ra, rb, rc = r["A_cold"], r["B_move_overlap_flush"], r["C_return"]

    def matches(rec):    # reads stats by key, so extra fields (e.g. fresh_empty_origins) are only recorded
        e, s, c = EXPECT[rec["name"]], rec["stats"], rec["counted"]
        return (rec["plan"]["tiles"] == e["tiles"] and s["tiles"] == len(e["tiles"]) and s["hits"] == e["hits"]
                and s["calls"] == e["calls"] == c["forward_calls"] and s["empty"] == 0
                and c["fetch_calls"] == e["fetches"] and rec["plan"]["needed"] == s["keys"]
                and (c["fetched"] == [s["keys"]] if e["fetches"] else s["keys"] == []))

    ax, ay, aw, ah = A
    bx, by, bw, bh = B
    ox0, oy0, ox1, oy1 = max(ax, bx), max(ay, by), min(ax + aw, bx + bw), min(ay + ah, by + bh)
    a_ink, b_ink = images["A_cold"][0], images["B_move_overlap_flush"][0]
    overlap_equal = bool(np.array_equal(a_ink[oy0 - ay:oy1 - ay, ox0 - ax:ox1 - ax],
                                        b_ink[oy0 - by:oy1 - by, ox0 - bx:ox1 - bx]))
    focus_calls = sum(rec["stats"]["calls"] for rec in records)
    ux0, uy0, ux1, uy1 = min(ax, bx), min(ay, by), max(ax + aw, bx + bw), max(ay + ah, by + bh)
    rules = {
        "R0_fixture": (infer.starts(HEIGHT) == ROW_STARTS and infer.starts(WIDTH) == COL_STARTS
                       and list(slab.shape) == [17, HEIGHT, WIDTH] and ox1 > ox0 and oy1 > oy0
                       and len(np.unique(slab[MID, uy0:uy1, ux0:ux1])) >= 32),
        "R1_reference": ref_total == 9 and ref_computed == 9 and ref_forward.calls == ref_computed,
        "R2_cold_reduced": (matches(ra) and ra["plan"]["keys"] == ra["plan"]["needed"]
                            and ra["stats"]["calls"] < ref_computed and len(ra["stats"]["keys"]) < len(full_keys)
                            and set(ra["stats"]["keys"]) < set(full_keys)),
        "R3_move_flush": (matches(rb) and bx + bw == WIDTH and [0, WIDTH - TILE] in rb["plan"]["tiles"]
                          and rb["plan"]["missing"] == [[0, 192], [0, WIDTH - TILE]] and overlap_equal),
        "R4_return": (matches(rc) and rc["ink_sha256"] == ra["ink_sha256"]
                      and rc["center_sha256"] == ra["center_sha256"]),
        "R5_exact": all(rec["ink_vs_reference"]["equal"] and rec["center_vs_reference"]["equal"] for rec in records),
        "R6_totals": (focus_forward.calls == focus_calls == 3 and len(provider.calls) == 2
                      and focus_calls < ref_computed),
    }
    trivial = len(np.unique(ref_map[uy0:uy1, ux0:ux1])) < 2
    failed = [k for k, ok in rules.items() if not ok]
    verdict = "FAIL" if failed else "INCONCLUSIVE" if trivial else "PASS"

    if cuda:
        memory["peak_allocated_bytes"] = max(memory["reference_peak_allocated_bytes"],
                                             memory["focus_peak_allocated_bytes"])
        memory["peak_reserved_bytes"] = max(memory["reference_peak_reserved_bytes"],
                                            memory["focus_peak_reserved_bytes"])
    report = dict(
        check="focus_device", schema=SCHEMA, verdict=verdict, failed_rules=failed,
        rules={k: bool(v) for k, v in rules.items()}, ink_trivial_in_requests=bool(trivial),
        device=a.device, scope=scope, settings=settings, hardware=hw, versions=vers,
        inputs=inputs, reference=reference, requests=records,
        totals=dict(focus_forward_calls=focus_forward.calls, focus_fetch_calls=len(provider.calls),
                    focus_fetched_keys=sum(len(c) for c in provider.calls), reference_forward_calls=ref_forward.calls,
                    reference_chunk_keys=len(full_keys)),
        cuda_memory=memory or None, peak_rss_bytes=infer.peak_rss_bytes(),
    )
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"   # serialise fully before touching the file
    with out:
        out.write(text)
    print(json.dumps(dict(verdict=verdict, failed_rules=failed, device=a.device)))
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
