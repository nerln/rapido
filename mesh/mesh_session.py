"""Retained-state Reader V3 ink session over successive tifxyz revisions of one surface.

    python mesh_session.py START_DIR CT_ZARR --checkpoint V3.pt --out NEW_DIR [--check] < paths.txt

START_DIR and every stdin line are local tifxyz folders on one node grid (see mesh_pair.py).
One folder path per line, taken literally: no globbing, ~, commands or URLs. Each line becomes
NEW_DIR/NNNN/{map.tif,report.json}, updated from the last successful revision with
mesh_render.Volume.revise and mesh_ink.InkSession.update. Ends at EOF or on the first error.
Exit codes: 0 EOF after success, 1 failed check or runtime error, 2 refused.
"""
import argparse
import hashlib
import json
import os
import resource
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import layout as L
import mesh_pair as mp
from mesh_pair import Refused, need, digest, sha256_file

FORMAT = "mesh_session/1"
FRAME_META = ("format", "scale", "type", "volume")   # must not change during a session
MAX_REVISIONS = 9999
FD_RESERVE = 64                                       # each mapped chunk holds one descriptor
EXCLUDED = ["surface decoding, file hashing and stability checks",
            "layout pre-pass, chunk inventory and mapping (prepare_s)",
            "CT chunk content hashing (hash_s)", "model load and warm-up",
            "slab/image SHA-256, TIFF encoding, decode round trip, report writing",
            "--check full render, blend and tile counts (check_s)"]
LIMITATIONS = [
    "Same coordinate frame is not provable: grid shape, scale, frame metadata keys and CT bounds "
    "are checked; surfaces from another volume or transform can pass.",
    "Node (i, j) is assumed to be the same parameter location in every revision.",
    "State lives only in this process. Each revision is diffed against the previous successful one.",
    "CT immutability is checked by .zarray hash and inode/size/mtime of mapped chunks, not by "
    "re-hashing chunk content every revision. In-place writes preserving mtime are not detected.",
    "Without --check, equality with a full re-render plus rapido.infer.blend is not verified. "
    "--check compares against the same kernel, not an independent sampler.",
    "Ink maps are Reader V3 model outputs, not readings. Timings are single runs.",
]


class CheckFailed(Exception):
    """A verification failed after rendering."""


def code_hashes():
    h = mp.code_hashes()
    h["mesh_session.py"] = sha256_file(Path(__file__))
    return dict(sorted(h.items()))


def read_surface(folder, assume_scale):
    """mesh_pair.load_surface plus a before/after file hash and the frame-relevant metadata."""
    folder = Path(folder)
    need(folder.is_dir(), "surface folder not found")
    names = [n for n in ("meta.json", "x.tif", "y.tif", "z.tif") if (folder / n).is_file()]
    pre = {n: sha256_file(folder / n) for n in names}
    s = mp.load_surface(folder, assume_scale)
    need(s.info["files_sha256"] == pre, "surface files changed while being read; export is not stable")
    frame = None
    if "meta.json" in pre:
        raw = (folder / "meta.json").read_bytes()
        need(hashlib.sha256(raw).hexdigest() == pre["meta.json"], "meta.json changed while being read")
        frame = {k: json.loads(raw).get(k) for k in FRAME_META}
    s.info["frame_meta_sha256"] = hashlib.sha256(json.dumps(frame, sort_keys=True).encode()).hexdigest()
    return s, frame


def _stat(p):
    st = os.stat(p)
    return st.st_ino, st.st_size, st.st_mtime_ns


def chunk_limit(requested):
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft != resource.RLIM_INFINITY and soft < requested + FD_RESERVE:
        want = requested + FD_RESERVE
        cap = want if hard == resource.RLIM_INFINITY else min(want, hard)
        for target in (cap, min(cap, 10240)):
            if target <= soft:
                break
            try:
                # This process only. Leave the hard limit unchanged.
                resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
            except (OSError, ValueError):
                continue
            soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
            break
    return requested if soft == resource.RLIM_INFINITY else max(0, min(requested, soft - FD_RESERVE))


class CT:
    """Lazily mapped, never re-read local CT chunks. Grows only by newly required keys."""

    def __init__(self, path, hash_ct, max_chunks):
        self.root, self.shape, self.zarray_sha, self.level = mp.open_ct(path)
        self.hash_ct, self.max_chunks = hash_ct, max_chunks
        self.maps, self.stats, self.shas, self.volume, self.hash_s = {}, {}, {}, None, 0.0

    def verify_unchanged(self):
        need(sha256_file(self.root / ".zarray") == self.zarray_sha, "CT .zarray changed during the session")
        for k, st in self.stats.items():
            need((self.root / k).is_file() and _stat(self.root / k) == st,
                 f"mapped CT chunk {k} changed on disk during the session")

    def require(self, geo):
        try:
            keys = L.chunk_keys([geo], self.shape)
        except ValueError as e:
            raise Refused(f"trilinear support outside the CT ({e}); wrong volume or coordinate frame?")
        new = [k for k in keys if k not in self.maps]
        need(len(self.maps) + len(new) <= self.max_chunks,
             f"{len(self.maps) + len(new)} mapped chunks would exceed the limit of {self.max_chunks}")
        missing = [k for k in new if not (self.root / k).is_file()]
        need(not missing, f"{len(missing)} of {len(new)} newly required CT chunks missing, e.g. {missing[:5]}")
        wrong = [k for k in new if (self.root / k).stat().st_size != mp.CHUNK_BYTES]
        need(not wrong, f"{len(wrong)} required CT chunks are not {mp.CHUNK_BYTES} bytes, e.g. {wrong[:5]}")
        self.hash_s = 0.0
        for k in new:
            p, before = self.root / k, _stat(self.root / k)
            t = time.perf_counter()
            sha = sha256_file(p) if self.hash_ct else None
            self.hash_s += time.perf_counter() - t
            m = np.memmap(p, dtype=np.uint8, mode="r")
            need(_stat(p) == before, f"CT chunk {k} changed while being mapped")
            self.maps[k], self.stats[k], self.shas[k] = m, before, sha
        if new or self.volume is None:
            from mesh_render import Volume
            self.volume = Volume(self.shape, [(tuple(map(int, k.split("/"))), m)
                                              for k, m in sorted(self.maps.items())])
        return keys, new

    def summary(self, keys, new):
        mapped = None
        if self.hash_ct:
            text = "".join(f"{k} {v}\n" for k, v in sorted(self.shas.items()))
            mapped = hashlib.sha256(text.encode()).hexdigest()
        return dict(zarray_sha256=self.zarray_sha, shape_zyx=list(self.shape), level=self.level,
                    chunks_required=len(keys), chunks_new=len(new), chunks_mapped=len(self.maps),
                    chunk_keys_sha256=hashlib.sha256("\n".join(keys).encode()).hexdigest(),
                    new_chunk_keys=new[:20], mapped_content_sha256=mapped)


class Session:
    def __init__(self, a, make_forward, device, checkpoint_sha=None):
        self.a, self.device, self.checkpoint_sha = a, device, checkpoint_sha
        self.out = Path(a.out)
        need(not any(self.out.resolve().is_relative_to(Path(p).resolve()) for p in (a.start, a.ct)),
             "output folder must be outside the surface and CT directories")
        need(not self.out.exists(), "output directory already exists")
        need(self.out.parent.is_dir(), "parent of the output directory does not exist")
        need(a.label is None or (len(a.label) <= 120 and a.label.isprintable()
                                 and not set("/\\~") & set(a.label)),
             "--label must be at most 120 printable characters without / \\ ~")
        s, self.frame = read_surface(a.start, a.assume_scale_20)
        self.hw, self.scale_source = s.ids.shape, s.info["scale_source"]
        self.ct = CT(a.ct, not a.no_ct_hash, chunk_limit(a.max_chunks))
        est, phys = mp.estimate_bytes(self.hw, a.check), mp._physical_bytes()
        limit = int(a.max_memory_gb * 1e9) if a.max_memory_gb is not None else (int(phys * .75) if phys else None)
        need(limit is not None, "physical memory unknown; pass --max-memory-gb")
        need(est <= limit, f"estimated peak {est / 1e9:.1f} GB exceeds limit {limit / 1e9:.1f} GB")
        self.memory = dict(estimated_peak_bytes=est, limit_bytes=limit, physical_bytes=phys)
        geo = self._layout(s)
        t = time.perf_counter()
        keys, new = self.ct.require(geo)
        prep = time.perf_counter() - t - self.ct.hash_s
        self.forward = make_forward()
        self.code = code_hashes()
        self.out.mkdir()
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.index, self.seen, self.prev = 0, {}, None
        self.ink = self.geo = self.slab = self.image = self.surface = None
        self._advance(s, a.start, keys, new, prep)

    def close(self):
        self.pool.shutdown(wait=True)

    def _clock(self):
        from rapido import infer
        infer.sync(self.device)
        return time.perf_counter()

    @staticmethod
    def _layout(s):
        geo = L.layout(*s.mesh)
        s.info["valid_cells"] = int(geo[2].sum())
        need(s.info["valid_cells"] > 0, "surface has no renderable cell")
        return geo

    def revise(self, line):
        need(self.index <= MAX_REVISIONS, "revision limit reached")
        need(line != "" and line == line.strip(), "empty line or surrounding whitespace; one folder path per line")
        need("://" not in line and "\0" not in line, "only local folder paths are accepted")
        self.ct.verify_unchanged()
        need(not self.out.resolve().is_relative_to(Path(line).resolve()),
             "output folder must be outside the surface directory")
        s, frame = read_surface(line, self.a.assume_scale_20)
        need(s.ids.shape == self.hw, f"grid {list(s.ids.shape)} differs from the session grid {list(self.hw)}")
        need(s.info["scale_source"] == self.scale_source, "scale source differs from the start surface")
        need(frame == self.frame, f"frame metadata ({', '.join(FRAME_META)} or meta.json presence) changed")
        geo = self._layout(s)
        t = time.perf_counter()
        keys, new = self.ct.require(geo)
        self._advance(s, line, keys, new, time.perf_counter() - t - self.ct.hash_s)

    def _advance(self, s, path, keys, new, prep_s):
        from rapido import infer
        first = self.ink is None
        where = os.path.realpath(path)          # kept in memory only, never reported
        prior = self.seen.get(where, [])
        reuse = dict(same_path_as=[i for i, _ in prior],
                     content_changed_since_last_use=(prior[-1][1] != s.info["files_sha256"]) if prior else None)
        t0 = self._clock()
        if first:
            geo, slab = self.ct.volume.full(s.mesh)
            edited = geo[2]
        else:
            geo, slab, edited = self.ct.volume.revise(self.geo, self.slab, s.mesh)
        t1 = self._clock()
        if first:
            from mesh_ink import InkSession
            self.ink = InkSession(slab, self.forward, self.pool, self.device)
            image = self.ink.image
        else:
            image = self.ink.update(slab)
        t2 = self._clock()

        u = np.zeros_like(geo[2]) if first else self.geo[2]
        v = geo[2]
        cells = dict(total=int(v.size), rerendered=int(edited.sum()), valid_before=int(u.sum()),
                     valid_after=int(v.sum()), appeared=int((v & ~u).sum()), disappeared=int((u & ~v).sum()))
        tiles = dict(total=self.ink.total, invalidated=self.ink.invalidated, calls=self.ink.calls,
                     cache_bytes=self.ink.cache_bytes)
        pixels, frame, warnings = dict(output=int(image.size)), None, []
        if s.info["partial_invalid_nodes"]:
            warnings.append(f"{s.info['partial_invalid_nodes']} nodes had only some of x/y/z = -1; treated as invalid")
        step = s.info["median_step_voxels"]
        if step is not None and not 10 <= step <= 40:
            warnings.append(f"median node spacing {step:.1f} voxels is far from 20")
        if not first:
            inputs = mp.changed_pixels(self.slab, slab)
            preds = self.image != image
            pixels.update(input_changed=int(inputs.sum()), prediction_changed=int(preds.sum()),
                          prediction_changed_outside_input=int((preds & ~inputs).sum()))
            frame = mp.frame_stats(self.surface, s)
            if not pixels["input_changed"]:
                warnings.append("no rendered input pixel changed")
            if frame["common_valid_nodes"] and not frame["unchanged_nodes"]:
                warnings.append("no common node is unchanged: frame shift or re-fit? nearly all cells re-rendered")
            if reuse["content_changed_since_last_use"]:
                warnings.append(f"path reused with new content (earlier revisions {reuse['same_path_as']} untouched)")
        timing = dict(prepare_s=prep_s, hash_s=self.ct.hash_s, render_s=t1 - t0, ink_s=t2 - t1,
                      total_s=t2 - t0, synchronized=True, excluded=EXCLUDED)
        checks = {}
        if self.a.check:
            tc = time.perf_counter()
            _, full = self.ct.volume.full(s.mesh)
            complete, total, calls = infer.blend(full, self.forward, self.pool, self.device)
            checks.update(slab_equal=bool(np.array_equal(full, slab)), map_equal=bool(np.array_equal(complete, image)),
                          tile_total=int(total) == self.ink.total)
            if first:
                checks["calls"] = int(calls) == self.ink.calls
            else:
                exp = mp.independent_counts(self.slab, slab)
                checks.update(invalidated=self.ink.invalidated == exp["invalidated"],
                              calls=self.ink.calls == exp["update"], full_calls=int(calls) == exp["full"])
            del full, complete
            timing["check_s"] = time.perf_counter() - tc

        rep = dict(format=FORMAT, index=self.index, kind="initial" if first else "revision", label=self.a.label,
                   device=self.device, checkpoint_sha256=self.checkpoint_sha, previous=self.prev,
                   input=dict(s.info, **reuse), frame=frame, cells=cells, tiles=tiles, pixels=pixels,
                   ct=self.ct.summary(keys, new), timing=timing,
                   checksums=dict(slab=digest(slab), image=digest(image)),
                   memory=dict(self.memory, rss_peak_bytes=infer.peak_rss_bytes()),
                   options=dict(check=bool(self.a.check), assume_scale_20=bool(self.a.assume_scale_20),
                                hash_ct=self.ct.hash_ct, max_chunks=self.ct.max_chunks),
                   verified=bool(self.a.check), warnings=warnings, checks=checks)
        if first:
            rep.update(code_sha256=self.code, limitations=LIMITATIONS)
        ok = self._write(image, rep)
        p = rep["pixels"]
        print(f"{self.index:04d}: cells {cells['rerendered']}/{cells['total']} rendered, tiles {tiles['calls']} run "
              f"{tiles['invalidated']} invalidated of {tiles['total']}, input px {p.get('input_changed')}, "
              f"map px {p.get('prediction_changed')}, chunks +{len(new)}={len(self.ct.maps)}, "
              f"{timing['total_s']:.3f} s{' CHECKED' if self.a.check and ok else ''}", flush=True)
        for w in warnings:
            print(f"  WARNING: {w}", flush=True)
        if not ok:
            raise CheckFailed(f"revision {self.index:04d} failed: " + ", ".join(k for k, x in rep["checks"].items() if not x))
        self.geo, self.slab, self.image, self.surface = geo, slab, image, s
        self.seen.setdefault(where, []).append((self.index, s.info["files_sha256"]))
        self.index += 1

    def _write(self, image, rep):
        """Write into a hidden partial directory, then rename once complete. Never overwrites."""
        from rapido import infer
        name = f"{self.index:04d}"
        tmp, final, failed = self.out / f".{name}.partial", self.out / name, self.out / f"{name}.failed"
        need(not (tmp.exists() or final.exists() or failed.exists()), f"revision {name} already exists")
        tmp.mkdir()
        infer.save_tiff(tmp / "map.tif", image)
        restored = mp._read_tiff(tmp / "map.tif")
        rep["checks"]["map_tif_roundtrip"] = bool(np.array_equal(restored, image))
        rep["outputs"] = {"map.tif": dict(sha256=sha256_file(tmp / "map.tif"), decoded_sha256=digest(restored),
                                          shape=list(image.shape))}
        rep["ok"] = all(rep["checks"].values())
        text = json.dumps(rep, indent=2, allow_nan=False) + "\n"
        with (tmp / "report.json").open("x") as f:
            f.write(text)
        dest = final if rep["ok"] else failed
        need(not dest.exists(), f"{dest.name} appeared during writing")
        os.rename(tmp, dest)
        self.prev = dict(index=self.index, report_sha256=hashlib.sha256(text.encode()).hexdigest(),
                         image_sha256=rep["checksums"]["image"])
        return rep["ok"]


def _fail(kind, e, code):
    print(f"{kind}: {e}", file=sys.stderr, flush=True)
    return code


def serve(a, lines, make_forward, device, checkpoint_sha=None):
    """Run a session over an iterable of lines. Returns the exit code."""
    try:
        session = Session(a, make_forward, device, checkpoint_sha)
    except Refused as e:
        return _fail("REFUSED", e, 2)
    except Exception as e:  # fail closed on anything unexpected
        return _fail("ERROR", f"{type(e).__name__}: {e}", 1)
    try:
        print("ready", flush=True)
        for raw in lines:
            line = raw[:-1] if raw.endswith("\n") else raw
            session.revise(line[:-1] if line.endswith("\r") else line)
            print("ready", flush=True)
    except Refused as e:
        return _fail("REFUSED", f"revision {session.index:04d}: {e}", 2)
    except CheckFailed as e:
        return _fail("FAILED", e, 1)
    except Exception as e:
        return _fail("ERROR", f"revision {session.index:04d}: {type(e).__name__}: {e}", 1)
    finally:
        session.close()
    print(f"EOF: {session.index} revisions written", flush=True)
    return 0


def parser():
    ap = argparse.ArgumentParser(prog="mesh_session.py", description=__doc__.split("\n")[0])
    ap.add_argument("start", help="starting tifxyz folder")
    ap.add_argument("ct", help="local raw uint8 zarr v2 level-0 array (or its group)")
    ap.add_argument("--checkpoint", required=True, help="pinned Reader V3 weights")
    ap.add_argument("--out", required=True, help="new output directory (must not exist)")
    ap.add_argument("--check", action="store_true", help="also full re-render + blend each step and require equality")
    ap.add_argument("--assume-scale-20", action="store_true", help="accept surfaces without meta.json scale")
    ap.add_argument("--no-ct-hash", action="store_true", help="skip hashing newly mapped CT chunks")
    ap.add_argument("--max-memory-gb", type=float, help="refuse above this estimate (default 75%% of RAM)")
    ap.add_argument("--max-chunks", type=int, default=50000, help="refuse mapping more CT chunks (default 50000)")
    ap.add_argument("--label", help="free text stored in reports (no paths)")
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    try:
        need(Path(a.checkpoint).is_file(), "checkpoint not found")
        ck = sha256_file(a.checkpoint)
        need(ck == mp.V3_SHA256, "checkpoint is not the pinned Reader V3 weights")
        import torch
        need(torch.backends.mps.is_available(), "MPS is not available")
    except Refused as e:
        return _fail("REFUSED", e, 2)
    # rapido.infer.load_v3 re-verifies the pinned SHA-256 before loading.
    return serve(a, sys.stdin, lambda: mp.load_forward(a.checkpoint, "mps"), "mps", ck)


if __name__ == "__main__":
    sys.exit(main())
