# SPDX-License-Identifier: MIT
"""Open a surface on loopback or write a sequence of exact, registered ink windows."""
import argparse
import base64
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import platform
import secrets
from threading import Lock

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent


def png_url(a):
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def check_box(coords, width, height, live=False):
    if not isinstance(coords, dict) or set(coords) != set("xywh"):
        raise ValueError("Expected x, y, w, h")
    x, y, w, h = (coords[k] for k in "xywh")
    if any(type(n) is not int for n in (x, y, w, h)):
        raise ValueError("Use integer pixel coordinates")
    if min(x, y) < 0 or min(w, h) <= 0 or max(w, h) > 1536 or x+w > width or y+h > height:
        raise ValueError("Window outside the surface or too large")
    if live and not (384 <= w == h <= 1024):
        raise ValueError("Use a square of 384 to 1024 pixels")
    return x, y, w, h


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def encode_json(data):
    """Serialise fully before any file is opened."""
    return (json.dumps(data, allow_nan=False, indent=2) + "\n").encode()


def write_json(path, data):
    """Exclusive create. Returns the SHA-256 of the bytes written."""
    raw = encode_json(data)
    with path.open("xb") as file:
        file.write(raw)
    return sha256(raw)


def plain_plan(plan):
    """Plan fields as plain JSON types (INTERFACE does not promise Python ints or str)."""
    out = dict(tiles=[[int(n) for n in t] for t in plan["tiles"]], keys=[str(k) for k in plan["keys"]],
               needed=[str(k) for k in plan["needed"]])
    for name in ("cubes", "needed_cubes"):          # only for a scan that is read in finer cubes
        if name in plan:
            out[name] = [str(k) for k in plan[name]]
    if "missing" in plan:
        out["missing"] = [[int(n) for n in t] for t in plan["missing"]]
    return out


def tiff_bytes(a):
    """Uncompressed TIFF bytes, verified by decoding, with file and decoded-array hashes."""
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="TIFF", compression="raw")
    data = buf.getvalue()
    with Image.open(io.BytesIO(data)) as saved:
        decoded = np.asarray(saved)
    if decoded.dtype != a.dtype or not np.array_equal(a, decoded):
        raise ValueError("TIFF verification failed")
    return data, dict(sha256=sha256(data), decoded_sha256=sha256(np.ascontiguousarray(decoded).tobytes()),
                      shape=list(decoded.shape), dtype=str(decoded.dtype))


class Workspace:
    """One immutable registered surface. Each request yields a separate receipt."""
    def __init__(self, session, source, grid, label, dest, max_chunks):
        self.session = session
        self.source = source
        self.dest = dest
        self.index = 0
        self.previous = None    # SHA-256 of surface.json or of the last committed receipt
        self.max_chunks = max_chunks
        self.h, self.w = (n*20 for n in grid.shape)
        self.state = dict(name="Rapido Focus", subjects=[dict(
            name=label, w=self.w, h=self.h, thumb=png_url((grid > 0).astype("u1") * 180),
            views=[])])

    def render(self, coords, live=False):
        box = check_box(coords, self.w, self.h, live)
        plan = plain_plan(self.session.plan(*box))
        prior = self.source.report()["content"]
        cubes = getattr(self.source, "cube", None)      # a .vcd3d.zarr scan is counted in cubes of 64, eight to a block
        wanted, needed = (plan["cubes"], plan["needed_cubes"]) if cubes else (plan["keys"], plan["needed"])
        if len(set(prior).union(needed)) > self.max_chunks * (8 if cubes else 1):
            raise ValueError("CT block budget exceeded. Reduce the region or start a fresh workspace.")
        ink, center, raw_stats = self.session.read(*box)
        source = self.source.report()
        content = source["content"]
        stats = dict(tiles=int(raw_stats["tiles"]), calls=int(raw_stats["calls"]),
                     hits=int(raw_stats["hits"]), empty=int(raw_stats["empty"]),
                     keys=[str(k) for k in raw_stats["cubes" if cubes else "keys"]])
        if cubes:       # a cube that the scan marks as empty has nothing to hash
            stats["keys"] = [k for k in stats["keys"] if k in content]
        files, images = {}, {}
        for name, a in (("ink", ink), ("ct", center)):
            files[name + ".tif"], images[name] = tiff_bytes(a)
        index = self.index
        view = dict(zip("xywh", box), label=f"View {index:04d}", calls=stats["calls"],
                    hits=stats["hits"], tiles=stats["tiles"], chunks=len(stats["keys"]),
                    totalChunks=int(source["chunks"]))
        record = dict(
            index=index, view=view, stats=stats, plan=dict(tiles=plan["tiles"], keys=wanted),
            tiff_sha256={n: v["sha256"] for n, v in images.items()},
            decoded={n: {k: v[k] for k in ("decoded_sha256", "shape", "dtype")} for n, v in images.items()},
            ct_sha256={k: content[k] for k in stats["keys"]},          # fetched by this read
            window_ct_sha256={k: content[k] for k in wanted if k in content},
            window_ct_not_loaded=[k for k in wanted if k not in content],
            metadata_sha256=source["metadata_sha256"],
            cumulative_network_bytes=int(source["network_bytes"]),
            previous_sha256=self.previous)
        files["receipt.json"] = encode_json(record)
        result = dict(view, ink=png_url(ink), ct=png_url(center)) if live else view
        self._commit(index, files)
        self.previous = sha256(files["receipt.json"])
        return result

    def _commit(self, index, files):
        """Write .NNNN.partial, then rename it to NNNN, or to NNNN.failed on any error. Never overwrites."""
        final = self.dest / f"{index:04d}"
        partial = self.dest / f".{index:04d}.partial"
        failed = self.dest / f"{index:04d}.failed"
        self.index += 1     # the number is consumed even if this attempt fails
        if any(os.path.lexists(p) for p in (final, partial, failed)):
            raise FileExistsError(f"output {final.name} already exists")
        partial.mkdir()
        try:
            for name, data in files.items():
                with (partial / name).open("xb") as file:
                    file.write(data)
                    file.flush()
                    os.fsync(file.fileno())
                if (partial / name).read_bytes() != data:
                    raise OSError(f"{name} read back differs")
            if os.path.lexists(final):
                raise FileExistsError(f"output {final.name} already exists")
            os.rename(partial, final)
        except BaseException:
            if not os.path.lexists(failed):
                os.rename(partial, failed)
            raise


def server(workspace):
    """No file paths, URLs or model options can be set by a web request."""
    prefix = "/" + secrets.token_urlsafe(24) + "/"
    page = (HERE / "focus.html").read_bytes()
    lock = Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def reply(self, status, value, mime="application/json"):
            data = value if isinstance(value, bytes) else json.dumps(value, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; "
                             "style-src 'unsafe-inline'; connect-src 'self'; img-src data: blob:; "
                             "base-uri 'none'; frame-ancestors 'none'; form-action 'none'")
            self.end_headers()
            self.wfile.write(data)

        def handle_route(self):
            if self.headers.get("Host") != host or not self.path.startswith(prefix):
                return self.reply(404, {"error": "Not found"})
            route = self.path[len(prefix):]
            if self.command == "GET":
                if route == "":
                    return self.reply(200, page, "text/html; charset=utf-8")
                if route == "state":
                    return self.reply(200, workspace.state)
            if (self.command != "POST" or route != "window" or self.headers.get("Origin") != origin
                    or self.headers.get_content_type() != "application/json"):
                return self.reply(403, {"error": "Request refused"})
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 1024:
                    raise ValueError("Request size")
                coords = json.loads(self.rfile.read(size))
                check_box(coords, workspace.w, workspace.h, True)
            except (TypeError, ValueError):
                return self.reply(400, {"error": "Select a valid window inside the surface."})
            try:
                with lock:
                    result = workspace.render(coords, True)
            except Exception as exc:
                print(f"Window refused: {exc}", flush=True)
                return self.reply(422, {"error": "Render failed. Check CT coverage, block budget and terminal."})
            self.reply(200, result)

        do_GET = do_POST = handle_route

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    host = "127.0.0.1:" + str(httpd.server_port)
    origin = "http://" + host
    return httpd, origin + prefix


CODE = ["focus_app.py", "focus.py", "focus_ct.py", "focus_vcd3d.py", "layout.py", "mesh_session.py", "mesh_pair.py",
        "mesh_render.py", "mesh_render.cpp", "mesh_render.dylib", "build_focus.sh", "compile.sh"]
CUBLAS_DETERMINISTIC = (":4096:8", ":16:8")


def code_hashes(rapido_dir):
    """SHA-256 by repository-relative name. None when a file is absent. No absolute paths."""
    files = {"mesh/" + n: HERE / n for n in CODE}
    files.update(("rapido/" + p.name, p) for p in Path(rapido_dir).glob("*.py"))
    return {k: sha256(p.read_bytes()) if p.is_file() else None for k, p in sorted(files.items())}


def nested(a, b):
    a, b = a.resolve(), b.resolve()
    return a.is_relative_to(b) or b.is_relative_to(a)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("surface", type=Path, help="tifxyz, scale [0.05, 0.05]")
    parser.add_argument("ct", help="Local level zero, or official S3 HTTPS URL ending in .zarr/0 or .vcd3d.zarr/0")
    parser.add_argument("--cache", type=Path, help="Persistent CT block directory for public S3")
    parser.add_argument("--max-chunks", type=int, default=1024, help="Cumulative unique block budget")
    parser.add_argument("--device", choices=["mps", "cpu", "cuda"], default="mps")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--out", type=Path, help="New directory for all windows")
    parser.add_argument("--window", nargs=4, type=int, action="append", metavar=("X", "Y", "W", "H"))
    parser.add_argument("--plan", action="store_true",
                        help="Only plan: reads the surface and CT metadata, no Reader weights or CT blocks. "
                             "A remote CT still fetches .zarray and creates --cache.")
    args = parser.parse_args()
    if args.plan and not args.window:
        parser.error("--plan needs at least one --window")
    if not args.plan and (not args.checkpoint or not args.out or os.path.lexists(args.out)):
        parser.error("Provide --checkpoint and a fresh --out directory")
    if not args.plan and not args.out.parent.is_dir():
        parser.error("The parent of --out must be an existing directory")
    if not 1 <= args.max_chunks <= 50000:
        parser.error("Use a block budget between 1 and 50000")
    remote = args.ct.startswith("https://")
    if remote != bool(args.cache):
        parser.error("Use --cache only and always with an official remote CT URL")
    for d in (args.out, args.cache):
        if d and any(d.resolve().is_relative_to(parent.resolve()) for parent in
                     [args.surface] + ([] if remote else [Path(args.ct)])):
            parser.error("Keep outputs and cache outside the surface and CT directories")
    if args.out and args.cache and nested(args.out, args.cache):
        parser.error("Keep --out and --cache apart, neither inside the other")
    if not args.plan and not args.window:
        try:
            (HERE / "focus.html").read_bytes()
        except OSError:
            parser.error("focus.html is missing or unreadable next to focus_app.py")
    if args.device == "cuda" and not args.plan:
        # Must be set before CUDA initialises, so before torch is imported.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", CUBLAS_DETERMINISTIC[0])
        if os.environ["CUBLAS_WORKSPACE_CONFIG"] not in CUBLAS_DETERMINISTIC:
            parser.error("CUBLAS_WORKSPACE_CONFIG must be :4096:8 or :16:8 for deterministic CUDA")
    from focus_ct import LocalCT, PublicCT
    from mesh_pair import Refused
    from mesh_session import read_surface
    from focus import Focus
    from rapido import infer
    import torch

    try:
        surf, frame = read_surface(args.surface, False)
    except Refused as exc:
        parser.error(f"Surface refused: {exc}")
    h, w = (n*20 for n in surf.ids.shape)
    boxes = [dict(zip("xywh", row)) for row in args.window or []]
    for v in boxes:
        try:
            check_box(v, w, h)
        except ValueError as exc:
            parser.error(f"--window {list(v.values())}: {exc}")
    if remote and ".vcd3d.zarr/" in args.ct:
        from focus_vcd3d import PublicVcd3d
        source = PublicVcd3d(args.ct, args.cache)
    else:
        source = PublicCT(args.ct, args.cache) if remote else LocalCT(Path(args.ct))
    if args.plan:
        session = Focus(surf.mesh, source.shape, source, lambda _: None)
        plans = [plain_plan(session.plan(**v)) for v in boxes]
        blocks = len({k for p in plans for k in p["keys"]})
        size, fits = {}, blocks <= args.max_chunks
        if hasattr(source, "weigh"):
            cubes = {k for p in plans for k in p["cubes"]}
            size, fits = dict(unique_cubes=len(cubes), download_bytes=source.weigh(cubes)), len(cubes) <= 8*args.max_chunks
        print(json.dumps(dict(width=w, height=h, windows=boxes, unique_blocks=blocks,
                              raw_bytes=blocks*128**3, **size, fits_budget=fits, plans=plans), indent=2))
        return
    accelerator = None
    if args.device == "cuda":
        if not torch.cuda.is_available():
            parser.error("CUDA is unavailable in this environment")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        accelerator = dict(cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                           gpu=torch.cuda.get_device_name(), capability=list(torch.cuda.get_device_capability()),
                           cublas_workspace_config=os.environ["CUBLAS_WORKSPACE_CONFIG"],
                           deterministic_algorithms=True, tf32=False,
                           validated=False)   # not yet compared bit-for-bit against CPU and MPS
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS unavailable. Select --device cpu or a working CUDA device.")
    import numcodecs
    import PIL
    import requests
    reference = args.device != "mps"
    model = infer.load_v3(args.checkpoint, args.device)
    forward = infer.make_forward(model, reference)
    session = Focus(surf.mesh, source.shape, source, forward, device=args.device)
    args.out.mkdir()
    surface_sha = write_json(args.out / "surface.json", dict(
        surface=surf.info, frame=frame, model=infer.sha256_file(args.checkpoint),
        device=args.device, forward="reference" if reference else "metal_stem",
        accelerator=accelerator, torch=str(torch.__version__), zyx=list(source.shape),
        ct=source.report(), max_chunks=args.max_chunks,
        versions=dict(python=platform.python_version(), implementation=platform.python_implementation(),
                      numpy=np.__version__, pillow=PIL.__version__, torch=str(torch.__version__),
                      numcodecs=numcodecs.__version__, requests=requests.__version__,
                      system=platform.system(), release=platform.release(), machine=platform.machine(),
                      macos=platform.mac_ver()[0] or None),
        code_sha256=code_hashes(Path(infer.__file__).resolve().parent),
        tiff=dict(compression="raw", compare="decoded_sha256 and shape across platforms")))
    workspace = Workspace(session, source, surf.ids, args.surface.resolve().name, args.out, args.max_chunks)
    workspace.previous = surface_sha
    if boxes:
        for v in boxes:
            print(json.dumps(workspace.render(v)), flush=True)
    else:
        httpd, address = server(workspace)
        print(address, flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            httpd.server_close()


if __name__ == "__main__":
    main()
