# SPDX-License-Identifier: MIT
"""Local Reader V3 depth editor. All data stays on this computer."""
from __future__ import annotations

import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import secrets
from threading import RLock
import time
from urllib.parse import urlsplit

import numpy as np
from PIL import Image, PngImagePlugin

FORMAT = "Rapido-Q4-v1"


def raw_hash(raw):
    return hashlib.sha256(memoryview(raw)).hexdigest()


def encode(field, *, offsets_sha=None, tiff=False, gold=False):
    """Use one byte per offset. 128 represents an unchanged sample position."""
    out = io.BytesIO()
    if offsets_sha is not None:
        png = PngImagePlugin.PngInfo()
        png.add_text("Format", FORMAT)
        png.add_text("VolumeSHA256", offsets_sha)
        Image.fromarray((field + 128).astype('u1')).save(out, 'PNG', pnginfo=png, compress_level=1)
    elif tiff:
        Image.fromarray(field).save(out, 'TIFF', compression='raw')
    elif gold:
        marks = Image.fromarray(field.astype('u1'))
        marks.putpalette([0, 0, 0, 255, 186, 36])
        marks.save(out, 'PNG', transparency=0, bits=1, compress_level=1)
    else:
        Image.fromarray(field).save(out, 'PNG', compress_level=1)
    return out.getvalue()


def read_offsets(path, shape, sha):
    with Image.open(path) as im:
        if (im.format != 'PNG' or im.mode != 'L' or im.size != tuple(shape[::-1])
                or im.info.get("Format") != FORMAT or im.info.get("VolumeSHA256") != sha):
            raise ValueError("This offset file does not match the volume or format")
        offsets = np.asarray(im, dtype=np.int16) - 128
        if offsets.min() < -80 or offsets.max() > 80:
            raise ValueError("Offsets must stay within five layers of the original surface")
        return offsets


class Stale(ValueError):
    pass


class MissingRoute(Exception):
    pass


class Editor:
    def __init__(self, session, name, sha):
        self.session = session
        self.sha = sha
        self.name = name
        self.revision = 0
        self.original = session.image.copy()
        self.changed = np.zeros_like(self.original, dtype=bool)
        self.metrics = dict(undo_depth=0, calls=0, changed_pixels=0, outside_pixels=0, seconds=0.)

    def resume(self, offsets):
        start = time.perf_counter()
        rows = np.flatnonzero(offsets.any(axis=1))
        cols = np.flatnonzero(offsets.any(axis=0))
        if rows.size:
            y, x = int(rows[0]), int(cols[0])
            region = offsets[y:rows[-1] + 1, x:cols[-1] + 1]
            metrics = self.session.apply(y, x, region)
            self.session.clear_history()
            self.finish(self.original, metrics, start)

    def state(self):
        h, w = self.original.shape
        s = self.session
        return dict(self.metrics, revision=self.revision, name=self.name, width=w, height=h,
                    cache_bytes=int(s.cache_bytes), history_bytes=int(s.history_bytes),
                    undo_depth=int(s.undo_depth), last_box=None if s.last_box is None else list(map(int, s.last_box)))

    def change(self, action, request):
        if not isinstance(request, dict) or any(type(v) is not int for v in request.values()):
            raise ValueError("Expected integer arguments")
        if request.get("rev") != self.revision:
            raise Stale("State changed. The view was refreshed. Repeat the edit if needed.")
        s = self.session
        before = s.image.copy()
        start = time.perf_counter()
        if action == 'undo' and set(request) == {'rev'}:
            metrics = s.undo()
        elif action == 'brush' and set(request) == {'rev', 'y', 'x', 'radius', 'delta'}:
            y, x, r, d = (request[k] for k in ('y', 'x', 'radius', 'delta'))
            if not (0 <= y < before.shape[0] and 0 <= x < before.shape[1]
                    and 1 <= r <= 384 and 1 <= abs(d) <= 5):
                raise ValueError('Brush parameters outside the supported range')
            metrics = s.brush(y, x, r, d)
        else:
            raise ValueError("Invalid change")
        self.finish(before, metrics, start)
        return self.state()

    def finish(self, before, metrics, start):
        elapsed = time.perf_counter() - start
        self.changed = self.session.image != before
        self.revision += 1
        self.metrics = {k: int(metrics[k]) for k in ('calls', 'changed_pixels', 'outside_pixels')}
        self.metrics['seconds'] = elapsed

    def resource(self, route, query):
        if route == '':
            return "text/html; charset=utf-8", Path(__file__).with_name('live.html').read_bytes()
        if route == 'state':
            return 'application/json', json.dumps(self.state()).encode()
        if route == 'original.png':
            return 'image/png', encode(self.original)
        # The previous revision differs only inside this union of affected tiles.
        # Each changed CT sample belongs to at least one such tile as well.
        s = self.session
        area = np.s_[:, :]
        if (route in ('map.png', 'ct.png', 'changes.png') and s.last_box is not None
                and query == f"v={self.revision}&patch=1"):
            top, left, bottom, right = s.last_box
            area = np.s_[top:bottom, left:right]
        elif query != f"v={self.revision}":
            raise Stale("Reload to get the latest revision")
        if route == 'map.png':
            return 'image/png', encode(s.image[area])
        if route == 'ct.png':
            return 'image/png', encode(s.slab[8][area])  # original plane 14 plus local offsets
        if route == 'changes.png':
            return 'image/png', encode(self.changed[area], gold=True)
        if route == 'export.tif':
            return 'image/tiff', encode(s.image, tiff=True)
        if route == 'offsets.png':
            return 'image/png', encode(s.offsets, offsets_sha=self.sha)
        raise MissingRoute(route)


def server(editor, port=0):
    """Loopback only. No path on disk can be selected by an HTTP client."""
    lock = RLock()
    prefix = '/' + secrets.token_urlsafe(24) + '/'

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def reply(self, status, mime, body, download=None):
            self.send_response(status)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Security-Policy', "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                             "script-src 'self' 'unsafe-inline'; img-src 'self' blob: data:; "
                             "frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
            self.send_header('Referrer-Policy', 'no-referrer')
            self.send_header('X-Content-Type-Options', 'nosniff')
            if download:
                self.send_header('Content-Disposition', f'attachment; filename="{download}"')
            self.end_headers()
            self.wfile.write(body)

        def handle_request(self):
            url = urlsplit(self.path)
            if (self.headers.get("Host") != host or not url.path.startswith(prefix)
                    or url.netloc or url.scheme):
                return self.reply(404, 'text/plain', b'Not found')
            route = url.path[len(prefix):]
            download = None
            try:
                with lock:
                    if self.command == "POST":
                        if (self.headers.get('Origin') != 'http://' + host
                                or self.headers.get_content_type() != 'application/json'
                                or self.headers.get("Transfer-Encoding")):
                            return self.reply(403, 'text/plain', b'Forbidden')
                        length = int(self.headers.get('Content-Length', '0'))
                        if not 1 <= length <= 512:
                            raise ValueError('Invalid request size')
                        state = editor.change(route, json.loads(self.rfile.read(length)))
                        mime, body = 'application/json', json.dumps(state).encode()
                    else:
                        mime, body = editor.resource(route, url.query)
                        if route in ('export.tif', 'offsets.png'):
                            download = f'rapido-{editor.revision}-{route}'
            except MissingRoute:
                return self.reply(404, 'text/plain', b'Not found')
            except ValueError as exc:
                return self.reply(409 if isinstance(exc, Stale) else 400, 'application/json',
                                  json.dumps({'error':str(exc)}).encode())
            except Exception:
                return self.reply(500, 'application/json', b'{"error":"Processing failed. Reload the map."}')
            self.reply(200, mime, body, download)

        do_GET = do_POST = handle_request

    httpd = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    host = '127.0.0.1:' + str(httpd.server_port)
    return httpd, 'http://' + host + prefix


def main():
    from concurrent.futures import ThreadPoolExecutor
    import torch
    import zarr
    from . import infer
    from .live import Session

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('input', type=Path)
    ap.add_argument('checkpoint', type=Path)
    ap.add_argument('--offsets', type=Path, help='resume from a previously exported Q4 PNG')
    ap.add_argument('--port', type=int, default=0)
    args = ap.parse_args()
    z = zarr.open_group(str(args.input), mode='r')['0']
    if z.ndim != 3 or z.shape[0] != 28 or z.dtype != np.uint8 or min(z.shape[1:]) < 384:
        ap.error("Expected a complete uint8 surface [28, H, W] at level 0, H and W at least 384")
    if max(z.shape[1:]) > 16384 or int(z.shape[1]) * z.shape[2] > 64_000_000:
        ap.error("This full-resolution browser editor supports up to 64 megapixels and 16384 px per side")
    spec = json.loads((Path(__file__).resolve().parents[1] / "protocol-refresh.json").read_text())
    if infer.sha256_file(args.checkpoint) != spec["sha256"]:
        ap.error("Expected the pinned Reader V3 checkpoint from protocol-refresh.json")
    raw = np.ascontiguousarray(z[:])
    sha = raw_hash(raw)
    offsets = read_offsets(args.offsets, raw.shape[1:], sha) if args.offsets else None
    with torch.inference_mode():
        model = infer.load_v3(args.checkpoint, 'mps')
        forward = infer.make_forward(model, False)
    with ThreadPoolExecutor(max_workers=1) as pool:
        session = Session(raw, forward, pool, history=3)
        editor = Editor(session, args.input.stem, sha)
        if offsets is not None:
            editor.resume(offsets)
            del offsets
        httpd, url = server(editor, args.port)
        with httpd:
            print(url, flush=True)
            try:
                httpd.serve_forever()
            except KeyboardInterrupt:
                pass


if __name__ == '__main__':
    main()
