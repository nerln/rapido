# SPDX-License-Identifier: MIT
"""Live, exact and reversible surface depth edits on an already rendered Reader V3 slab.

A Session keeps in RAM the raw 28-plane volume (by reference), per-pixel depth offsets, the sampled
17-plane slab, every nonempty float32 tile prediction and the uint8 map. An edit resamples raw only
where offsets change, calls the model only for tiles whose sampled bytes changed, and re-blends only
the union of those tiles from cached predictions in infer.blend's order and float32 arithmetic. So
session.image always equals infer.blend(session.slab, forward, pool, device)[0] byte for byte.
Undo restores saved arrays and predictions without inference.
"""
import threading
from collections import deque
from typing import NamedTuple, Optional

import numpy as np
import torch

from . import infer

TILE = infer.TILE
Q = 16  # offsets are in sixteenths of a layer
MAX_OFFSET = 5 * Q
PLANES = infer.Z1 - infer.Z0


# ---- pure helpers ------------------------------------------------------------------------------

def sample(raw, offsets):
    """Sample output planes Z0..Z1-1 of raw [28,h,w] shifted by int16 Q4 offsets [h,w] -> uint8 [17,h,w].

    Source position 16*z + offset: floor to the lower plane, linear interpolation with the fraction,
    rounding half up in uint16 arithmetic. Positive offsets sample deeper (higher z) planes.
    Works on any rectangular subarray (raw[:, a:b, c:d], offsets[a:b, c:d]).
    """
    if not (isinstance(raw, np.ndarray) and raw.dtype == np.uint8 and raw.ndim == 3
            and raw.shape[0] == infer.DEPTH_IN):
        raise ValueError(f"raw must be a uint8 array [{infer.DEPTH_IN}, h, w]")
    if not (isinstance(offsets, np.ndarray) and offsets.dtype == np.int16 and offsets.shape == raw.shape[1:]):
        raise ValueError("offsets must be an int16 array matching raw's [h, w]")
    if offsets.size and (offsets.min() < -MAX_OFFSET or offsets.max() > MAX_OFFSET):
        raise ValueError(f"offsets must lie in [-{MAX_OFFSET}, {MAX_OFFSET}]")
    out = np.empty((PLANES,) + offsets.shape, np.uint8)
    off = offsets.astype(np.int32)
    for k, z in enumerate(range(infer.Z0, infer.Z1)):
        s = off + Q * z
        lo = s >> 4  # floor division by 16
        f = (s & 15).astype(np.uint16)
        a = np.take_along_axis(raw, lo[None], 0)[0].astype(np.uint16)
        b = np.take_along_axis(raw, np.minimum(lo + 1, infer.DEPTH_IN - 1)[None], 0)[0].astype(np.uint16)
        out[k] = ((a * (Q - f) + b * f + 8) >> 4).astype(np.uint8)  # max 255*16+8 fits uint16
    return out


def _int(v, lo, hi, name):
    if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or not lo <= v <= hi:
        raise ValueError(f"{name} must be an integer in [{lo}, {hi}]")
    return int(v)


def _tile_box(t):
    return (t[0], t[1], t[0] + TILE, t[1] + TILE)


def _intersect(a, b):
    """Intersection of half-open boxes (y0, x0, y1, x1), or None if empty."""
    y0, x0, y1, x1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    return (y0, x0, y1, x1) if y0 < y1 and x0 < x1 else None


def _rel(inner, outer):
    """Slices of `inner` in the frame of `outer`."""
    return np.s_[inner[0] - outer[0]:inner[2] - outer[0], inner[1] - outer[1]:inner[3] - outer[1]]


def _sl(box):
    return np.s_[box[0]:box[2], box[1]:box[3]]


def _readonly(a):
    v = a.view()
    v.flags.writeable = False
    return v


def _result(calls, invalidated, changed, outside):
    return dict(calls=int(calls), invalidated=int(invalidated), changed_pixels=int(changed),
                outside_pixels=int(outside))


def _count(img_changed, ibox, offmask, obox):
    """(changed output pixels, those not on a changed offset pixel)."""
    if ibox is None:
        return 0, 0
    total = int(img_changed.sum())
    part = _intersect(ibox, obox)
    if part is None:
        return total, total
    return total, total - int((img_changed[_rel(part, ibox)] & offmask[_rel(part, obox)]).sum())


class _Step(NamedTuple):
    """Everything an edit overwrote: offsets/slab over obox, map over ibox, predictions of its tiles."""
    obox: tuple
    offsets: np.ndarray
    slab: np.ndarray
    ibox: Optional[tuple]
    image: Optional[np.ndarray]
    preds: dict

    @property
    def box(self):
        return self.ibox or self.obox

    @property
    def nbytes(self):
        n = self.offsets.nbytes + self.slab.nbytes + (0 if self.image is None else self.image.nbytes)
        return n + sum(p.nbytes for p in self.preds.values() if p is not None)


# ---- session -----------------------------------------------------------------------------------

class Session:
    """Editable depth offsets over a rendered slab, with an exact map and bounded undo.

    raw: C-order uint8 [28, H, W], H, W >= 384, kept by reference and must not be modified.
    forward: the infer.blend callable (normalized tile tensor -> torch [1, 384, 384] after sigmoid).
    pool: externally owned executor used only for tile normalization; the model runs in the
    calling thread. Commands are synchronous and serialized; a failed command leaves state untouched.
    """

    def __init__(self, raw, forward, pool, device="mps", history=12):
        if not (isinstance(raw, np.ndarray) and raw.dtype == np.uint8 and raw.ndim == 3
                and raw.shape[0] == infer.DEPTH_IN and min(raw.shape[1:]) >= TILE and raw.flags.c_contiguous):
            raise ValueError(f"raw must be a C-order uint8 array [{infer.DEPTH_IN}, H, W] with H, W >= {TILE}")
        history = _int(history, 0, 1 << 30, "history")
        h, w = raw.shape[1:]
        self._raw, self._forward, self._pool, self._device = raw, forward, pool, device
        self._lock = threading.Lock()
        self._history = deque(maxlen=history)
        self._tiles = [(y, x) for y in infer.starts(h) for x in infer.starts(w)]  # infer.blend order
        self._weight = infer.hann_weight()
        self._offsets = np.zeros((h, w), np.int16)
        self._slab = raw[infer.Z0:infer.Z1].copy()
        preds = self._predict(self._tiles, lambda y, x: self._slab[:, y:y + TILE, x:x + TILE])
        self._preds = {t: p for t, p in preds.items() if p is not None}
        _, _, self._image = self._blend_box(self._tiles, self._preds)
        self.last_box = (0, 0, h, w)

    # -- read-only state

    @property
    def image(self):
        return _readonly(self._image)

    @property
    def offsets(self):
        return _readonly(self._offsets)

    @property
    def slab(self):
        return _readonly(self._slab)

    @property
    def cache_bytes(self):
        return int(sum(p.nbytes for p in self._preds.values()))

    @property
    def history_bytes(self):
        return int(sum(s.nbytes for s in self._history))

    @property
    def undo_depth(self):
        return len(self._history)

    # -- commands

    def clear_history(self):
        """Keep the current state as the undo baseline after importing a saved field."""
        with self._lock:
            self._history.clear()

    def apply(self, y0, x0, values):
        """Set offsets[y0:y0+h, x0:x0+w] to the int16 field `values` (absolute, in [-80, 80])."""
        if not (isinstance(values, np.ndarray) and values.dtype == np.int16 and values.ndim == 2 and values.size):
            raise ValueError("values must be a nonempty 2-D int16 array")
        h, w = self._offsets.shape
        y0 = _int(y0, 0, h - values.shape[0], "y0")
        x0 = _int(x0, 0, w - values.shape[1], "x0")
        if values.min() < -MAX_OFFSET or values.max() > MAX_OFFSET:
            raise ValueError(f"values must lie in [-{MAX_OFFSET}, {MAX_OFFSET}]")
        with self._lock:
            return self._update(y0, x0, values)

    def brush(self, y, x, radius, delta):
        """Add round(16*delta*w) with w = max(0, 1 - d^2/r^2)^2 around (y, x), clipped to [-80, 80]."""
        h, w = self._offsets.shape
        y, x = _int(y, 0, h - 1, "y"), _int(x, 0, w - 1, "x")
        r = _int(radius, 1, TILE, "radius")
        d = _int(delta, -5, 5, "delta")
        ya, yb, xa, xb = max(0, y - r), min(h, y + r + 1), max(0, x - r), min(w, x + r + 1)
        yy, xx = np.ogrid[ya:yb, xa:xb]
        fall = np.maximum(0.0, 1.0 - ((yy - y) ** 2 + (xx - x) ** 2) / r ** 2) ** 2
        with self._lock:
            field = self._offsets[ya:yb, xa:xb] + np.rint(Q * d * fall)
            return self._update(ya, xa, np.clip(field, -MAX_OFFSET, MAX_OFFSET).astype(np.int16))

    def undo(self):
        """Restore the state before the last effective edit, without inference."""
        with self._lock:
            if not self._history:
                raise ValueError("nothing to undo")
            step = self._history.pop()
            osl = (slice(None),) + _sl(step.obox)
            offmask = self._offsets[osl[1:]] != step.offsets
            img_changed = None if step.ibox is None else self._image[_sl(step.ibox)] != step.image
            changed, outside = _count(img_changed, step.ibox, offmask, step.obox)
            self._offsets[osl[1:]] = step.offsets
            self._slab[osl] = step.slab
            if step.ibox is not None:
                self._image[_sl(step.ibox)] = step.image
            for t, p in step.preds.items():
                self._set_pred(t, p)
            self.last_box = step.box
            return _result(0, len(step.preds), changed, outside)

    # -- internals

    def _update(self, y0, x0, values):
        """Set an absolute offset field; compute everything first, then commit."""
        h, w = values.shape
        diff = values != self._offsets[y0:y0 + h, x0:x0 + w]
        if not diff.any():
            self.last_box = None
            return _result(0, 0, 0, 0)
        rows, cols = np.flatnonzero(diff.any(1)), np.flatnonzero(diff.any(0))
        r0, r1, c0, c1 = int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1
        obox = (y0 + r0, x0 + c0, y0 + r1, x0 + c1)
        osl = (slice(None),) + _sl(obox)
        offmask = diff[r0:r1, c0:c1]
        new_off = values[r0:r1, c0:c1].copy()
        new_slab = sample(self._raw[osl], new_off)
        changed = (new_slab != self._slab[osl]).any(0)

        def hit(t):
            part = _intersect(_tile_box(t), obox)
            return part is not None and bool(changed[_rel(part, obox)].any())

        def source(y, x):
            tile = self._slab[:, y:y + TILE, x:x + TILE].copy()
            part = _intersect(_tile_box((y, x)), obox)
            tile[(slice(None),) + _rel(part, (y, x))] = new_slab[(slice(None),) + _rel(part, obox)]
            return tile

        inval = [t for t in self._tiles if hit(t)]
        new_preds = self._predict(inval, source)
        ibox = old_img = new_img = img_changed = None
        if inval:
            ibox, mask, blended = self._blend_box(inval, {**self._preds, **new_preds})
            old_img = self._image[_sl(ibox)].copy()
            new_img = np.where(mask, blended, old_img)
            img_changed = new_img != old_img
        n_changed, outside = _count(img_changed, ibox, offmask, obox)

        step = _Step(obox, self._offsets[osl[1:]].copy(), self._slab[osl].copy(), ibox, old_img,
                     {t: self._preds.get(t) for t in inval})
        self._history.append(step)
        self._offsets[osl[1:]] = new_off
        self._slab[osl] = new_slab
        if ibox is not None:
            self._image[_sl(ibox)] = new_img
        for t, p in new_preds.items():
            self._set_pred(t, p)
        self.last_box = step.box
        calls = sum(p is not None for p in new_preds.values())
        return _result(calls, len(inval), n_changed, outside)

    def _set_pred(self, t, p):
        if p is None:
            self._preds.pop(t, None)
        else:
            self._preds[t] = p

    @torch.inference_mode()
    def _predict(self, tiles, source):
        """{tile: read-only float32 [384, 384] prediction, or None if empty}; prefetches one tile."""
        out = {}
        if not tiles:
            return out
        nxt = self._pool.submit(infer.prepare, source(*tiles[0]), 0, 0)
        for i, t in enumerate(tiles):
            cur = nxt.result()
            nxt = self._pool.submit(infer.prepare, source(*tiles[i + 1]), 0, 0) if i + 1 < len(tiles) else None
            out[t] = None if cur is None else self._run(cur)
        return out

    def _run(self, x):
        y = self._forward(x.to(self._device))
        if not isinstance(y, torch.Tensor) or tuple(y.shape) != (1, TILE, TILE):
            raise ValueError("Invalid prediction")
        p = np.array(y.float().cpu().numpy()[0], dtype=np.float32)  # private copy
        if not np.isfinite(p).all():
            raise ValueError("Invalid prediction")
        p.flags.writeable = False
        return p

    def _blend_box(self, tiles, preds):
        """infer.blend restricted to the union of `tiles` -> (bbox, union mask, uint8 map over bbox).

        Every tile overlapping the union contributes in infer.blend's order with the same float32
        operations, so pixels under the mask equal the full blend exactly.
        """
        box = (min(t[0] for t in tiles), min(t[1] for t in tiles),
               max(t[0] for t in tiles) + TILE, max(t[1] for t in tiles) + TILE)
        shape = (box[2] - box[0], box[3] - box[1])
        mask = np.zeros(shape, bool)
        for t in tiles:
            mask[_rel(_tile_box(t), box)] = True
        total = np.zeros(shape, np.float32)
        norm = np.zeros_like(total)
        for t in self._tiles:
            p = preds.get(t)
            part = None if p is None else _intersect(_tile_box(t), box)
            if part is None:
                continue  # empty tile or no overlap: no contribution
            dst, src = _rel(part, box), _rel(part, _tile_box(t))
            m = mask[dst]
            if m.any():
                wt = self._weight[src]
                total[dst][m] += (wt * p[src])[m]
                norm[dst][m] += wt[m]
        out = np.zeros_like(total)
        np.divide(total, norm, out=out, where=norm > 0)
        return box, mask, (np.clip(out, 0, 1) * 255).astype("u1")  # truncating cast, as infer.blend
