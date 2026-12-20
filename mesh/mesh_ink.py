# SPDX-License-Identifier: MIT
"""Incremental Reader V3 inference for successive renders on the same pixel grid."""
from concurrent.futures import wait
from threading import Lock
from typing import NamedTuple

import numpy as np
import torch

from rapido import infer

TILE = infer.TILE


class _State(NamedTuple):
    slab: np.ndarray
    predictions: dict
    image: np.ndarray
    calls: int
    invalidated: int


def _validate(slab):
    if (not isinstance(slab, np.ndarray) or slab.dtype != np.uint8 or slab.ndim != 3
            or slab.shape[0] != infer.Z1 - infer.Z0 or min(slab.shape[1:]) < TILE):
        raise ValueError(f"Expected uint8 [17,H,W] with H and W at least {TILE}")


def _dirty(before, after, tiles):
    # One exact byte comparison per sample, even where windows overlap.
    # Of the two H x W boolean buffers, only 'changed' persists across planes.
    changed = np.not_equal(before[0], after[0])
    scratch = np.empty_like(changed)
    for z in range(1, before.shape[0]):
        np.not_equal(before[z], after[z], out=scratch)
        np.logical_or(changed, scratch, out=changed)
    return [(y, x) for y, x in tiles if changed[y:y + TILE, x:x + TILE].any()]


class InkSession:
    """Keep predictions for nonempty tiles across updates of an entire 17-plane slab.

    The caller owns the pool and keeps the model, weights and device fixed. The
    current slab is borrowed, not copied. Keep it immutable, including through
    aliases, until a successful update replaces it. Each update requires a
    separate slab with the same shape. A failed operation leaves the preceding
    slab, image, cache and counters in force. Output images are read-only.

    On initialization every tile counts as invalidated. Calls count fresh
    nonempty inferences. Cache bytes count only retained float32 predictions.
    """

    def __init__(self, slab, forward, pool, device="mps"):
        _validate(slab)
        h, w = slab.shape[1:]
        self._forward, self._pool, self._device = forward, pool, device
        self._lock = Lock()
        self._tiles = [(y, x) for y in infer.starts(h) for x in infer.starts(w)]
        self._weight = infer.hann_weight()
        self._state = self._build(slab, self._tiles, {})

    @property
    def total(self):
        return len(self._tiles)

    @property
    def image(self):
        return self._state.image.view()

    @property
    def calls(self):
        return self._state.calls

    @property
    def invalidated(self):
        return self._state.invalidated

    @property
    def cache_bytes(self):
        return sum(p.nbytes for p in self._state.predictions.values())

    def update(self, slab):
        """Invalidate exactly the windows with changed sampled bytes, then blend."""
        _validate(slab)
        with self._lock:
            old = self._state
            if old.slab.shape != slab.shape:
                raise ValueError("Slab grid changed")
            if np.shares_memory(old.slab, slab):
                raise ValueError("Supply a separate new slab")
            changed = _dirty(old.slab, slab, self._tiles)
            self._state = self._build(slab, changed, old.predictions.copy())
            return self.image

    @torch.inference_mode()
    def _build(self, slab, changed, predictions):
        calls = 0
        pending = None
        if changed:
            pending = self._pool.submit(infer.prepare, slab, *changed[0])
        try:
            for i, tile in enumerate(changed):
                cur = pending.result()
                pending = (self._pool.submit(infer.prepare, slab, *changed[i + 1])
                           if i + 1 < len(changed) else None)
                if cur is None:
                    predictions.pop(tile, None)
                    continue
                result = self._forward(cur.to(self._device))
                if not isinstance(result, torch.Tensor) or tuple(result.shape) != (1, TILE, TILE):
                    raise ValueError("Invalid prediction shape")
                p = result.float().cpu().numpy()[0].copy()
                if not np.isfinite(p).all():
                    raise ValueError("Non-finite prediction")
                p.flags.writeable = False
                predictions[tile] = p
                calls += 1
                del result, cur
        finally:
            # A failed forward must not leave the worker reading a rejected slab.
            if pending is not None and not pending.cancel():
                wait([pending])

        # Match infer.blend exactly, including order, float32 and truncation.
        total = np.zeros(slab.shape[1:], np.float32)
        norm = np.zeros_like(total)
        for y, x in self._tiles:
            p = predictions.get((y, x))
            if p is None:
                continue
            box = np.s_[y:y + TILE, x:x + TILE]
            total[box] += self._weight * p
            norm[box] += self._weight
        out = np.zeros_like(total)
        np.divide(total, norm, out=out, where=norm > 0)
        image = (np.clip(out, 0, 1) * 255).astype("u1")
        image.flags.writeable = False
        return _State(slab, predictions, image, calls, len(changed))
