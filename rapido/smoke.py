"""Check the exact inference paths on three synthetic tiles before a long run."""
import argparse

import numpy as np
import torch

from .infer import make_forward, normalize
from .reader import load_v3


@torch.inference_mode()
def check(checkpoint):
    model = load_v3(checkpoint, "mps")
    fast = make_forward(model, False)
    rng = np.random.default_rng(42)
    for name in ("uniform", "random", "border"):
        x = rng.integers(0, 256, (17, 384, 384), dtype=np.uint8)
        if name == "uniform":
            x.fill(151)
        if name == "border":
            x[:, :, :300] = 0
        tile = torch.from_numpy(normalize(x))[None, None].to("mps")
        ref, result = (forward(tile).cpu().numpy() for forward in (model, fast))
        if not (np.isfinite(result).all() and np.isfinite(ref).all()):
            raise RuntimeError(f"non-finite output for {name}")
        delta = np.abs((255 * result).astype("i") - (255 * ref).astype("i"))
        print(f"{name}: {np.count_nonzero(delta)}/{delta.size} differing, max byte delta {delta.max()}")
        if delta.max() > 1 or 1000 * np.count_nonzero(delta) > delta.size:
            raise RuntimeError(f"unexpected byte differences for {name}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint")
    check(p.parse_args().checkpoint)
