"""Generate scientific plots from the saved round-one maps and benchmark record."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

INK, MUTED, GRID, PAPER = "#172532", "#455965", "#cdd6d6", "#f7f8f4"
COLORS = {"reference": "#657684", "metal": "#007469"}


def canvas(w, h):
    return plt.figure(figsize=(w, h), facecolor=PAPER, dpi=154)


def title(fig, x, y, s, size=13, bold=False, color=INK, **kw):
    fig.text(x, y, s, size=size, color=color, va="top",
             fontweight="bold" if bold else "regular", **kw)


def times(report, folder):
    fig = canvas(12, 4.35)
    title(fig, .035, .946, "Reader V3   /   Time to write one complete ink map", 20, True)
    title(fig, .035, .84, "Apple M4     ·     Seconds from Zarr read to TIFF write     ·     Bars show medians, dots show all three runs", 12, color=MUTED)
    values = report["median_compute_seconds"]
    max_s = max(r["compute_seconds"] for r in report["runs"])
    for col, (name, row) in enumerate(values.items()):
        x = .035 + .49*col
        title(fig, x, .703, name, 15, True)
        title(fig, x+.425, .704, f'{report["median_ratio_reference_over_metal"][name]:.2f}×', 16, True,
              COLORS["metal"], ha="right")
        ax = fig.add_axes((x+.094, .145, .335, .445), facecolor=PAPER)
        ax.set_xlim(0, max_s*1.27)
        ax.set_ylim(-.6, 1.6)
        for k, mode in enumerate(("reference", "metal")):
            seconds = row[mode]
            ax.barh(1-k, seconds, height=.54, color=COLORS[mode])
            runs = [r["compute_seconds"] for r in report["runs"]
                    if r["name"] == name and r["mode"] == mode]
            ax.scatter(runs, 1-k+np.linspace(-.15,.15,3), s=32, linewidth=.9,
                       edgecolor=INK, color="white", zorder=5)
            ax.text(max(runs)+max_s*.04, 1-k, f"{seconds:.1f}", va="center", color=INK, fontsize=11, weight="bold")
        ax.set_yticks([1, 0], ["PyTorch", "Rapido"])
        ax.tick_params(axis="both", colors=MUTED, labelsize=11, length=0, pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, lw=.8)
        ax.spines[:].set_visible(False)
    fig.savefig(folder / "time.png")
    plt.close(fig)


def crop(ref, side=768):
    # Maximize variation on the reference alone over a grid of disjoint squares.
    _, y, x = max((ref[y:y+side, x:x+side].var(), y, x)
                  for y in range(0, ref.shape[0]-side+1, side)
                  for x in range(0, ref.shape[1]-side+1, side))
    return y, x


def frame(maps, key):
    path = maps / (key+".tif")
    receipt = json.loads((maps / (key+".tif.json")).read_text())
    if sha256(path.read_bytes()).hexdigest() != receipt["tiff_sha256"]:
        raise ValueError(f"{key} hash mismatch")
    with Image.open(path) as im:
        return np.array(im)


def panels(report, maps, folder):
    fig = canvas(12, 10.1)
    title(fig, .035, .975, "Ink predictions   /   Same weights and input", 20, True)
    title(fig, .035, .93, "Round 1    ·    Matched 768 × 768 crops in grayscale (0–255)    ·    Right column marks changed pixels across the full map", 11.6, color=MUTED)
    for i, label in enumerate(["PyTorch MPS", "Rapido", "All differences"]):
        title(fig, .035+.32*i, .876, label, 14, True)
    for j, name in enumerate(report["median_compute_seconds"]):
        base = name + ".1."
        ref, fast = (frame(maps, base+mode) for mode in ("reference", "metal"))
        y, x = crop(ref)
        top = .839 - .405*j
        for i, im in enumerate([ref, fast]):
            ax = fig.add_axes((.035+.32*i, top-.348, .293, .348))
            ax.imshow(im[y:y+768,x:x+768], cmap="gray", vmin=0, vmax=255, interpolation="antialiased")
            ax.set_axis_off()
        ax = fig.add_axes((.675, top-.348, .293, .348), facecolor="#102633")
        yy, xx = np.where(ref != fast)
        ax.scatter(xx, yy, marker="o", s=2.2, color="#ffc34c", linewidths=0)
        ax.set(xlim=(-.5,ref.shape[1]-.5), ylim=(ref.shape[0]-.5,-.5), aspect="equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        m = next(p["full"] for p in report["pairs"] if p["name"] == name and p["round"] == 1)
        title(fig, .035, top-.357, name, 12, True)
        title(fig, .355, top-.357, f"Crop origin   x {x:,}    y {y:,}", 11, color=MUTED)
        title(fig, .675, top-.357, f'{m["differing"]:,} of {m["pixels"]:,}    ·    max Δ {m["max_abs"]}', 11, True)
    fig.savefig(folder / "maps.png")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("maps", type=Path)
    p.add_argument("score", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    report = json.loads(args.score.read_text())
    locked = json.loads(args.score.with_name("run-hashes.json").read_text())
    for name in report["median_compute_seconds"]:
        for mode in ("reference", "metal"):
            path = args.maps / f"{name}.1.{mode}.tif"
            if sha256(path.read_bytes()).hexdigest() != locked[path.name]:
                raise ValueError(f"{path.name} differs from the pre-score inventory")
    if report["verdict"] != "PASS" or report["failed_checks"]:
        raise ValueError("the release plots require a passed benchmark")
    args.output.mkdir(exist_ok=False)
    times(report, args.output)
    panels(report, args.maps, args.output)
