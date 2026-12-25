# SPDX-License-Identifier: MIT
"""Place a public max-sheet on the official scan, so that Focus can read it.

    python place_sheet.py SHEET OUT [--from Z Y X --to Z Y X]

SHEET is one folder of Forrest's max-sheets-20261223 (meta.json, x.tif, y.tif, z.tif). Those sheets were
traced on an earlier export of the December scans. The official .vcd3d.zarr of the same scan is a little
larger and mirrored in y, as Forrest's notes on the ink maps document, so the published coordinates miss it.
With the two shapes in voxels, a node moves to

    z * Z2/Z1        (Y2 - 1) - (Y2 - Y1)/2 - y        x * X2/X1

OUT is a new tifxyz with one node in four (20 voxels per cell) and -1 for missing nodes. In OUT the layers
run so that Focus gives the map that the sheet's author calls ink-reverse. PHerc0525 and PHerc1592p are built
in, because we checked those two. For another block pass both shapes and check the result yourself.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import tifffile

SHAPES = {"PHerc0525": ((10293, 8563, 8563), (10304, 8567, 8567)),
          "PHerc1592p": ((12861, 7558, 7558), (12875, 7561, 7561))}
STEP = 4


def place(x, y, z, old, new):
    """Three float32 planes on the official scan, one node in STEP, -1 where the sheet has no node."""
    x, y, z = (np.asarray(a, np.float64) for a in (x, y, z))
    ok = np.isfinite(x + y + z) & (x > 0) & (y > 0) & (z > 0)
    out = (x * new[2] / old[2], new[1] - 1 - (new[1] - old[1]) / 2 - y, z * new[0] / old[0])
    ok &= np.all([(a >= 0) & (a <= n - 1) for a, n in zip(out, new[::-1])], axis=0)
    return [np.where(ok, a, -1).astype(np.float32)[::STEP, ::STEP] for a in out]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sheet", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--from", dest="old", nargs=3, type=int, metavar=("Z", "Y", "X"))
    parser.add_argument("--to", dest="new", nargs=3, type=int, metavar=("Z", "Y", "X"))
    args = parser.parse_args(argv)
    meta = json.loads((args.sheet / "meta.json").read_text())
    block = str(meta.get("uuid", "")).split("-")[0]
    if bool(args.old) != bool(args.new):
        parser.error("give both --from and --to")
    if not args.old:
        if block not in SHAPES:
            parser.error(f"no shapes for {block or 'this sheet'}: pass --from and --to")
        args.old, args.new = SHAPES[block]
    if meta.get("scale") != [0.2, 0.2]:
        parser.error("expected a sheet with 5 voxels per cell (scale 0.2)")
    if args.out.exists():
        parser.error("OUT already exists")
    planes = place(*(tifffile.imread(args.sheet / f"{n}.tif") for n in "xyz"), args.old, args.new)
    args.out.mkdir()
    for name, plane in zip("xyz", planes):
        tifffile.imwrite(args.out / f"{name}.tif", plane)
    (args.out / "meta.json").write_text(json.dumps(dict(
        format="tifxyz", type="seg", uuid=meta.get("uuid"), scale=[0.2 / STEP] * 2, voxel_um=meta.get("voxel_um"),
        placed=dict(source_volume=meta.get("volume"), from_zyx=list(args.old), to_zyx=list(args.new))), indent=1) + "\n")
    h, w = planes[0].shape
    print(json.dumps(dict(sheet=meta.get("uuid"), nodes=[h, w], pixels=[h * 20, w * 20],
                          valid=int((planes[0] >= 0).sum()))))


if __name__ == "__main__":
    main()
