# SPDX-License-Identifier: MIT
"""Repeat the 19 published PHerc0343 windows on the compressed copy of the scan and compare them.

    PYTHONPATH=.. python check_vcd3d.py SURFACE --cache DIR [--checkpoint reader-v3.pth] [--device mps] [--out NEW.json]

SURFACE is the tifxyz folder of get_focus_example.py. The reference is evidence/focus/343.json, written on
18 December 2026 from the uncompressed scan. For every window the SHA-256 of the centre CT plane and of the
prediction are compared with the saved ones. Without --checkpoint no model runs and only the CT planes count.
Predictions are comparable only on the device and software of the reference (Apple M4, MPS). Exit code 1 if
any window differs.
"""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
URL = ("https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343/volumes/"
       "20250521140437-8.640um-1.2m-116keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0")


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("surface", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", choices=["mps", "cpu", "cuda"], default="mps")
    parser.add_argument("--out", type=Path, help="New JSON file")
    args = parser.parse_args()
    if args.out and args.out.exists():
        parser.error("--out already exists")
    from focus import Focus, TILE
    from focus_vcd3d import PublicVcd3d
    from mesh_session import read_surface
    from rapido import infer
    import torch

    saved = json.loads((HERE.parent / "evidence/focus/343.json").read_text())
    surface, _ = read_surface(args.surface, False)
    source = PublicVcd3d(URL, args.cache)
    if list(source.shape) != saved["ct_shape"]:
        parser.error("the compressed scan has a different shape")
    if args.checkpoint:
        forward = infer.make_forward(infer.load_v3(args.checkpoint, args.device), args.device != "mps")
    else:
        args.device, forward = "cpu", lambda tile: torch.zeros(1, TILE, TILE)
    session = Focus(surface.mesh, source.shape, source, forward, device=args.device, cache_tiles=saved["cache_tiles"])
    rows, blocks, cubes = [], set(), set()
    for r in saved["rows"]:
        box = r["x"], r["y"], r["w"], r["h"]
        plan = session.plan(*box)
        blocks.update(plan["keys"])
        cubes.update(plan["cubes"])
        ink, ct, stats = session.read(*box)
        row = dict(i=r["i"], x=box[0], y=box[1], w=box[2], h=box[3], ct_equal=digest(ct) == r["sha"]["ct"],
                   ink_equal=digest(ink) == r["sha"]["focus"] if args.checkpoint else None,
                   calls=stats["calls"] if args.checkpoint else None)
        rows.append(row)
        print(json.dumps(row), flush=True)
    total = dict(windows=len(rows), ct_equal=sum(r["ct_equal"] for r in rows),
                 ink_equal=sum(r["ink_equal"] for r in rows) if args.checkpoint else None,
                 blocks_128=len(blocks), raw_block_bytes=len(blocks) * 128 ** 3,
                 cubes_64=len(cubes), compressed_cube_bytes=source.weigh(cubes))
    print(json.dumps(total))
    if args.out:
        args.out.write_text(json.dumps(dict(
            url=URL, reference="evidence/focus/343.json", device=args.device, torch=str(torch.__version__),
            zarr_json_sha256=source.report()["metadata_sha256"], total=total, rows=rows), indent=1) + "\n")
    same = [r["ct_equal"] and r["ink_equal"] is not False for r in rows]
    raise SystemExit(0 if all(same) else 1)


if __name__ == "__main__":
    main()
