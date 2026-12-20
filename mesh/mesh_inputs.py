# SPDX-License-Identifier: MIT
"""Reconstruct paired segmentation data offline from pinned public First Letters inputs.

PHerc0306B compares V0 and V5R_rightend on the same carrier, before ARAP.
https://github.com/SirProdigle/pherc0306b-first-letters/blob/7e40c10c231b8ebe4c9ce6dbc92e4f931bee1ab3/submission/code/surface/DECISION_touchup.json
https://github.com/SirProdigle/pherc0306b-first-letters/blob/7e40c10c231b8ebe4c9ce6dbc92e4f931bee1ab3/submission/code/surface/touchup.py

PHerc0343 compares our rigid placement of w047 and w048 with the author's joined grid.
https://github.com/Nieuwlaar/pherc343-first-letters/blob/e8370f1f88a211166056df62ea6fcfffe4a1063e/outputs/concat_w047-w048_R5B2_z9500-11000.tifxyz/meta.json
https://github.com/Nieuwlaar/pherc343-first-letters/blob/e8370f1f88a211166056df62ea6fcfffe4a1063e/mesh/build_concat.py#L11-L26

Run python mesh_inputs.py ROOT to verify and summarize both pairs. No network or output files.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

XYZ_HASHES = {
    "306": ("8676b8debb515579059f2953bee8a50e51f83d9697162dd9fb67b9167ec7fdf7",
            "5602430d3081ae33480c5884b35dca42d6bbc60d6e3c07e72e6c107e3c90c2b5"),
    "343": ("3576ff3940b4799d6384846e76a23b44e821d5a59a77045e2430463c1399ed3e",
            "02c4df1123575b303a4d1183fe5535dfdaa75ab55dcdac1a49d04db3f4aa865b"),
}
JOIN = "concat_w047-w048_R5B2_z9500-11000.tifxyz"


def _hash(array):
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


def _read_inputs(root, key):
    """Only use known geometry files. Check sizes and SHA-256 before decoding."""
    prefix = f"raw/{key}/"
    if key == "306":
        files = ["carrier.npz", "track.npz", "track_m7.npz", "x_z99_w074.npy"]
    else:
        dirs = (JOIN, "w047_R5B2_z9500-11000.tifxyz", "w048_R5B2_z9500-11000.tifxyz")
        files = [f"{folder}/{name}" for folder in dirs for name in ("meta.json","x.tif","y.tif","z.tif")]
    manifest = json.loads((root / "sources.json").read_bytes())
    records = {row["path"]: row for row in manifest}
    if len(records) != len(manifest):
        raise ValueError("Duplicate source path")
    data = {}
    for file in files:
        name = prefix + file
        if name not in records:
            raise ValueError(f"Missing source record for {name}")
        row = records[name]
        buf = (root / name).read_bytes()
        if len(buf) != row["bytes"] or hashlib.sha256(buf).hexdigest() != row["sha256"]:
            raise ValueError(f"Source mismatch for {name}")
        data[file] = buf
    return data


def _right_end(assets):
    """Select the author's right-end component using only geometry (units in mm and voxels)."""
    def load(name):
        return np.load(io.BytesIO(assets[name]), allow_pickle=False)

    with load("track.npz") as original, load("track_m7.npz") as tracked:
        old, candidate = original["V0_orig"], tracked["V2_trackP"]
    with load("carrier.npz") as grid:
        point, direction, valid = grid["P"], grid["n"], grid["ok"]
        step, u0, v0 = (grid[k].item() for k in ("CELL", "U0", "V0"))
        left, right = grid["x_z84_w074"], grid["x_z84o_w074"]
    if (u0,v0,step) != (-36.0,-21.0,0.1728):
        raise ValueError("unexpected carrier origin or scale")
    reference = np.where(np.abs(left-right) <= 4, (left+right)*0.5, load("x_z99_w074.npy"))
    evidence = valid & np.isfinite(reference) & (np.abs(reference-candidate) <= 4) & (np.abs(reference-old) > 4)
    cross = ndimage.generate_binary_structure(2, 1)
    opened = ndimage.binary_opening(evidence, cross)
    regions, count = ndimage.label(ndimage.binary_dilation(opened, cross) & valid, cross)
    mask = np.zeros_like(valid)
    sizes = np.bincount(regions.ravel(), minlength=count+1)
    for index in np.flatnonzero(sizes[1:] * step**2 >= 0.5) + 1:
        rows, cols = np.nonzero(regions == index)
        if 12 <= u0 + step * cols.mean() <= 30 and abs(v0 + step * rows.mean()) <= 4:
            mask[rows, cols] = True
    if mask.sum() != 2878:
        raise ValueError("Unexpected right-end correction area")
    edge = ndimage.gaussian_filter(mask.astype(np.float64), sigma=0.175 / step)
    weight = np.clip(2 * edge, mask, 1)
    new = old * (1 - weight) + candidate * weight

    def project(offsets):
        xyz = np.asarray(point + direction * offsets[..., None], dtype="<f4", order="C")
        xyz[~valid] = -1
        return xyz, valid.astype(np.uint8, order="C")
    return project(old), project(new)


def _seam(assets):
    """Place source windows on the joined canvas, with w048 owning shared nodes."""
    def decode(folder):
        channels = []
        for axis in "xyz":
            with Image.open(io.BytesIO(assets[f"{folder}/{axis}.tif"])) as img:
                if img.format != "TIFF" or img.mode != "F":
                    raise ValueError("Expected float32 TIFF coordinates")
                channels.append(np.array(img))
        xyz = np.ascontiguousarray(np.stack(channels, axis=-1), dtype="<f4")
        valid = np.all(np.isfinite(xyz) & (xyz != -1), axis=-1) & (xyz[..., 2] > 0)
        xyz[~valid] = -1
        return xyz, valid

    final, final_valid = decode(JOIN)
    old = np.full_like(final, -1)
    ids = np.zeros(final.shape[:2], dtype=np.uint8)
    parts = json.loads(assets[JOIN + "/meta.json"])["concat"]["parts"]
    expected = [("w047_R5B2_z9500-11000",[3,119],[96,265],-2,-90),
                ("w048_R5B2_z9500-11000",[32,122],[11,175],-32,160)]
    if [(p["mesh"],p["source_rows"],p["source_cols"],p["dest_row_offset"],p["dest_col_offset"]) for p in parts] != expected:
        raise ValueError("Unrecognised chart order or bounds")
    for source, part in enumerate(parts, start=1):
        xyz, valid = decode(part["mesh"] + ".tifxyz")
        first_r, last_r = part["source_rows"]
        first_c, last_c = part["source_cols"]
        rows, cols = np.nonzero(valid[first_r:last_r+1, first_c:last_c+1])
        rows += first_r
        cols += first_c
        dest = rows + part["dest_row_offset"], cols + part["dest_col_offset"]
        if any(np.any((ix<0)|(ix>=n)) for ix,n in zip(dest,ids.shape)):
            raise ValueError("Bad destination")
        old[dest] = xyz[rows, cols]
        ids[dest] = source
    if np.any((ids==1)&(np.cumsum(ids==2,axis=1)>0)):
        raise ValueError("Overlap is incompatible with the joined chart convention")
    return (old, ids), (final, final_valid.astype(np.uint8, order="C"))


def load_pair(key, root):
    """Return ((old_xyz, old_ids), (new_xyz, new_ids)) on a grid with 20 voxels per cell.

    Arrays are C-contiguous H×W×3 float32 (XYZ in level-0 voxels) and H×W uint8.
    Invalid nodes have all coordinates -1 and ID zero. Never interpolate across IDs.
    Before the PHerc0343 join, w047 and w048 have IDs 1 and 2 respectively.
    """
    if key not in XYZ_HASHES:
        raise ValueError("Expected key '306' or '343'")
    assets = _read_inputs(Path(root), key)
    pair = (_right_end if key == "306" else _seam)(assets)
    for (xyz, ids), expected in zip(pair, XYZ_HASHES[key]):
        if _hash(xyz) != expected or not np.array_equal(ids > 0, xyz[..., 2] > 0):
            raise ValueError(f"Reconstructed geometry mismatch for {key}")
    return pair


def summary(key, root):
    pair = load_pair(key, root)
    change = np.any(pair[0][0] != pair[1][0], axis=2)
    rows, cols = np.nonzero(change)
    return dict(shape=list(change.shape), changed=int(change.sum()),
                box_yxyx_exclusive=[int(rows.min()), int(cols.min()), int(rows.max()+1), int(cols.max()+1)],
                states=[dict(xyz_sha256=_hash(xyz), id_sha256=_hash(ids), valid=int(np.count_nonzero(ids)),
                             counts=np.bincount(ids.ravel()).tolist()) for xyz, ids in pair])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check paired segmentation fixtures offline.")
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps({key: summary(key, args.root) for key in XYZ_HASHES}, indent=2))
