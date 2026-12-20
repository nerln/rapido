# Check a pair of surface exports

`mesh_pair.py` takes two versions of the same segment and produces Reader V3 ink maps for both:
an earlier surface and a revised surface on the same node grid. The revised map comes from an
incremental update: only the cells whose geometry changed are re-rendered, and only the 384-pixel
tiles whose rendered bytes changed are run through the model again. By default the tool also
renders and infers the revised surface from scratch, then checks that both results are
byte-identical.

It uses the shared code unchanged: `layout.py` (geometry, affected cells, chunk inventory),
`mesh_render.Volume` (the compiled kernel), `mesh_ink.InkSession` and `rapido.infer`
(forward, blend, TIFF writer). It has no rendering or inference code of its own.

## Layout

All utility files live in `mesh/`, directly below the Rapido repository root, next to the
`rapido/` package. The Reader V3 weights are expected at the root as `reader-v3.pth`.
Commands below start from the repository root.

## Inputs

| Input | Requirement |
|---|---|
| `BEFORE_DIR`, `AFTER_DIR` | Local tifxyz folders: `x.tif`, `y.tif`, `z.tif` (2-D float32, level-0 voxel coordinates, `-1` = invalid node) and an optional `meta.json`. Both grids must have the same H x W, with at least 20 nodes per axis. **Any other TIFF in the folder (`mask.tif`, other coordinate or per-node sidecars) is refused**: the tool does not interpret it and will not guess. If it is truly irrelevant, copy `x/y/z.tif` and `meta.json` to a new folder. |
| Scale | `meta.json` `"scale": [0.05, 0.05]` (one node every 20 voxels). If `meta.json` gives no scale, you must pass `--assume-scale-20`. A different scale is always refused. A median node spacing outside 10–40 voxels gives a warning. |
| Volume | If both `meta.json` files have a `volume` field, they must be equal. The values are not stored. |
| `CT_ZARR` | A local zarr v2 array (or its group, in which case `0` is used) with level 0, `|u1`, `compressor: null`, no filters, chunks `[128,128,128]`, `dimension_separator: "/"`. All required chunk files must exist and be exactly 2 097 152 bytes. Nothing is downloaded or zero-filled. |
| `--checkpoint` | The pinned Reader V3 weights (SHA-256 `ea405417…984d8a`, the same pin `rapido.reader.load_v3` uses). |
| `--out` | A new directory, not inside either surface folder or the CT store. The tool refuses if `OUT` or `OUT.partial` exists, and it never overwrites or deletes files. |

A node is valid only if none of its x, y or z values is `-1`. If only some of them are `-1`, the
node is treated as invalid and the tool prints a warning. NaN, other negative coordinates and
valid nodes at exactly (0, 0, 0) (an invalid marker in some exporters) are refused.
Single chart only: all valid nodes get chart id 1.

The output is 20 × 20 pixels per node. Grids whose output would exceed 2³¹ − 2²⁰ pixels are
refused before decoding, so every TIFF stays a classic TIFF that Pillow writes and reads back.

## Usage

```sh
cd mesh

# 1. Dry run: data preflight only. No rendering, writes nothing, prints a path-free JSON summary.
PYTHONPATH=.. python -B mesh_pair.py /data/seg_old /data/seg_new /data/scan.zarr --dry-run \
    --checkpoint ../reader-v3.pth

# 2. Real run on MPS. Default: initial map, incremental update, then the full verification.
PYTHONPATH=.. python -B mesh_pair.py /data/seg_old /data/seg_new /data/scan.zarr \
    --checkpoint ../reader-v3.pth --out /data/runs/pair-001 --label "pair 001"
```

`-B` keeps Python from writing `__pycache__` into `mesh/` and `rapido/`.

**Dry run is data-only.** A passing dry run means the inputs, the required CT chunks, the memory
estimate and (if given) the checkpoint pin are acceptable. It does not render or load the
model. It then prints `runnable here: yes` or `runnable here: NO (…)`. That line comes from the
same environment check a real run performs: PyTorch importable, `torch.mps.compile_shader`
present (PyTorch ≥ 2.6), MPS available, `rapido` importable with matching tile constants,
`mesh_render.dylib` present and loadable, and `layout`, `mesh_ink` and `mesh_render` imported
from `mesh/`. A dry run on a machine without MPS or torch still completes and reports `NO`. A
real run refuses (exit 2) if any of these checks fails.

Options:

- `--no-verify` skips the full re-render and blend. This uses less memory and time, but
  `verified` will be `false`.
- `--assume-scale-20` accepts surfaces whose `meta.json` gives no scale.
- `--no-ct-hash` skips the SHA-256 over the contents of every required chunk. Keys and sizes
  are still checked.
- `--max-memory-gb N` sets the memory limit. By default the tool refuses if the estimated
  peak exceeds 75% of physical RAM. The estimate counts 17 bytes per output pixel per slab
  held (3 slabs with verification, 2 without), the cached tile predictions, about 28 bytes per
  pixel of float32 blend buffers, images and masks, up to four float64 layouts, and 1 GiB.

Exit codes:

| Code | Meaning | On disk |
|---|---|---|
| `0` | Every check passed | `OUT/` with outputs and `report.json` |
| `1` | The run completed but a check failed | `OUT/` with outputs and `report.json` |
| `2` | Refused before any output | nothing |
| `3` | Operational error (model load, shader compile, missing chunk at render, out of memory, I/O) | `OUT.partial/` with whatever was written and `error.json` (stage and exception type only) |

The run writes into `OUT.partial/` and renames it to `OUT` only after `report.json` is
written. Nothing is deleted. Remove or move `OUT.partial/` yourself before retrying with the
same `--out`.

## Preflight

These checks run before any rendering, and also in `--dry-run`:

1. Both tifxyz folders are read with Pillow: no sidecar TIFFs, file types, dtype, x/y/z shapes,
   `-1` handling, (0, 0, 0) nodes, finite values, the scale and the output pixel bound.
2. Both surfaces have the same grid shape, matching `volume` IDs when both are present, and
   each has at least one renderable cell.
3. The CT format is checked (`.zarray` fields listed above).
4. `layout.chunk_keys` gives the exact set of chunks needed for both surfaces. Every
   `z/y/x` chunk file must be present at full size. The tool refuses if any support falls
   outside the scan.
5. Frame statistics: common valid nodes, unchanged and moved nodes, median and max
   displacement, and nodes valid only before or only after. These produce warnings, not
   refusals. Another warning is printed if more than 25% of the valid nodes have no normal.
6. A memory estimate, and the checkpoint hash if a checkpoint is given.

## Run

The run follows `bench_mesh.py`. The model is loaded with `rapido.infer.load_v3` (which
checks the hash again), wrapped with `infer.make_forward(model, False)`, warmed up twice on
synthetic tiles, and run in float32 at batch 1 on MPS with one prepare worker. Before each
timed section the tool reads one byte per 4096 of every mapped chunk, outside the clock, and
the three page checksums must match.

1. **initial**: `Volume.full(before)`, then `InkSession(slab0, …)`.
2. **update**: `Volume.revise(geo0, slab0, after)`, then `session.update(trial)`.
3. **full** (default): `Volume.full(after)`, then `rapido.infer.blend(slab1, …)`.

Each section records `render_s`, `ink_s` and `total_s`, with an MPS sync at every boundary.
These are single runs.

## Geometry (fixed by `mesh_render`, recorded in `report.json` as `geometry`)

- Pixel (r, c) samples grid position (row, col) = ((r + 0.5) / 20, (c + 0.5) / 20), bilinear in
  its cell's four corner nodes.
- The last 20 pixel rows and the last 20 pixel columns lie beyond the last cell and are 0.
- Normal n = normalize(∂/∂col × ∂/∂row), by central differences. Nodes on the grid border or
  next to an invalid node have no normal. Each pixel uses the normal of its nearest corner node,
  and pixels nearest a node without a normal are 0.
- Plane k = 0..16 is sampled at an offset of (k − 7.5) voxels along n. The normal sign follows
  grid order. A transposed or mirrored grid reverses the plane order that Reader V3 relies on.
  The tool does not detect or correct this.
- 0 means both "not rendered" and CT value 0.

## Outputs (in `--out`)

| File | Content |
|---|---|
| `before.tif`, `after.tif` | uint8 Reader V3 maps: original surface, and revised surface from the incremental update |
| `ct_before_mid.tif`, `ct_after_mid.tif` | CT plane 8 of 0..16 (offset +0.5 voxel along the normal) |
| `changed_input.tif` | 255 where any of the 17 rendered planes changed |
| `after_full.tif` | Only if the full map differs from the incremental map |
| `report.json` | Metrics, checks and hashes (see below) |

Every TIFF is written uncompressed with Pillow, decoded again with Pillow and compared with the
in-memory array.

`report.json` (`format: mesh_pair/2`) contains no file system paths, folder names, UUIDs,
segment names or raw metadata, only hashes, counts, fixed descriptions and the optional
`--label`. It contains:

- `surfaces`: for each of before and after, the SHA-256 of `x/y/z.tif` and `meta.json`, the
  hash of the decoded XYZ, grid, valid nodes and cells, partially invalid nodes, nodes
  without normal support, median node step, bbox and scale source. `volume_ids` is `equal`,
  `absent` or `one side only`.
- `frame`: the displacement statistics from preflight.
- `ct`: `.zarray` hash, shape, required, before and after chunk counts, hash of the chunk key
  list, content hash, and symlinked chunk count.
- `checkpoint_sha256` and `code_sha256`. The latter covers every loaded `.py` module from `mesh/` and
  from the imported `rapido` package (always including `infer`, `metal`, `normalize`,
  `reader` and `__init__`), plus `mesh_render.dylib`, `mesh_render.cpp` and `compile.sh`
  (`null` if absent). `rapido_sibling` says whether `rapido` was imported from `../rapido`.
- `versions` (Python, numpy, Pillow, torch, macOS, machine; TIFF codec Pillow), `geometry`,
  `max_output_pixels` and `options`.
- `timing`, `inference` (calls, invalidated, total tiles, cache bytes) and `expected`
  (per-tile `array_equal` counts computed independently of `InkSession`).
- `cells` (rerendered, appeared, disappeared) and `diff` (input pixels, prediction pixels,
  prediction pixels outside changed input, plus slab and map mismatches when verifying; slabs
  are compared one plane at a time).
- `checksums` of slabs and images, `outputs` (file and decoded hashes), peak RSS.
- `checks`, `ok`, `verified`, `warnings` and `limitations`.

`checks` includes: stable CT pages, all chunks mapped, initial, update and full call counts
equal to the independent counts, invalidations equal to tiles with different bytes, total
tiles, `slab_equal` and `map_equal` (with verification), and the TIFF round trips.

## What verification means

By default, verification checks only one thing: the incrementally updated revised map
(`after.tif`) must equal a full re-render and blend of the revised surface, done with the same
compiled kernel and `rapido.infer.blend`. `before.tif` is not compared with anything. The
kernel, the Metal forward and the model are not checked against an independent sampler, a
reference forward, VC3D or any author image.

`prediction_pixels_outside_input` is usually nonzero, and that is expected. A re-inferred tile
depends on its whole 384-pixel window, and rendered zeros (holes, the border, the last rows and
columns) enter each tile's quantile normalisation. So opening or closing a hole changes
predictions elsewhere in the same tile.

## Limitations

The tool prints these with every run and stores them in the report:

- **The same coordinate frame cannot be proven.** The tool checks grid shape, scale metadata,
  volume IDs (when both are present), CT bounds and displacement statistics. Surfaces from
  different volumes or transforms can still pass.
- Node (i, j) is assumed to mean the same parameter location in both surfaces. A re-flattened
  or re-parameterised revision still produces correct output, but nearly every cell changes and
  the update is no faster than a full run. Grids of different sizes are refused.
- Single chart only. Normal order follows the grid and is neither detected nor flipped; recto/verso
  is not asserted.
- The last 20 pixel rows and columns, the one-node grid border and rings around holes render as
  0.
- Verification scope and normalisation effects are as described above.
- Only `x/y/z.tif` and `meta.json` (`format`, `scale`, `volume`) are read. Sidecars are
  refused, never interpreted.
- The CT is used as given. Level 0 is inferred from the store layout, the content is hashed
  but not checked against an upstream manifest, and zero voxels count as data.
- Ink maps are model outputs, not readings. The tool makes no claim about accuracy or
  legibility.
- The whole grid is rendered, with no cropping, so memory grows with H × W.

## Tests

```sh
cd mesh
PYTHONPATH=.. python -B -m unittest test_mesh_pair -v
```

The tests run on CPU with synthetic data only: tiny tifxyz folders, a 256³ random raw zarr
and a fake forward function. They cover:

- refusal paths: scale, dtype, NaN, (0, 0, 0) nodes, `mask.tif` and other sidecars, output
  pixel bound, grid mismatch, volume ID mismatch, missing or short chunks, outside the scan,
  memory, checkpoint pin, existing output, `--out` inside an input
- exit 3 with `error.json` on an operational error, and a leftover `.partial` blocking reuse
- path-free reports, incremental == full on a synthetic edit, an identical pair (zero calls),
  code hash coverage, and dry-run behaviour including the `runnable here` line

The execution tests are skipped if the compiled `mesh_render.dylib` cannot be loaded. No test
needs MPS.
