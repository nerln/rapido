# Update Reader V3 as new surface revisions arrive

## What it does

Rapido keeps the model and the previous map in memory while it follows a single registered surface.

1. Rapido loads the starting tifxyz folder with `mesh_pair.load_surface`. The folder's files are hashed before and after decoding, and the load is refused if they differ.
2. It opens the CT with `mesh_pair.open_ct`, which accepts only a raw uint8 zarr v2 level-0 array with 128³ chunks and a '/' separator.
3. It checks the estimated peak memory, the chunk limit and that the trilinear support lies inside the CT. It maps the CT chunks inside conservative bounds around each surface cell. These bounds may include chunks that the renderer never samples.
4. It checks the checkpoint against the pinned Reader V3 SHA-256. `rapido.infer.load_v3` checks it again when loading.
5. It renders and infers once, then writes `OUT/0000/map.tif` and `OUT/0000/report.json`.
6. It prints `ready`, then reads **one complete tifxyz folder path per stdin line** until EOF. For each revision, Rapido performs the following steps.
   - re-checks the CT `.zarray` hash and the inode, size and mtime of every chunk it has mapped
   - loads and checks the new folder: same grid, same scale source, and the same frame metadata (`format`, `scale`, `type`, `volume`, and whether `meta.json` exists)
   - maps and hashes only the chunks that are newly required
   - calls `Volume.revise(previous_geo, previous_slab, mesh)`, then `InkSession.update(new_slab)`
   - writes `OUT/NNNN/{map.tif, report.json}`

   Each update starts from the last successful state and returns a complete map.
7. It stops at EOF (exit 0) or at the first problem. Exit 2 means the input was refused. Exit 1 means a check failed or a runtime error occurred. Nothing is retried.

### Sparse CT volumes

The session stops if any chunk in those bounds lacks a local file. A [Zarr v2 store](https://zarr-specs.readthedocs.io/en/latest/v2/v2.0.html) can legally omit chunks that read as the array's fill value. Rapido cannot tell such an omission from an incomplete local download. Check that the files are present before starting a session.

We tried preparing two native tifxyz exports for PHerc0172 w084, the original and [SharpMeow’s automated revision](https://huggingface.co/datasets/SharpMeow/vesuvius-snapped-labels/blob/296d0f788a3564beeb4f615a368bd4e935590f48/PHerc0172/20250926145427-w084_20250926145427439_flatboi/release.json). The [masked CT volume](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0172/volumes/20241024131838-7.910um-53keV-masked.zarr/0/.zarray) specifies a fill value of zero. The public store returned HTTP 404 for `0/75/43/51`. Our preparation protocol required an object for every planned chunk, so we stopped before starting the session. We have no inference or reuse result for this pair.

### Retained state

The process keeps the previous layout, the slab, the cached tile predictions (inside `InkSession`), the map and the surface. It never reloads a prior path from disk as prior state.

If you submit the same path again after overwriting it, it is a new revision. The diff is against the in-memory state, the report records `same_path_as` and `content_changed_since_last_use`, and earlier revision folders are left alone.

### Output safety

- `--out` must not exist. Each revision is written into `OUT/.NNNN.partial/`, with exclusive-create for every file, and renamed to `NNNN` only once complete.
- A failed `--check` renames it to `NNNN.failed` instead, and the process exits 1.
- A crash in the middle of a write leaves a `.partial` folder. It is never deleted or reused.
- Nothing is overwritten or deleted. Completed revisions are never touched again.

### `--check` (explicit full verification)

With `--check`, every step also does a full `Volume.full` re-render and runs public `rapido.infer.blend` on it. The step then requires:
- a byte-equal slab and map
- correct tile counts, compared against `mesh_pair.independent_counts`

Without `--check`, the baseline is never recomputed.

## Report contents (`report.json`, per step)

- **Input:** file SHA-256s, decoded XYZ SHA-256, grid size, valid nodes and cells, bbox, and path-reuse flags.
- **Geometry:** frame statistics against the previous surface.
- **Cells:** total, re-rendered, appeared, disappeared.
- **Tiles:** total, invalidated, inference calls, and cache bytes.
- **Pixels:** changed input pixels (any of the 17 planes), changed map pixels, and map changes outside changed input.
- **CT:**
  - the `.zarray` hash and the required, new and mapped chunk counts
  - a key-list hash and the first 20 new keys
  - a combined content hash of all mapped chunks, which needs every chunk hashed when first mapped
- **Timings:** `render_s`, `ink_s` and `total_s`, measured with a device sync at each boundary. `prepare_s`, `hash_s` and `check_s` are reported separately. The `excluded` list says what is outside `total_s`.
- **Provenance:**
  - slab and map SHA-256, the `map.tif` file and decoded hashes, and a TIFF round-trip check
  - `previous.report_sha256`, which chains each report to the one before
  - code hashes (including the compiled dylib) and the limitations list, in `0000` only
- **Memory:** the estimated peak, the limit and the peak RSS.

No filesystem paths are written to reports. The optional `--label` refuses `/ \ ~` and is limited to 120 characters. Error messages on stderr may include `OSError` paths.

## Try it on Apple silicon

Start from the repository root with Python 3.12 and Apple command line tools installed. The example creates an artificial scan of about 42 MB and three registered surfaces. It exercises the real model without downloading either scroll. It is a software check only.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r mesh/requirements.txt
curl -fsSL --retry 2 'https://huggingface.co/domenicor046/reader-v3/resolve/aee1d64bced4eb35546348f3d276b9e2a0b99c46/reader-v3.pth' -o reader-v3.pth
cd mesh
export PYTHONPATH=..
sh compile.sh
python make_example.py example
printf '%s\n' example/v1.tifxyz example/v2.tifxyz example/v0.tifxyz example/v0.tifxyz | python mesh_session.py example/v0.tifxyz example/volume.zarr --checkpoint ../reader-v3.pth --out revisions --check
cmp revisions/0000/map.tif revisions/0003/map.tif
cmp revisions/0000/map.tif revisions/0004/map.tif
```

Look for five CHECKED lines. The first is the starting map. The next two revise the geometry. The fourth returns to the starting surface. The last submits it again and needs zero new predictions on the incremental path. Each cmp command exits silently on success. Use a fresh output directory for another session.

## Follow a real export on PHerc0343

The [integration check](../evidence/mesh/session/CHECK.md) uses the same scan as one of the replays with a different starting surface. We placed w047 alone on the destination canvas, leaving the w048 area blank and reserving overlap for w048. We then passed the original joined tifxyz export to the session twice. The revision added 275 CT blocks to 699 already mapped and changed 7,198,119 predicted pixels. The sampled slab and the map matched the saved full-run SHA-256 values. The repeat added no blocks and needed zero model calls. See the [three reports](../evidence/mesh/session/) and [hash comparison](../evidence/mesh/session/session-check.json).

With the [replay inputs](REPLAY.md) downloaded, the environment active and the renderer built, run from `mesh/`. The command below uses the ordinary session path. The final check compares its outputs against the saved reference on the original Mac software stack. A difference on another build is reported as an error. It does not rerun inference.

```sh
export PYTHONPATH=..
joined=$(python session_example.py prepare chart47.tifxyz)
python mesh_pair.py chart47.tifxyz "$joined" ct/343 --dry-run --checkpoint ../reader-v3.pth
printf '%s\n' "$joined" "$joined" | python mesh_session.py chart47.tifxyz ct/343 --checkpoint ../reader-v3.pth --out joined-session
python session_example.py check joined-session
```

This check reuses the benchmark's target map. It tests a real file and the session interface on one registered chart. It is not a third independent surface or a speed measurement.

## Use your own registered exports

Remain in `mesh/` with the environment above. See [supported inputs](README-PAIR.md#inputs). Supply a single chart with the original sampling grid and orientation. Only use complete, stable exports. The tool rejects TIFF sidecars it cannot interpret. Keep the CT unchanged and use a separate output directory. The process may raise its own soft file limit to accommodate the mapped chunks within the existing hard limit.

```sh
python mesh_session.py START_SURFACE CT_ZARR --checkpoint ../reader-v3.pth --out new-session
```

Wait for `ready`. Feed one revised folder path per line on standard input. Each time, wait for `ready` before revising a folder in place. End the input stream to finish. For a fixed list with a full comparison at every step, add `--check < revisions.txt`. A standalone [pair check](README-PAIR.md) can preflight two exports without starting a session.

Other options:
- `--assume-scale-20`: accept surfaces that have no scale in `meta.json`.
- `--no-ct-hash`: skip hashing newly mapped chunks.
- `--max-memory-gb N`: the default is 75% of RAM.
- `--max-chunks N`: the default is 50000. It is also capped at the open-file soft limit minus 256, because every mapped chunk holds a descriptor.

Paths are taken literally: no glob, `~` or variable expansion, no URLs. Lines with leading or trailing whitespace, and empty lines, are refused (which ends the session).

Tests are synthetic and CPU-only. They use a fake deterministic forward, a 16 MB temporary CT and 20×20-node surfaces, and do not need the checkpoint:

```sh
python -m unittest -v test_mesh_session
```

The tests cover:
- three revisions under `--check`, including on-demand mapping of new chunks and an invalidated region
- the incremental result equalling a fresh session
- a new export written to a previously used path
- 11 kinds of invalid input
- a missing chunk and a CT chunk changed mid-session
- memory, chunk and label limits
- refusing an existing output directory
- a revision identical to the previous state

## Scope and uncertainties

- **Scope of the checks.** The example exercises five states on synthetic data with Reader V3 on an M4. The two real mesh replays use the same renderer and inference engine with a separate benchmark driver.
- **Same grid and frame only.** The frame cannot be proven (see `LIMITATIONS` in the script). A re-parameterised surface still renders correctly but re-renders nearly everything, and a warning is emitted.
- **Metadata.** Only the frame keys above are compared. `uuid`, `bbox`, `area` and similar keys may change between exports. Any other change in `meta.json` shows only through its file hash.
- **CT immutability.** This is a stat-and-`.zarray` check, not a content re-hash each step. An in-place rewrite that keeps size, inode and mtime is not detected. Mapped pages of a replaced file still point at the old inode, so the in-memory state stays self-consistent. Chunks are hashed once, when first mapped.
- **Memory.** The estimate is the one in `mesh_pair` (two or three slabs, the tile cache, buffers and about 1 GB for the model). It is checked once, which is enough because the grid is fixed. Peak RSS is reported but not enforced, because on macOS it includes file-backed CT pages.
- **Timing.** Single runs with no page pre-touch. `total_s` includes the layout and affected-mask work inside `Volume.revise`, the copy of the prior slab, dirty-tile detection, inference and the full blend recomposition. A separate layout pre-pass, used to list the required chunks before rendering, is counted in `prepare_s`.
- **Hashing cost.** Hashing the slab and the map each step costs time proportional to the slab size. It is outside `total_s`.
- **Device.** The CLI is MPS-only, like `mesh_pair.py`. The CPU path is used only by the tests.
- **Volume.** The `Volume` is rebuilt from the existing memory maps only when new chunks appear. Old chunks stay mapped for the life of the session, so the mapped set only grows.
