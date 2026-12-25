# Rapido Focus · Reader V3 windows on a registered surface

Focus lets you look at Reader V3 ink predictions in just the places you care about on a registered tifxyz surface. You do not need the full scan or a rendered surface volume first.

## What you do with it

You have a registered surface and want to look closely at a few spots on it. The usual steps are these.

1. Set up a clone and download the model checkpoint once.
2. Plan a window. Focus tells you how many CT blocks it needs before it fetches anything.
3. Render windows from the command line, or click squares in the browser viewer.
4. Open the saved `ink.tif` and `ct.tif` for each window and keep the receipts with them.

For each window Focus fetches only the CT blocks under the Rapido tiles that touch it. It keeps computed tiles in memory and blends them in global tile order. Each window is designed to equal the matching crop of a whole-surface Rapido map on the same device and software. The Focus trial (`focus_trial.py`) is built to test that. The [24-window trial](RESULTS.md) passed on both test surfaces on MPS.

The example below uses the public PHerc0343 joined surface and its 8.640 µm scan. It reports no timings or scores.

## Set up a clone on a Mac

Start from the repository root with Python 3.12 and Apple command line tools.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r mesh/requirements.txt
curl -fsSL --retry 2 'https://huggingface.co/domenicor046/reader-v3/resolve/aee1d64bced4eb35546348f3d276b9e2a0b99c46/reader-v3.pth' -o reader-v3.pth
cd mesh
unset PYTORCH_MPS_FAST_MATH PYTORCH_MPS_PREFER_METAL
sh build_focus.sh
```

The checkpoint is checked against its pinned SHA-256 before loading.

## Download the example surface

```sh
W="$PWD/../../focus-343"
python get_focus_example.py "$W"
S="$W/concat_w047-w048_R5B2_z9500-11000.tifxyz"
```

The helper takes the four records for this tifxyz (`meta.json`, `x.tif`, `y.tif`, `z.tif`, 521,551 bytes in total) from `sources.json`. It downloads them from their original URLs at a fixed commit of [Nieuwlaar/pherc343-first-letters](https://github.com/Nieuwlaar/pherc343-first-letters/tree/e8370f1f88a211166056df62ea6fcfffe4a1063e/outputs) and checks every size and SHA-256 before writing anything. `$W` must not exist yet. It fetches no code, checkpoint or CT and never overwrites or deletes files. To run its synthetic tests offline, use `python -m unittest -v test_get_focus_example`.

## Render two windows from public S3

The example window is 640 × 640 pixels at x=4897, y=549. It is centred on site 1 of the authors' [published box file](https://github.com/Nieuwlaar/pherc343-first-letters/blob/e8370f1f88a211166056df62ea6fcfffe4a1063e/inputs/concat_w047-w048_R5B2_z9500-11000_letter_boxes.json). That file says its boxes were moved onto this surface by a pure offset. We have not checked this, so treat the position as the authors' placement. Images stay in the raw tifxyz frame and may look mirrored.

Plan first. This reads the surface and the scan's `.zarray`, creates the cache folder and prints the unique blocks and raw bytes required. It loads no weights and fetches no blocks.

```sh
CT=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343/volumes/20250521140437-8.640um-1.2m-116keV-masked.zarr/0
PYTHONPATH=.. python focus_app.py "$S" "$CT" --cache "$W/s3-cache" --plan --window 4897 549 640 640
```

Then request the same window twice.

```sh
PYTHONPATH=.. python focus_app.py "$S" "$CT" --cache "$W/s3-cache" --checkpoint ../reader-v3.pth \
  --out "$W/s3-run" --window 4897 549 640 640 --window 4897 549 640 640
```

Each window prints one JSON line. The repeat is expected to reuse every tile and report `calls` 0 and `chunks` 0. Each block is checked against its S3 ETag and cached with a receipt, so later runs can reuse the cache. `--out` must always be a new folder.

## Read the December 2026 scans

On 22 and 23 December 2026 the challenge published scans of six papyrus blocks, PHerc. 525, 608, 1482, 1585, 1592 and 1756. The open bucket holds them only as `.vcd3d.zarr`, a compressed zarr v3 format. Give Focus the level-0 address of one of them and use it as before.

```sh
CT=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0525/volumes/20261223084929-8.139um-1.6m-99keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0
```

The scan is stored as compressed cubes of 64³ voxels inside shards of 1024³. Focus reads the index at the end of each shard, then only the cubes that the renderer can touch. `--plan` also prints `unique_cubes` and `download_bytes`, their compressed size. Receipts list cubes instead of blocks, each with its SHA-256. The files are decoded with the official `vc-delta3d` package, which `requirements.txt` installs.

**Get a surface.** Forrest has published [sheets for these blocks](https://dl.ash2txt.org/community-uploads/forrest/volcomp/), each in its folder `segments/max-sheets-20261223`. For PHerc. 525 it is [this one](https://dl.ash2txt.org/community-uploads/forrest/volcomp/PHerc0525/segments/max-sheets-20261223/), where `sheets.tsv` gives the size of every sheet. They were traced on an earlier export of the scans, slightly smaller and mirrored, so their coordinates miss the official volumes. `place_sheet.py` moves a sheet of PHerc. 525 or PHerc. 1592 onto the official scan and writes a tifxyz that Focus accepts. Other blocks need `--from` and `--to`, the two shapes in voxels, and we have not checked them.

Read Forrest's notes on the ink maps of these sheets first, for [PHerc. 525](https://dl.ash2txt.org/community-uploads/forrest/volcomp/PHerc0525/representations/predictions/ink/reader-v5-max-sheets-20261224/README.txt) and [PHerc. 1592](https://dl.ash2txt.org/community-uploads/forrest/volcomp/PHerc1592p/representations/predictions/ink/reader-v5-max-sheets-20261224/README.txt). They document the mirror and say what the maps do and do not show. Focus keeps the left and right of the sheet, so by those notes its images must be flipped left to right to see the papyrus as it is.

```sh
SHEET=https://dl.ash2txt.org/community-uploads/forrest/volcomp/PHerc0525/segments/max-sheets-20261223/s067
mkdir s067 && for f in meta.json x.tif y.tif z.tif; do curl -fsS "$SHEET/$f" -o "s067/$f"; done
python place_sheet.py s067 s067-placed
PYTHONPATH=.. python focus_app.py s067-placed "$CT" --cache CACHE --checkpoint ../reader-v3.pth --out s067-view --window 280 980 640 640
```

`place_sheet.py` prints the size of the placed surface in pixels, height first. `--window` takes X, Y, width and height. With `--plan` instead of `--checkpoint` and `--out`, the last command only says what it would download: 489 cubes, 48 MB for this window.

**Check the reader against the published windows.** PHerc0343 is in the bucket in both formats. `check_vcd3d.py` repeats the 19 windows of the trial on the compressed copy and compares the centre CT planes and the predictions with the hashes saved on 18 December.

```sh
PYTHONPATH=.. python check_vcd3d.py "$S" --cache "$W/vcd3d-cache" --checkpoint ../reader-v3.pth
```

## Run offline on a saved raw CT

If you already fetched the [replay inputs](REPLAY.md), `ct/343` is a sparse local copy of the PHerc0343 scan. No network is used.

```sh
PYTHONPATH=.. python focus_app.py "$S" ct/343 --checkpoint ../reader-v3.pth \
  --out "$W/local-run" --window 4897 549 640 640 --window 4897 549 640 640
```

Please read these limits before you rely on it.

- It holds only the 974 level-0 blocks listed in `343-ct.json`, about 2.0 GB. These are the blocks under the two PHerc0343 mesh states that the replay uses.
- It suits this one surface on this one scan. A window or browser square that needs any other block stops with a missing-block error. A missing block is never filled with zeros.
- The first view in the trial used the 175 blocks planned for this example. The example planner was also checked in a fresh installation.
- Every block record in `343-ct.json` is 2,097,152 bytes, the size of an uncompressed 128³ block. Focus reads raw or Blosc zstd blocks. The local `.zarray` is the S3 copy pinned in `sources.json`.
- `download/fetch_replay.py` checks each block against `343-ct.json` when it saves it. To confirm what a run read, compare the block hashes in each `receipt.json` with `343-ct.json`.
- An offline run tells you only about the blocks it read. It says nothing about the rest of the scan.

## Use the browser viewer

Leave out `--window`.

```sh
PYTHONPATH=.. python focus_app.py "$S" "$CT" --cache "$W/s3-cache" --checkpoint ../reader-v3.pth --out "$W/browser-run"
```

Open the printed `http://127.0.0.1:…` address, which contains a random token. Click the overview or enter x, y and a square size from 384 to 1024, then press Render. Each view is saved like a CLI window and is computed the same way. The side panel shows the CT blocks fetched for each view and the unique blocks read so far. On a `.vcd3d.zarr` scan both numbers count 64³ cubes. Reloading the page clears the view list but keeps the files. Stop with Ctrl-C.

## Read the outputs

`surface.json` records the surface, checkpoint, device, versions and code hashes. Each `NNNN/` folder holds `ink.tif`, `ct.tif` (the centre of 17 sampled layers) and `receipt.json` with CT block hashes, chained to the previous receipt. Compare TIFFs across machines by `decoded_sha256`.

## Build the evidence gallery

After a completed Focus trial, `focus_gallery.py` turns its saved results into a small offline page you can open in any browser.

```sh
PYTHONPATH=.. python focus_gallery.py --data DATA --results RESULTS --out NEWDIR
```

It accepts only a trial whose `verdict.json` says PASS with every check true. It then rechecks each saved image against the reference TIFFs. If anything is missing or different it writes nothing and exits with code 2. On success it writes `index.html`, `overview.png` and `summary.json` into the new folder. Each of the three carries the credits and licence scope shown below. See the [completed gallery](../figures/focus/index.html). Its generator takes the original run folder with individual PNG files. The offline checks in [RESULTS.md](RESULTS.md) work with the bundled files alone.

## Linux, CUDA and CPU

The [real-data CUDA trial](TRANSFER.md) stopped before comparison. The [synthetic same-device receipts](../evidence/focus/devices/) are the only completed checks on CUDA.

On Linux or WSL2, `build_focus.sh` compiles with `${CXX:-c++}` and `-Werror`, so a new compiler warning stops the build. MPS is the default device. Elsewhere pass `--device cpu` or `--device cuda`, which use the reference forward. CUDA runs with deterministic algorithms, no TF32 and `CUBLAS_WORKSPACE_CONFIG=:4096:8` unless `:16:8` is set. `surface.json` marks CUDA `validated: false` because it has not been compared bit for bit with CPU or MPS. MPS has no deterministic mode. Compare outputs only within one device. `focus_device.py` compares Focus with a whole-surface render on synthetic data on one device.

```sh
PYTHONPATH=.. python focus_device.py --device cpu --checkpoint ../reader-v3.pth --out "$W/device-cpu.json"
```

## Constraints

- One registered tifxyz chart per process, 20 pixels per mesh cell, windows up to 1536 pixels per side.
- The CT must be a zarr v2 level-0 uint8 array with 128³ chunks and `/` separators, raw or Blosc zstd byte-shuffle, or a remote `.vcd3d.zarr` level 0 with 1024³ shards of 64³ cubes at quant 1. Remote URLs must point to the official Vesuvius Challenge bucket. Local `.vcd3d.zarr` folders are not read.
- Masked scans may omit blocks, so windows near the mask edge can fail. In a `.vcd3d.zarr` scan a cube that the index marks as empty is 0, as the format defines. A missing shard stops the request.
- Nothing checks that the mesh was built on this scan or resolution.
- `--max-chunks` (default 1024) caps unique blocks per session. Each raw block is 2 MiB. On a `.vcd3d.zarr` scan the cap counts eight cubes as one block.
- Keep the CT and cache unchanged during a session and use one process per cache folder.
- macOS or Linux only. Local stores containing symlinks are refused.
- Predictions are model output, not a reading. The [timing experiment](TIMING.md) measures computer time on PHerc0343. Ink accuracy and legibility are untested. Viewing site 1 does not validate the source submission.

## Credit and licence

- CT data comes from [Vesuvius Challenge, CT Scans of Herculaneum Papyri](https://scrollprize.org/data#how-to-cite).
- The PHerc0343 surface and site boxes come from [Nieuwlaar/pherc343-first-letters](https://github.com/Nieuwlaar/pherc343-first-letters/tree/e8370f1f88a211166056df62ea6fcfffe4a1063e) ([licence](https://github.com/Nieuwlaar/pherc343-first-letters#licence)).
- The PHerc0306B source geometry and right-end repair used by the trial and gallery come from [SirProdigle/pherc0306b-first-letters](https://github.com/SirProdigle/pherc0306b-first-letters/tree/7e40c10c231b8ebe4c9ce6dbc92e4f931bee1ab3) ([licence, credits and citation](https://github.com/SirProdigle/pherc0306b-first-letters#licence-credits-and-citation)). The PHerc0306B surface itself is our reconstruction from those inputs.
- The model is [Reader V3](https://huggingface.co/domenicor046/reader-v3).
- The `.vcd3d.zarr` scans are decoded with [vc-delta3d](https://pypi.org/project/vc-delta3d/). Sheets of the December blocks are by Forrest, at [dl.ash2txt.org](https://dl.ash2txt.org/community-uploads/forrest/volcomp/).

The two licences below cover separate things.

- [MIT](../LICENSE) covers the software in this repository. That includes the viewer code inside a gallery `index.html`, but not its images.
- [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) covers images and records derived from the scans, under the [Vesuvius Challenge data terms](https://scrollprize.org/data#licenses). That means Focus `ink.tif` and `ct.tif` files and the [reference TIFFs](../evidence/focus/references/), the gallery's `overview.png`, the images in `index.html` and `summary.json`. Changes include geometry reconstruction, CT sampling, neural inference, cropping and difference plotting.

The credited surfaces, boxes and model weights keep their own projects' terms. The credited projects have not reviewed or endorsed these outputs. See also [software and data terms](../REPRODUCE.md#sources-and-rights).
