# Rapido Focus · methods and results

We ran one attempt with 24 windows fixed in advance on two surfaces. It ran on one Apple M4 with MPS and was scored once. Every Focus window matched the saved 18 December whole-surface Rapido map pixel for pixel. The trial verdict and the separate audit both read PASS. This page explains how to check that from the published files, what those checks can and cannot show, and what adapting the experiment would take.

[Open the offline gallery](../figures/focus/index.html) · [Gallery summary](../figures/focus/summary.json) · [Trial records and audit](../evidence/focus/) · [Protocol](../evidence/focus/protocol/PLAN.md) · [Set up Focus](FOCUS.md)

GitHub shows HTML files as source code. Save `index.html` and open it in any browser. It works offline.

## Check the evidence offline

With the repository on disk, Python 3.12, NumPy and Pillow, run both checks from the repository root. No GPU, network, JavaScript or model is involved.

```sh
python -I mesh/check_focus.py .
python -I mesh/check_references.py .
```

The [first check](check_focus.py) reads the trial, audit and gallery records, replays counts and compares the embedded images. The [second check](check_references.py) opens the [four full-resolution reference TIFFs](../evidence/focus/references/) in place, checks their hashes and verifies the gallery against the actual whole-surface crops. Each ZIP holds the full prediction and central CT plane for one revised surface. See [source credits and terms](FOCUS.md#credit-and-licence) for these derived files.

These are checks of saved outputs. They cannot establish who generated the data, verify physical ink, reproduce model calls or measure the time spent. The source TIFFs, gallery and counters come from the same project. The run order is self-reported.

## What was run

- **Subjects.** PHerc0343 sites 1 to 18 on the published joined surface, and the PHerc0306B right-end repair on our reconstruction before final flattening. Both are test fixtures with saved full maps, not unseen scrolls.
- **Windows.** 640 × 640 pixels in the raw tifxyz frame, which can look mirrored. Each PHerc0343 start is the floor of a box midpoint minus 320. The six PHerc0306B windows sit at x fractions 1/6, 1/2 and 5/6 of the saved repair box, on a top row and then a bottom row in reverse order. All starts were frozen before the run and no window was clamped. One extra return to the first window followed each list.
- **Reference.** The frozen 18 December full map (`after.tif`) and centre CT plane (`ct1.tif`) for each surface. Focus never saw these arrays. Same revised surfaces, CPU renderer, Reader V3 weights, MPS forward and byte rounding.
- **CT.** A partial local raw Zarr for each scan. The provider reported zero network bytes. Every block read was hashed against pinned receipts. A missing block stops the request and is never filled with zeros.
- **Rule.** Zero differing map and centre pixels, all count, CT and identity checks, a first window below 25% of full calls and full unique CT blocks, fewer calls and fewer unique blocks after the whole list, at least one nonzero prediction pixel, and a free return. Everything had to hold, scored once.

## Results

| Surface | First window calls | First window unique CT blocks | All windows calls | All windows CT blocks | Pixels differing from full map |
|---|---:|---:|---:|---:|---:|
| PHerc0343 · sites 1–18 | 30 / 342 | 175 / 973 | 191 / 342 | 759 unique, 1,577 reads | 0 |
| PHerc0306B · repair | 25 / 1,000 | 201 / 4,045 | 120 / 1,000 | 796 unique, 1,182 reads | 0 |

Denominators come from the saved full map. Calls count its nonempty tiles, and blocks count every CT block under the whole revised surface. Returning to the first window needed 0 calls and 0 blocks on both surfaces. PHerc0343 site 12 also needed none, because neighbouring windows had already computed its tiles. The blocks actually read matched the pre-freeze forecast on every read (19 of 19 and 7 of 7). Per-window numbers are in the [gallery summary](../figures/focus/summary.json).

## Caveats

1. **Repeated reads on PHerc0343.** The local trial provider read CT blocks again when different tiles needed them. It read 1,577 blocks in total there, more than the 973 a full map needs. "Fewer CT blocks" applies to unique blocks only. The `raw_bytes` fields (1.59 GB and 1.67 GB) also count unique blocks. Total reads came to about 3.31 GB on PHerc0343 and 2.48 GB on PHerc0306B.
2. **Cache reuse matters on PHerc0343.** The frozen plan states that the request count alone guarantees fewer calls. That wording is wrong for this surface. There were 532 tile visits against 342 full calls. The cache reduced those visits to 197 distinct tiles, including six empty ones.
3. **Coverage is partial.** The six PHerc0306B windows covered 68.1% of the repair box (2,150,400 of 3,158,400 pixels). Four strips stay unviewed, 150 px on each side and two interior gaps of 300 px. The protocol mentioned only the right edge. The 18 PHerc0343 windows covered 4,483,715 unique pixels, about 26% of that map.
4. **A nonzero value is a weak check.** Every predicted pixel was nonzero on both surfaces, so it is only a sanity check.
5. **The return test does not exercise eviction.** The cache held 512 tiles and the runs needed 197 and 120.
6. **The audit reuses the recorded call counters.** It replays the cache and checks the tile identity, but it does not recount model calls itself. The trial used the same renderer to check empty tiles and independent crops. The separate audit ran in its own Python process and checked saved records and images without calling the model.
7. **Equality holds in the same setup only.** Same Mac, macOS, PyTorch, MPS FP32 settings, weights and renderer binary, in one new session compared with 18 December.
8. **The order of freeze and run is self-attested.** There is no external timestamp.

## Comparison with an independent crop

We also rendered only each visible window on a fresh grid and ran the same model without surrounding context. This is not Villa, ink-sdk or inkrs.

| Surface | Window pixels compared | Differing from full map | Differing by 8+ levels | Largest difference | Crop calls and unique blocks |
|---|---:|---:|---:|---:|---:|
| PHerc0343 | 7,372,800 | 6,466,749 (87.7%) | 1,344,061 (18.2%) | 77 | 162 calls, 561 blocks |
| PHerc0306B | 2,457,600 | 2,078,734 (84.6%) | 321,980 (13.1%) | 97 | 54 calls, 476 blocks |

The crop's centre CT plane matched exactly on every window, so the differences come from the tile grid and missing context. Most are small. Only 15.5% (PHerc0306B) and 20.8% (PHerc0343) of the differing pixels moved by 8 or more of 255 levels. The 8-level threshold was fixed in advance and is only descriptive. On both surfaces the crop did less work than Focus. Focus spends extra calls to preserve whole-map context. Neither result shows which output is closer to the ink, so these numbers do not rank the two methods.

## Device receipts

The three files in [`evidence/focus/devices/`](../evidence/focus/devices/) come from `focus_device.py`. Each compares Focus with a whole-surface render on one device, on the same small **synthetic** fixture (a 600 × 680 pixel surface over 18 synthetic CT blocks) with the real Reader V3 weights. They are not results on PHerc0343 or PHerc0306B. The 24-window trial above used MPS.

| Receipt | Machine and stack | Settings | Same-device verdict | What it shows |
|---|---|---|---|---|
| [CPU](../evidence/focus/devices/device-cpu.json) | Apple M4, macOS 27.3, PyTorch 2.15.0 | Deterministic, reference forward | PASS, 0 differing pixels | Synthetic Focus equals synthetic full render on Mac CPU |
| [MPS](../evidence/focus/devices/device-mps.json) | Apple M4, macOS 27.3, PyTorch 2.15.0 | No deterministic mode, Metal stem | PASS, 0 differing pixels | Smoke test only, as its own scope field says |
| [CUDA](../evidence/focus/devices/device-cuda.json) | Linux under WSL2, RTX 2070 SUPER, PyTorch 2.12.1 with CUDA 13.0 | Deterministic, TF32 off, reference forward | PASS, 0 differing pixels | Synthetic Focus equals synthetic full render on that GPU |

The centre CT hash is the same in all three receipts. The reference ink hash differs on every device. So predictions do not carry across devices bit for bit, and outputs should be compared only within one device. The CUDA receipt is a synthetic same-device check on a different software stack. The receipts are self-reported and `check_focus.py` does not verify them.

The [additional CUDA check on PHerc0343](TRANSFER.md) stopped on the second view. Its request guard rejected a sequence before comparison. There is no real-data CUDA equivalence result.

## The original Mac setup

The trial ran on one Apple M4 with 16 GB unified memory, macOS 27.3, Python 3.12.9, PyTorch 2.15.0, NumPy 2.5.4, zarr 3.4.2 and Pillow 13.0.0. It used the pinned MPS FP32 recipe with `PYTORCH_MPS_FAST_MATH` and `PYTORCH_MPS_PREFER_METAL` unset. Three folders were involved, recorded by logical name only.

- **REPO** was a complete checkout. `lock.py` pinned `mesh/*.py`, `*.cpp`, `*.sh`, the renderer dylib (SHA-256 `3ffa9f2f8fa2deedfd320cba26b1a204bb96c5b0ab2ea0276e6258c5e7e0c1ce`) and `rapido/*.py`.
- **DATA** held the raw geometry inputs, `sources.json`, partial raw Zarr copies under `ct/306` and `ct/343`, the block lists `306-ct.json` and `343-ct.json`, and the 18 December references in `run/` (`score.json`, `306.json`, `343.json` and each surface's `after.tif` and `ct1.tif`).
- **WORK** sat outside REPO and held `PLAN.md`, the local box file `letters343.json`, `lock.py`, `run.zsh` and `audit.py`, all hashed before the freeze.

The sequence was `lock.py --freeze`, then `audit.verify_freeze` and the trial's read-only `--preflight`, then a single `run.zsh`. That script claimed the one attempt, ran `focus_trial.py` and then `audit.py`. The checkpoint SHA-256 was `ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a` and the resulting `frozen.json` SHA-256 is `0dff4e1b22e8734fca14d0100c1fff7e9a5d8d369309aeed4d7b359f6dc883ec`.

## Adapting the experiment

- **The original references are required.** The audit is defined against the 18 December reports and TIFFs whose hashes are pinned in `frozen.json`. `lock.py` and `audit.verify_freeze` refuse anything else.
- **Fresh runs do not substitute.** A new [replay run](REPLAY.md) writes reports with different SHA-256 values, so they cannot stand in for the pinned fixtures.
- **Scope of the archive.** We supply the exact saved reports in [evidence/mesh](../evidence/mesh/), the four derived TIFFs and the trial records. The full local CT cache, compiler output and intermediate PNG folder are excluded. The box file is linked below. The saved freeze is specific to the original build and inventory of scripts. The two post-run offline checkers are additions to that inventory. A fresh check of the saved numbers and images needs only the repository. A new measurement needs its own environment, raw data, reference setup and freeze.
- **What you can do.** Run Focus on your own registered surface ([FOCUS.md](FOCUS.md)). Run `focus_device.py` on your own device. Or preregister your own trial with a fresh full-map reference made on that same device and software, your own window list and your own freeze.

## Where the sites come from

The PHerc0343 windows come from the authors' published box file, pinned at commit `e8370f1f88a211166056df62ea6fcfffe4a1063e`.

- [Pinned raw box file](https://raw.githubusercontent.com/Nieuwlaar/pherc343-first-letters/e8370f1f88a211166056df62ea6fcfffe4a1063e/inputs/concat_w047-w048_R5B2_z9500-11000_letter_boxes.json)
- SHA-256 `d431a5db05dccc811d2fbf5205c1c068c9121a46d7a676ef1967f4c192d3aad1`

That hash belongs to the local copy fetched once before the freeze and pinned in `frozen.json`. It was not fetched again. The file says its boxes were moved onto the joined surface by a pure offset. We have not checked this, so the positions are the authors' placement. The PHerc0306B windows come from our saved changed-node box for the [SirProdigle/pherc0306b-first-letters](https://github.com/SirProdigle/pherc0306b-first-letters/tree/7e40c10c231b8ebe4c9ce6dbc92e4f931bee1ab3) right-end repair, applied to our reconstruction. No window was chosen from predicted ink.

## Scope

These are engineering results on two fixtures on one Mac. The original 24-window trial measured calls and pixel agreement. A [later timed experiment](TIMING.md) covers the 18 PHerc0343 windows and a separate whole-map comparison with one Villa revision. We make no claim of priority. Ink accuracy, legibility and benefit to human reading remain untested. Visiting a site neither validates nor reproduces the submission it came from, and the credited projects have not reviewed these outputs. See [credit and licence](FOCUS.md#credit-and-licence).
