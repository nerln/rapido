# Rapido · inspect ink predictions before rendering a full map

**Choose a region on a registered papyrus surface and see the Reader V3 prediction for that region.** Rapido Focus starts with the surface and the original CT scan. It finds the blocks needed for that view, renders only the surrounding tiles and keeps the model's grid aligned to the complete surface. You can move to the next site without starting over.

On an Apple M4, all 24 test windows matched the saved Rapido maps pixel for pixel. The first 640 × 640 view took **25 of 1,000 model calls on PHerc0306B and 30 of 342 on PHerc0343**. After visiting the other sites, returning to the first one took zero extra calls and zero extra CT blocks on each surface.

[Timing and comparisons](mesh/TIMING.md) · [Try Focus on public CT](mesh/FOCUS.md) · [Methods and results](mesh/RESULTS.md) · [Saved records](evidence/focus/) · [All 24 views](figures/focus/index.html) · [Download the offline gallery](https://raw.githubusercontent.com/nerln/rapido/main/figures/focus/index.html)

![First view on each surface, with CT, a prediction on a fresh grid, Focus and the difference from the full map side by side.](figures/focus/overview.png)

*The last column shows how much the independent crop differs from the full map, amplified four times. These first views were fixed before testing. The raw surface frame can look mirrored. These are model outputs and do not establish legibility.*

Save the gallery as `index.html` and open it locally. To check the numbers and all the displayed crops offline, use Python 3.12 with NumPy and Pillow. From the repository root run

```sh
python -I mesh/check_focus.py .
python -I mesh/check_references.py .
```

The [full reference maps and centre CT planes](evidence/focus/references/) let you verify each crop without downloading a scan, loading a model or executing the gallery's JavaScript.

## First view from a fresh clone

On an Apple Silicon Mac with Python 3.12 and the Apple command line tools:

```sh
git clone https://github.com/nerln/rapido && cd rapido
python3.12 -m venv .venv && . .venv/bin/activate
python -m pip install -r mesh/requirements.txt
curl -fsSL --retry 2 'https://huggingface.co/domenicor046/reader-v3/resolve/aee1d64bced4eb35546348f3d276b9e2a0b99c46/reader-v3.pth' -o reader-v3.pth
cd mesh && sh build_focus.sh && python get_focus_example.py ../../focus-343
PYTHONPATH=.. python focus_app.py ../../focus-343/concat_w047-w048_R5B2_z9500-11000.tifxyz \
  https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343/volumes/20250521140437-8.640um-1.2m-116keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0 \
  --cache ../../focus-cache --checkpoint ../reader-v3.pth --out ../../first --window 4897 549 640 640
```

We ran these steps on a clean copy. The last command took 40 to 60 seconds on an M4 with an empty cache and downloaded 83 MB of CT. `first/0000/ink.tif` is the prediction and `ct.tif` the scan. Both were identical to the ones saved on 18 December. To check yours, compare `decoded_sha256` of `ink` and `ct` in `first/0000/receipt.json` with `rows[0].sha.focus` and `rows[0].sha.ct` in [evidence/focus/343.json](evidence/focus/343.json).

## Read the December 2026 scans

The six papyrus blocks scanned in December (PHerc. 525, 608, 1482, 1585, 1592 and 1756) are in the open bucket only as compressed `.vcd3d.zarr` volumes. Focus now reads them straight from the bucket and downloads just the 64³ cubes that a window touches.

PHerc0343 is published in both formats, so we repeated its 19 saved requests on the compressed copy. **All 19 predictions and all 19 centre CT planes were identical to the ones saved on 18 December** ([record](evidence/focus/vcd3d-343.json)).

| PHerc0343 · CT needed | Uncompressed scan | Compressed copy |
|---|---:|---:|
| First 640 × 640 window | 367 MB | 83 MB |
| All 18 sites | 1,592 MB | 383 MB |

The published [sheets of PHerc. 525 and PHerc. 1592](https://dl.ash2txt.org/community-uploads/forrest/volcomp/) were traced by Forrest on an earlier export, which [Forrest's notes](https://dl.ash2txt.org/community-uploads/forrest/volcomp/PHerc0525/representations/predictions/ink/reader-v5-max-sheets-20261224/README.txt) show to be mirrored. `place_sheet.py` moves them onto the official scans. [How to read a December scan and repeat this check](mesh/FOCUS.md#read-the-december-2026-scans).

[InkTab](https://github.com/pifulicaa/inktab) already reads ink from compressed scans in a browser tab, on whole meshes. Focus is for the case where you want a few exact windows of a larger surface.

## Time to the first prediction

On PHerc0343, **Focus returned the first 640 × 640 view in 3.12 seconds and all 18 views in 20.39 seconds**. Computing the complete Rapido map once and cropping it took 33.15 seconds. The 18 overlapping views took 38.5% less time with Focus and matched every requested prediction and centre CT pixel in all four rounds. These medians start with local CT and a warmed Reader V3 model on one M4.

![Time through the first and all 18 views on PHerc0343](figures/timing/timing.png)

Independent crops were faster at 16.10 seconds for all 18, but changed 87.7% of the requested prediction pixels. With an existing full map, slicing it is faster than Focus. [Inspect the 18 views offline](https://raw.githubusercontent.com/nerln/rapido/main/figures/timing/review.html) or [check the timings and pixels](mesh/TIMING.md) with `python -I mesh/check_timing.py`.

In a **separate full-map comparison** starting from the same prepared Zarr, Rapido took 36.19 and 34.95 seconds. [Villa at the merge of PR 2169](https://github.com/ScrollPrize/villa/pull/2169) took 57.10 and 60.66 seconds. The two programs differed by one gray level at 122 of 17,203,200 pixels. These times include process startup and different TIFF compression. [Full commands and limits](mesh/TIMING.md).

## Inspect a repair or join

- Check predictions over a repaired or newly joined area straight from the revised tifxyz.
- Plan a window first. Focus reports the CT blocks it needs before fetching anything.
- Visit a list of sites in order. Tiles that are already computed are reused, so overlapping and repeated views need fewer model calls.
- Keep `ink.tif`, `ct.tif` and a receipt with the hash of every CT block read for each window.
- Work from public S3 or from a partial local copy of a scan. The trial read local CT files.

### First window and complete request lists

| Surface | Windows | First window · model calls | First window · CT blocks | All windows · model calls | All windows · unique CT blocks | Repeat of first window | Pixels differing from full map |
|---|---:|---:|---:|---:|---:|---:|---:|
| PHerc0306B · right-end repair | 6 | 25 / 1,000 (2.5%) | 201 / 4,045 (5.0%) | 120 / 1,000 (12.0%) | 796 / 4,045 (19.7%) | 0 calls · 0 blocks | 0 |
| PHerc0343 · sites 1–18 | 18 | 30 / 342 (8.8%) | 175 / 973 (18.0%) | 191 / 342 (55.8%) | 759 / 973 (78.0%) | 0 calls · 0 blocks | 0 |

Each denominator comes from the saved full map. Model calls count its nonempty tiles. CT blocks count every block under the whole revised surface. The windows reused 30 of 150 tiles on PHerc0306B and 335 of 532 on PHerc0343. The repeat was one extra request at the end and is not included in the totals. The centre CT plane of every window also matched the saved full render.

[Per-window records](figures/focus/summary.json) include every site, including the weak predictions. The 18 locations on the joined PHerc0343 surface follow the published box coordinates, whose registration we have not independently verified. The six PHerc0306B windows sample the bounding box of a right-end repair before final flattening.

**What the evidence covers.** Both surfaces had saved full maps from 18 December. We fixed the windows and checks locally before one attempt on the same Mac, with the same renderer, Reader V3 weights and MPS settings. A second program checked the saved outputs against the original TIFFs. The model grid and cache explain the lower call counts. On PHerc0343 the requests touched 532 tiles but only 197 distinct ones. Six distinct tiles were empty. The other 191 needed one call each. See the [frozen protocol](evidence/focus/protocol/PLAN.md) and [audit](evidence/focus/audit.json).

### What changes when you crop first?

A simpler approach renders only the visible window and runs Reader V3 on a new grid inside it. We ran this independent crop on the same 24 windows with the same renderer, weights and CT samples. Its centre CT plane matched exactly on every window. Its predictions did not.

| Surface | Window pixels compared | Differing from full map | Differing by 8+ levels | Largest difference | Crop model calls · Focus | Crop unique CT blocks · Focus |
|---|---:|---:|---:|---:|---:|---:|
| PHerc0306B | 2,457,600 | 2,078,734 (84.6%) | 321,980 (13.1%) | 97 | 54 · 120 | 476 · 796 |
| PHerc0343 | 7,372,800 | 6,466,749 (87.7%) | 1,344,061 (18.2%) | 77 | 162 · 191 | 561 · 759 |

The pixels compared are 409,600 per window, added up over all windows. Windows overlap, so a pixel inside two windows counts twice. The threshold of 8 levels out of 255 was set before the run and is only descriptive. These numbers show how much cropping changes the output. They do not show which output is closer to the ink. The crop needed fewer model calls and fewer CT blocks, because it runs 9 tiles per window with no surrounding context. Focus pays for that context in order to equal the full map.

### Costs and limits

- Each 640 × 640 window touched 25 to 36 Reader V3 tiles, compared with 9 for the independent crop.
- Costs grow as requests spread out. The 18 PHerc0343 windows covered 26.1% of the map area but used 55.8% of the full model calls and 78.0% of the CT blocks. The 6 PHerc0306B windows covered 6.0% of the map and used 12.0% of the calls and 19.7% of the blocks.
- Counting repeats, PHerc0343 needed 1,577 block reads across 759 distinct blocks. That exceeds the 973 distinct blocks under the whole surface. PHerc0306B needed 1,182 reads across 796 distinct blocks. Model tiles stay cached, but adjacent tiles can read the same CT block again.
- The 6 PHerc0306B windows covered 68% of the repair’s bounding box and left the rest unviewed.
- A missing CT block stops the request. It is never filled with zeros. Masked scans can omit blocks near their edges.
- Focus takes one registered chart per process. Compare MPS outputs only on the same device and software.
- [Synthetic checks](mesh/DEVICE.md) passed on CPU, MPS and CUDA. The separate [real-data CUDA check](mesh/TRANSFER.md) stopped before comparison on the second view. The results above are from MPS.
- We timed Focus on PHerc0343 only. Ink accuracy, legibility and benefit to human reading remain untested. Viewing a site does not validate the submission it came from.

### Prior work and credits

[ink-sdk](https://github.com/LimeGS/ink-sdk#reader-v3-roi-in-parent-surface-coordinates) and [Villa #2169](https://github.com/ScrollPrize/villa/pull/2169) already support related region workflows. [InkTab](https://github.com/pifulicaa/inktab) reads whole meshes from compressed scans in the browser. Focus combines selective CT reads from a registered mesh, rendering, global-grid prediction and reuse across windows. The independent crop above is an internal comparison. The separate whole-map test above does not compare the regional modes of Focus, Villa, ink-sdk or inkrs.

The PHerc0343 joined surface and site boxes come from [Nieuwlaar/pherc343-first-letters](https://github.com/Nieuwlaar/pherc343-first-letters/tree/e8370f1f88a211166056df62ea6fcfffe4a1063e). The PHerc0306B source geometry and right-end repair come from [SirProdigle/pherc0306b-first-letters](https://github.com/SirProdigle/pherc0306b-first-letters/tree/7e40c10c231b8ebe4c9ce6dbc92e4f931bee1ab3). The PHerc0306B surface in the test is our reconstruction from those inputs. Visiting these sites neither validates nor reproduces either submission. The credited projects have not reviewed these outputs. See [credit and licence](mesh/FOCUS.md#credit-and-licence) for the terms of the gallery images.

## Update an ink map after a surface edit

Give Rapido the next version of a surface. It resamples the CT where the geometry changed, reruns Reader V3 on the affected tiles and returns a complete prediction TIFF. We replayed two published geometry edits from reconstructed starting surfaces. **Rapido used 97 of 1,000 model calls on PHerc0306B and 77 of 342 on PHerc0343. Every output pixel matched a fresh calculation.**

[Try a session on a Mac](mesh/SESSION.md) · [Download the offline comparisons](figures/mesh/gallery.html) · [Inspect the two replays](mesh/REPLAY.md) · [Open the depth editor](LIVE.md#open-the-editor)

![Two surface revisions, each with matching before and after CT crops, Reader V3 predictions and a map of changed pixels.](figures/mesh/overview.png)

*Gold marks changed predictions where all 17 CT samples at that pixel stayed identical. Teal marks changes where the input also changed. Each 512 × 512 view was chosen after the experiment for close to half changed input pixels, ignoring predictions. The measurements cover the complete grids.*

| Published geometry replay | Full map | Updated / full model calls | Calls avoided | Different output pixels vs full |
|---|---:|---:|---:|---:|
| [PHerc0306B · right edge](evidence/mesh/306.json) | 38,122,000 px | 97 / 1,000 | 90.3% | 0 |
| [PHerc0343 · seam](evidence/mesh/343.json) | 17,203,200 px | 77 / 342 | 77.5% | 0 |

**Why update beyond the edit?** Predictions depend on nearby samples. Copying back only the pixels with changed CT input would miss 742,957 prediction changes on the first surface and 991,968 on the second. Of those missed changes, 61% and 46% were just one gray level. In a [descriptive check](evidence/mesh/difference-sizes.json), 41,756 and 144,848 of those differences reached at least eight levels out of 255.

We used a fixed grid to replay other teams’ [right-edge correction before flattening and seam join](mesh/REPLAY.md). Our comparison starts with the previous map and predictions in memory. The reference resamples the whole revised surface and runs every nonempty tile with the same renderer and model. All 17 resampled planes also matched byte for byte.

**Timing limitation.** The [automatic score](evidence/mesh/score.json) recorded PASS. The Mac [slept during both runs](evidence/mesh/sleep-all.log), and its timer pauses during sleep. The planned 2× wall-time threshold remains **unconfirmed**. Both processes finished without a restart or repeat. See [timer readings and qualifications](mesh/REPLAY.md#what-the-clock-measured). Ink accuracy, better segmentation and human reading remain untested.

[Earlier work with cached tiles](https://github.com/Dayron-Flores/villa-ink-review-workflow/blob/main/training/PROOF.md) already showed exact updates on simulated changes. The new comparison starts from revised 3D coordinates and includes CT sampling across two complete surfaces. It does not measure Villa or inkrs.

**Try a real export.** In a separate [session check on PHerc0343](mesh/SESSION.md#follow-a-real-export-on-pherc0343), we started from w047 alone on the destination grid. Loading the published joined tifxyz changed 7,198,119 prediction pixels and reproduced the saved full map. Loading the same export again required zero model calls.

**Practical limits.** The session takes one registered chart at a time. Every CT chunk in its sampling bounds must be available locally and uncompressed at level zero. We stopped [preparing a native PHerc0172 pair](mesh/SESSION.md#sparse-ct-volumes) before the session began. A planned CT chunk was absent and our protocol ruled out filling it with zeros. The two replays used a separate benchmark driver with the same core. PHerc0306B needed 8.52 GB of scan blocks on disk and peak process RSS reached 5.48 GB. Changing the whole grid or re-flattening can erase the savings.

## Preview a depth edit with Rapido Live

Brush a local depth change, inspect the updated Reader V3 ink map and undo it. Once the first map was ready, median engine time per simulated depth edit was **0.74 s on PHerc0841 and 0.57 s on PHerc0814** on one Apple M4.

[Open the editor locally](LIVE.md#open-the-editor) · [Download all 60 comparisons](figures/live/gallery.html) · [Inspect the measurements](LIVE.md#what-we-measured)

![Rapido Live on PHerc0841-w00. Gold marks changed predictions around a depth edit.](figures/live/editor.jpg)

*An editor demonstration on PHerc0841-w00, separate from the timed workload. Gold marks every changed pixel, including differences of a single gray level.*

| Apple M4 | First map | Median edit | Slowest edit | Sum of 30 edits | One uncached final blend |
|---|---:|---:|---:|---:|---:|
| PHerc0841-w00 | 72.3 s | 0.74 s | 2.338 s | 25.7 s | 54.1 s |
| PHerc0814-212701 | 64.1 s | 0.57 s | 1.005 s | 17.6 s | 75.0 s |

Across all 30 edits, Live needed 187 model calls on the first scroll and 177 on the second. A single complete pass needed 453 and 595 respectively. In a summary calculated after the test, **the 30 edits together took less engine time than one uncached blend on each surface**. The pre-set timing criteria used the median and p95. Browser display and export take additional time.

All 60 updates matched a full-grid reference pixel for pixel. On each surface the first 29 checks used a separate prediction cache and the last used an uncached full blend. Three edits landed on empty areas. All six undos restored exact state without another model call.

The [offline gallery](figures/live/gallery.html) compares the original and final maps at every site. [Two side-by-side examples](LIVE.md) show how the same brush setting affects different scrolls. A shift in sampling depth can change predictions well beyond the painted area. We measured speed and agreement on the sampled layers. Whether the text is easier to read remains untested.

Live keeps a 267–351 MB prediction cache in RAM on these inputs. The benchmark process peaked at 1.28–2.24 GB RSS before the reference checks. For changes already rendered to a new Zarr, **Refresh** works from the previous TIFF and a small file of hashes.

## Initial map and file-based updates

The earlier measurements below ran in separate processes with different workloads. On PHerc0841 the earlier full reruns took 42–45 seconds, faster than the final 54.1-second blend in the Live test. We did not isolate the cause. The comparison above uses only the times from the Live test.

On one Apple M4, Rapido mapped PHerc0841-w00 **2.2× faster than Villa**. After a simulated 80 × 80 pixel depth edit, it updated the entire map in **5.0 seconds**.

| PHerc0841-w00 · 20.1 megapixels | Comparison | Rapido | Speedup | Pixels differing from comparison |
|---|---:|---:|---:|---:|
| Initial map | Villa, batch 1 · 93.1 s | 42.6 s | 2.2× | 175 of 20,087,200, each by one gray level |
| 80 × 80 edit | Full Rapido rerun · 42.0 s | 5.0 s | 8.4× | 0 |
| 600 px strip, full height | Full Rapido rerun · 43.2 s | 15.7 s | 2.8× | 0 |

This [additional check](evidence/villa-check.json) came after both frozen protocols. It covered one surface on one Mac, including process startup. Initial times are means of two runs per program, with pixels compared on the first pair. Each edit ran once per method. The wide strip changed 13.9% of the output pixels.

**Where inkrs fits.** [inkrs](https://github.com/praveenperera/inkrs) already [runs Reader V3 on Metal](https://github.com/praveenperera/inkrs/blob/9be7d9cf91d4dae8019ebe0564a31ccb45fe3c98/results/metal-gates.json) and may be faster for full maps. We have no same-Mac comparison. Its [published Mac result](https://github.com/praveenperera/inkrs/blob/9be7d9cf91d4dae8019ebe0564a31ccb45fe3c98/docs/COMPARISON.md) was 3.45 s for 4.19 megapixels on an M4 Pro with a different model, `hybrid_3d2d-seed42`. Our 42.6 s covers 20.1 megapixels with Reader V3 on a base M4.

## Updating a map without storing tile predictions

We froze a separate protocol locally before testing two public scroll surfaces. After each simulated edit, Refresh reproduced the full Rapido TIFF byte for byte.

![Wall time and previous state retained for each revision](figures/refresh/edits.png)

| Surface | Depth edits | Full rerun | Refresh | Speedup | Different pixels vs full |
|---|---|---:|---:|---:|---:|
| PHerc0841-w00 | One | 44.89 s | 4.51 s | 9.96× | 0 |
| PHerc0841-w00 | Two separated | 44.27 s | 5.21 s | 8.50× | 0 |
| PHerc0814-212701 | One | 56.67 s | 3.53 s | 16.07× | 0 |
| PHerc0814-212701 | Two separated | 56.39 s | 5.83 s | 9.67× | 0 |

Refresh needs the previous TIFF and a small file of hashes. Together they used **20.1–28.2 MB**, about **92% less disk space** than our uncompressed float32 tile cache. The cache was faster on three of four updates. For two distant edits, processing one enclosing rectangle took 27–33 seconds.

## Why recompute beyond the edit?

In the four cases above, 90–95% of the output bytes that changed were outside the changed input pixels. Each pixel shares overlapping prediction windows with its neighbours. Refresh detects changed inputs, finds every affected window and recomputes all contributors in the original order.

The gold dots mark changes from the previous map. Each white circle marks the radius of a simulated depth edit.

![Every edited site on PHerc0841](figures/refresh/PHerc0841-w00-edits.png)
![Every edited site on PHerc0814](figures/refresh/PHerc0814-212701-edits.png)

## Try it

From the repository root, with Python 3.12 on Apple Silicon and an APFS volume, download one public example and the original checkpoint.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --only-binary=:all: -r requirements.txt
curl -fsSL --retry 2 'https://huggingface.co/domenicor046/reader-v3/resolve/aee1d64bced4eb35546348f3d276b9e2a0b99c46/reader-v3.pth' -o reader-v3.pth
python -m rapido.smoke reader-v3.pth
python -m rapido.fetch data --only PHerc0841-w00
python -m rapido.refresh data/PHerc0841-w00.zarr reader-v3.pth prior.tif
```

Keep `prior.tif` and `prior.tif.refresh.json`. Once you have a revised 28-layer Zarr on the same grid, run the following.

```sh
python -m rapido.refresh revised.zarr reader-v3.pth updated.tif --base prior.tif
```

**Check the 20 archived runs on any CPU** with Python 3.12 alone.

```sh
python -m rapido.edit_archive edit-replay
python -m rapido.verify_edits edit-replay
```

[Edit workflow and comparisons](REFRESH.md) · [Protocol](protocol-refresh.json) · [Full results](evidence/refresh/score.json)

## Scope and prior work

[Depth Offset Editor](https://github.com/sgoutteb/depth-offset-editor) already lets a segmenter choose local depths and export a modified surface. [Live](LIVE.md#scope-and-related-work) resamples an existing volume and updates predictions throughout the affected windows. It leaves the mesh unchanged.

Each of the four cases in the two-surface test ran once per method with process startup included. All four methods use the same Metal kernels and Reader V3 weights. Rendering the edited Zarr is separate. Large changes can erase the speed gain. We measured output agreement and speed. We did not test ink accuracy.

[Earlier work](https://github.com/Dayron-Flores/villa-ink-review-workflow/blob/main/training/PROOF.md) reports exact local updates with cached predictions. We wrote the tile cache used in our comparison.

For first-time mapping, [a separate benchmark](FULL_MAPS.md) found 1.67× and 1.65× speedups over our standard PyTorch MPS reference on PHerc0841 and PHerc0139. That comparison allowed one gray level of rounding difference.

[Reader V3](https://huggingface.co/domenicor046/reader-v3) · [Villa](https://github.com/ScrollPrize/villa) · [Vesuvius Challenge – CT Scans of Herculaneum Papyri](https://scrollprize.org/data#how-to-cite) · [MIT software](LICENSE) · [CC BY-NC 4.0 derived images](REPRODUCE.md#sources-and-rights)

AI-assisted (Claude Code and Codex), human-directed.
