# Rapido Live · depth preview on Apple Silicon

Try a small change in sampling depth, see the updated Reader V3 prediction across the whole surface, compare it with the original and undo the change. The input Zarr stays untouched.

[Download the offline gallery](figures/live/gallery.html) to inspect **all 60 sites**. On GitHub, use **Download raw file**, then open the HTML file in a current browser. No model or server is needed. The two examples below show the same grid position on each surface, site 15 of 30. The outline shows the nominal radius. Each pair compares the initial image with the final image after **all 30 edits**. The counters above each pair refer to that one edit. Nearby edits can also affect the crop.

![PHerc0841-w00, site 15 before any edits and after 30 edits](figures/live/gallery-0841.jpg)

![PHerc0814-212701, site 15 before any edits and after 30 edits](figures/live/gallery-0814.jpg)

## Open the editor

Use a Mac with Apple Silicon and Python 3.12. Run these commands from the repository root in a fresh environment. The checkpoint and scan data come from their original sources.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --only-binary=:all: -r requirements.txt
curl -fsSL --retry 2 'https://huggingface.co/domenicor046/reader-v3/resolve/aee1d64bced4eb35546348f3d276b9e2a0b99c46/reader-v3.pth' -o reader-v3.pth
python -m rapido.fetch data --edits --only PHerc0841-w00
python -m rapido.serve data/PHerc0841-w00.zarr reader-v3.pth
```

Open the exact address printed after the first map finishes. The editor binds to 127.0.0.1 and accepts only that host and a random session path. Keep the address private. Edits live in RAM until you save them. Use a single tab.

1. Choose **Updated**. Scroll over a feature to zoom, or hold Space and drag to pan. Press F to fit the image.
2. Select a signed change and a radius. Click once per edit. Positive values shift toward higher layer indices. The cumulative limit is five layers in either direction.
3. Switch between **Original**, **Updated** and **CT z14** with keys 1, 2 and 3. The last view shows the resampled central input plane. G toggles gold marks at every output pixel that changed since the preceding map, even by one gray level. The dashed box encloses the region updated by the engine.
4. Use **Undo** to step back up to three edits. **Save TIFF** downloads the full current 8-bit prediction. **Save offsets** downloads the editable depth field. Stop the local server with Control-C when done.

To resume, pass the saved offset PNG to the same command. Replace the example filename with the actual path.

```sh
python -m rapido.serve data/PHerc0841-w00.zarr reader-v3.pth --offsets rapido-1-offsets.png
```

The PNG stores one unsigned byte per pixel. Subtract 128 and divide by 16 to obtain the signed offset in layers. The file includes a format tag and the SHA-256 of the entire original 28-layer array. Resaving it in an image editor may strip this information. A resumed session starts a new undo history. Its Original view still shows the input without offsets.

## What we measured

The [protocol](protocol-live.md) and [benchmark code hashes](evidence/live/frozen.sha256) were frozen locally before measurement. There is no independent timestamp. One Apple M4, one run per surface, Reader V3, PyTorch MPS float32, batch size one. We used two known real scroll surfaces from the earlier Refresh experiments. We simulated edits in a fixed order on a 5 × 6 grid. We selected locations from input density without consulting predictions. The brush radii cycled through 24, 48 and 96 pixels. The offsets accumulated.

| Surface | Startup | Median | p95 | Slowest edit | Sum of 30 edits | One final full blend |
|---|---:|---:|---:|---:|---:|---:|
| PHerc0841-w00 | 72.27 s | 0.739 s | 1.747 s | 2.338 s | 25.69 s | 54.13 s |
| PHerc0814-212701 | 64.07 s | 0.571 s | 0.883 s | 1.005 s | 17.58 s | 75.03 s |

Startup runs from Python module entry to the first prediction, including inventory checks, volume loading, model setup and warm-up. Edit times cover the synchronized engine call from depth resampling through recomposition and undo storage. The sum adds those 30 brush calls. We calculated it after the run. The preset timing gates were median at most 1 second, p95 at most 2 seconds and one uncached blend at least 10 times the median on each scroll. It excludes verification, human pauses, browser work, encoding, transport and file I/O. The full blend is a single warm, uncached inference over the final sampled layers on each scroll. The comparison measures how much repeated work is avoided with a resident cache. The numbers do not estimate browser latency or a speedup over another implementation.

| Surface | Edits changing the map | Pixel changes, summed | Outside changed offsets | Calls over 30 edits | Calls in one full blend |
|---|---:|---:|---:|---:|---:|
| [PHerc0841-w00](evidence/live/PHerc0841-w00.json) | 29/30 | 2,129,869 | 1,866,330 | 187 | 453 |
| [PHerc0814-212701](evidence/live/PHerc0814-212701.json) | 28/30 | 1,930,299 | 1,691,128 | 177 | 595 |

The same pixel can count again on a later edit. On each surface 87.6% of the changes occurred at positions where that edit left the depth offset unchanged. Overlapping model windows explain why simply replacing the painted pixels would miss changes. This counts every byte difference, regardless of magnitude or significance.

**All 60 updated images, offset fields and 17-layer inputs matched the reference by SHA-256.** The reference shares the model, normalization, grid and weights for blending. It implements depth sampling separately and never reads the live predictions. It recomposes the entire grid after each of the first 29 edits per scroll, using its own cache keyed by tile bytes. Edit 30 uses a full uncached Rapido blend. The final sampled layers also match a full resampling of the source. Initial TIFFs match both archived Refresh originals.

All six undos restored the expected states without running the model. The first site on PHerc0841 and sites 27 and 28 on PHerc0814 had empty selection windows. We kept them all. Those edits changed the offset field but left predictions unchanged. One of the three undos on PHerc0814 therefore restored offsets only.

| Surface | Prediction cache | Peak undo storage | Process peak RSS before reference |
|---|---:|---:|---:|
| PHerc0841-w00 | 267.2 MB | 16.6 MB | 1.28 GB |
| PHerc0814-212701 | 350.9 MB | 16.6 MB | 2.24 GB |

Decimal units. RSS includes loading and temporary allocations and may omit some Metal allocations. These measurements exclude the browser. The browser editor holds full-resolution images and limits inputs to 64 million pixels and 16,384 pixels per side. Larger edits or slower hardware may take longer. Use [Refresh](REFRESH.md) for a revised Zarr when retaining the prediction cache in RAM is impractical.

## Check the records without rerunning inference

Use the environment above and new output directories. The ZIP contains the initial and final TIFFs for both scrolls. The gallery generator checks the recorded score hash, the reports, TIFF bytes and decoded images. It also recomputes median and p95 from the original timings.

```sh
shasum -c evidence/live/frozen.sha256
shasum -c evidence/live/archive.sha256
mkdir live-replay
cp evidence/live/*.json live-replay/
unzip -q evidence/live/maps.zip -d live-replay
python -m rapido.live_gallery live-replay live-gallery --score-sha256 3a52d3f4225226068373942da54cfaeefbf60e731ab41c137d67dd94f3a3dafc
```

The HTML embeds lossless crops and overlay masks. The screenshots in this document are JPEG previews. Intermediate states were recorded as hashes and counts. Only the initial and final TIFFs were retained.

## Measure a new run on your own Mac

Use a fresh output directory and keep it free of other files. Run the two surfaces serially in the order shown. The scorer checks file order and writes a new score only once. Timing and equality on another computer are open questions.

```sh
python -m rapido.fetch data --edits
python -m rapido.fetch data --edits --verify-only
python -m rapido.edit_archive previous-maps
mkdir live-run
python -m rapido.live_bench data reader-v3.pth previous-maps live-run PHerc0841-w00
python -m rapido.live_bench data reader-v3.pth previous-maps live-run PHerc0814-212701
python -m rapido.live_score live-run
python -m rapido.live_gallery live-run my-gallery
```

## Scope and related work

Rapido shifts sampling positions in a rendered volume, using 1/16-layer offsets and linear interpolation along depth. It does not update mesh coordinates or estimate what a fresh physical render would show. The test measures agreement with Rapido on the same sampled data. It tells us nothing about ink accuracy, newly legible text or independent use by segmenters.

[Depth Offset Editor](https://github.com/sgoutteb/depth-offset-editor) already lets users choose local depths and export a modified surface. [Earlier work on local inference](https://github.com/Dayron-Flores/villa-ink-review-workflow/blob/main/training/PROOF.md) reports exact cached updates. [inkrs](https://github.com/praveenperera/inkrs) already runs Reader V3 on Metal. Rapido combines a smooth depth brush, whole-map prediction updates, CT comparison, reversible changes and evidence for each edit. We have no same-machine timing comparison against those tools.

[Full results](evidence/live/score.json) · [Reader V3 by Domenico Russo](https://huggingface.co/domenicor046/reader-v3) · [Vesuvius Challenge – CT Scans of Herculaneum Papyri](https://scrollprize.org/data#how-to-cite) · [Sources and rights](REPRODUCE.md#sources-and-rights)

Code is MIT licensed. The prediction TIFFs, comparison images and screenshots are derived from the scans and distributed under CC BY-NC 4.0. Processing includes resampling, Reader V3 inference, quantization and display overlays. The original weights and scans are separate downloads.

AI-assisted (Claude Code and Codex), human-directed.
