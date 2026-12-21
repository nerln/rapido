# Time to inspect 18 sites on PHerc0343

**On one Apple M4, Focus returned all 18 requested regions in 20.39 seconds, compared with 33.15 seconds for making the whole Rapido map and cropping it.** In each of four rounds, all 7,372,800 requested prediction pixels and their centre CT samples matched. These are familiar sites from the [previous two-scroll trial](RESULTS.md). This experiment measures the delay before arrays are ready for inspection.

![Time to first view and all 18 views](../figures/timing/timing.png)

[Download the offline comparison](https://raw.githubusercontent.com/nerln/rapido/main/figures/timing/review.html) and save it as `review.html`. Expand any view to inspect a whole-map crop, Focus, a prediction computed on a fresh grid and the difference. It works without scripts or a network connection. [Raw timers and counters](../evidence/timing/focus/) · [All requests as CSV](../evidence/timing/focus/requests.csv) · [Measured revision](https://github.com/nerln/rapido/tree/7a795f0ddb8bd1080f544e9463ca3e1260c44036).

## What the user waits for

Start with the same decoded joined surface, local CT blocks and a warmed Reader V3 model. Time each method through the first requested window and through all 18. The first 18 requests are followed by one additional visit to the first location. The return is timed separately. Numbers below are medians, with the full range in parentheses for the 18 requests.

| Workflow | First view | All 18 views | Extra return | Model calls through 18 | Changed prediction pixels |
|---|---:|---:|---:|---:|---:|
| A · Whole map once, then crop | 33.15 s | 33.15 s (31.37–33.41) | 0.15 ms | 342 | 0 |
| B · Focus with tile reuse | 3.12 s | 20.39 s (20.20–20.58) | 2.57 ms | 191 | 0 |
| C · Focus without reuse | 3.13 s | 54.53 s (53.91–55.67) | 3,159 ms | 525 | 0 |
| D · Independent crop | 0.90 s | 16.10 s (15.88–16.18) | 901 ms | 162 | 6,466,749 |

- **If the exact parent prediction matters**, Focus returned the first view in about a tenth of the time required to make the full map. The full sequence took 38.5% less time. The four paired ratios of whole-map time to Focus time were 1.55, 1.63, 1.63 and 1.62.
- **If the whole map is already available**, cropping it is faster. A full render also provides coverage beyond these sites. The 18 overlapping views covered 26.1% of the chart. More dispersed exploration could erase the advantage.
- **If approximate previews are acceptable**, starting a fresh inference grid inside each window was fastest. That moved 1,344,061 requested predictions by at least eight levels out of 255. The largest difference was 77 levels. Centre CT pixels agreed across all four methods. Disagreement with a full map says nothing about which prediction is closer to ink.
- **Reuse matters here.** Turning off reuse preserved the predictions but increased time. Focus had 335 tile hits, one on an empty tile, and avoided 334 forward passes. Focus read 1,577 blocks including repeats versus 973 for the whole map. The model tile cache does not eliminate repeated CT reads.

[Protocol](../evidence/timing/focus/PLAN.md) · [Runner](../evidence/timing/focus/code/measure.py) · [Results and paired ratios](../evidence/timing/focus/results.json). The balanced orders were ABDC, BCAD, CDBA and DACB. Every arm began with a fresh local CT reader and empty prediction cache. The timers include local reads, checks by the reader, rendering, model work, blending and synchronization after each result. They exclude downloads, mesh decoding, model setup, saving and display. We left OS caching enabled. The Mac had 16 GB of unified memory, Python 3.12.9 and PyTorch 2.15.0. The figure excludes the return. Overlapping pixels count per request.

## A different task · full-map command-line comparison with Villa

Both commands started with the same prepared surface volume and wrote a 6,720 × 2,560 prediction TIFF. A fresh process ran each command. Rapido used its default Metal path. Villa used the [merge of PR 2169](https://github.com/ScrollPrize/villa/tree/76d788d9b96db0e4f7ce144c1db1f2952006468d/vesuvius). This older revision predates the native reader dependency. This comparison does not measure Villa's regional mode or its current main branch.

| Execution order | Villa | Rapido | Villa time / Rapido time |
|---|---:|---:|---:|
| Villa then Rapido | 57.10 s | 36.19 s | 1.58× |
| Rapido then Villa | 60.66 s | 34.95 s | 1.74× |

Across the two pairs Villa took 1.66 times as long in total. Both programs reproduced their own decoded outputs exactly. In both pairs, **122 of 17,203,200 pixels differed by one gray level** between the programs. All the other pixels agreed. The Rapido result matched the reference image used for the windows.

The commands used the same Reader V3 weights, forward direction, batch one, MPS float32, 384-pixel tiles, stride 192 and Hann weighting. Both consumed the same 17 measured layers at indices 6–22 of a 28-plane Zarr. The outer six and five planes were zero padding. The external timers include process startup, imports, model loading, program-specific initialization, reading, inference, output and exit. CT rendering was performed once in advance. Villa wrote tiled LZW TIFF. Rapido wrote uncompressed TIFF and a receipt. The comparison includes these differences. It cannot isolate inference speed. Two pairs on one machine provide limited evidence.

[CLI protocol](../evidence/timing/cli/PLAN.md) · [Exact arguments and timings](../evidence/timing/cli/receipt.json) · [Saved Villa TIFF](../evidence/timing/cli/1A.tif) · [Matching Rapido reference](../evidence/focus/references/343.zip).

## Verify without running inference

Use Python 3.12 with NumPy and Pillow. From the repository root run

```sh
python -I mesh/check_timing.py
```

This reads the existing full-map and centre CT TIFFs, the images embedded in the offline comparison, all 304 request records and the saved Villa map. It checks the hashes of decoded predictions and CT crops, per-request times, reported medians, paired ratios and pixel differences. Duplicate outputs are represented by their recorded hashes. The clocks, execution order and timing of local protocol registration are self-reported. File checks cannot attest to elapsed time.

To run the four Rapido workflows independently, see [reproduction instructions](../evidence/timing/REPRODUCE.md). The trial ran on the published sites without choosing new ones after observing timing results. The [earlier six PHerc0306B views](RESULTS.md) and [real-data CUDA stop](TRANSFER.md) are separate. No human reading speed, legibility or ink accuracy was tested. This is a Reader V3 workflow comparison. Other model families and regional implementations were not benchmarked.

See [sources, credits and data licence](FOCUS.md#credit-and-licence) for the Vesuvius Challenge scan, Nieuwlaar's joined mesh and site boxes, and Reader V3. Images and derived records are CC BY-NC 4.0. The repository's MIT licence covers the new software. The source projects have not reviewed or endorsed these results.
