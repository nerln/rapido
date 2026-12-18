# Rapido · Reader V3 on Mac in 43 seconds vs 93 with Villa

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

Each of the four cases in the two-surface test ran once per method with process startup included. All four methods use the same Metal kernels and Reader V3 weights. Rendering the edited Zarr is separate. Large changes can erase the speed gain. We measured output agreement and speed. We did not test ink accuracy.

[Earlier work](https://github.com/Dayron-Flores/villa-ink-review-workflow/blob/main/training/PROOF.md) reports exact local updates with cached predictions. We wrote the tile cache used in our comparison.

For first-time mapping, [a separate benchmark](FULL_MAPS.md) found 1.67× and 1.65× speedups over our standard PyTorch MPS reference on PHerc0841 and PHerc0139. That comparison allowed one gray level of rounding difference.

[Reader V3](https://huggingface.co/domenicor046/reader-v3) · [Villa](https://github.com/ScrollPrize/villa) · [Vesuvius Challenge – CT Scans of Herculaneum Papyri](https://scrollprize.org/data#how-to-cite) · [MIT software](LICENSE) · [CC BY-NC 4.0 derived images](REPRODUCE.md#sources-and-rights)

AI-assisted (Claude Code and Codex), human-directed.
