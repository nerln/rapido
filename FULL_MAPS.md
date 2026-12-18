# Rapido · Reader V3 on Apple Silicon

Rapido made Reader V3 ink mapping **1.67× and 1.65× faster** on two complete scroll surfaces on an Apple M4, with over 99.999% of output pixels unchanged.

![Time from Zarr read to TIFF write for standard PyTorch MPS and Rapido on two scroll surfaces](figures/time.png)

| Surface | PyTorch → Rapido, map | PyTorch → Rapido, whole process | Identical pixels |
|---|---:|---:|---:|
| PHerc0841-w00 | 72.18 → 43.31 s | 73.63 → 45.09 s | 20,087,025 / 20,087,200 |
| PHerc0139-w035 | 124.60 → 75.44 s | 126.69 → 76.93 s | 30,496,556 / 30,496,800 |

Times are medians of three runs. The median savings were 29 seconds on w00 and 49 seconds on w035. Of the 175 and 244 pixels that changed, every change was one gray level out of 255. At a cutoff of 128, zero pixels changed sides on w00 and two on w035.

![Matching ink predictions on two scrolls with the location of every difference](figures/maps.png)

For each surface, we show the highest-variance 768 × 768 square on a non-overlapping grid of the first **reference** map. Enlarged dots show every changed pixel across the full image.

## Run it

From the repository root on Apple Silicon, use Python 3.12 and an APFS volume. This example downloads the original checkpoint and one public surface.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --only-binary=:all: -r requirements.txt
curl -fsSL --retry 2 'https://huggingface.co/domenicor046/reader-v3/resolve/aee1d64bced4eb35546348f3d276b9e2a0b99c46/reader-v3.pth' -o reader-v3.pth
python -m rapido.smoke reader-v3.pth
python -m rapido.fetch data --only PHerc0841-w00
python -m rapido.infer data/PHerc0841-w00.zarr reader-v3.pth w00.tif
```

For your own level-0 uint8 Zarr surface with 28 layers, run `python -m rapido.infer example.zarr reader-v3.pth example.tif`. Inference writes an 8-bit TIFF and a JSON receipt. Add `--reference` with a fresh output name for the standard path.

[Replay the archived results on a CPU, repeat the benchmark or integrate the Python callable](REPRODUCE.md) · [Frozen protocol](protocol-rapido.json) · [All 12 measurements](evidence/score.json)

## What changed

Metal kernels accelerate the first 3D convolution, normalization, activation and depth attention with max projection. Both paths use our float32 PyTorch MPS implementation, the same V3 weights, forward layers 6–22 and identical tiling and blending. Mapping includes Zarr reads and TIFF writes. Whole-process time includes startup, compilation and warm-up.

Our PyTorch reference matched archived Villa predictions byte for byte on all of w00 and the available 8,899,812-pixel region of w035. We timed our code only.

One M4, PyTorch 2.15, two previously known surfaces. Kernels were developed on synthetic inputs. Folding 3D convolutions into 2D was too slow. This tests speed and agreement, without measuring ink accuracy or comparing different weights such as V4. [inkrs](https://github.com/praveenperera/inkrs) also supports Metal and was outside this benchmark.

## Credits

[Reader V3 weights](https://huggingface.co/domenicor046/reader-v3) · [Villa inference workflow](https://github.com/ScrollPrize/villa) · [Vesuvius Challenge – CT Scans of Herculaneum Papyri](https://scrollprize.org/data#how-to-cite). [MIT code](LICENSE) and [CC BY-NC 4.0 derived images](REPRODUCE.md#sources-and-rights).

AI-assisted (Claude Code and Codex), human-directed.
