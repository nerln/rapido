# Reproduce the comparison

Run commands from the repository root. Choose an unused output directory for each run. Python 3.12 was used throughout.

## Check the archived run on a CPU

This path needs neither model weights nor a GPU. It checks the original measurements and images. It cannot measure speed on your computer.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-replay.txt
python -m rapido.archive replay
python -m rapido.score replay manifests local-score.json --villa evidence/villa
cmp local-score.json evidence/score.json
```

The two ZIPs contain every TIFF, receipt and wall-clock record. Repeated TIFFs share one lossless entry by SHA-256. Unpacking restores the original file bytes in scheduled order. File modification times reflect extraction, so see [the recorded run order](evidence/order.log) for the actual sequence. Keep the directory free of extra files, including hidden files from graphical file managers.

To regenerate the two plots after unpacking, use the original PASS report and its adjacent pre-scoring inventory, `evidence/run-hashes.json`. The plotting command checks both.

```sh
python -m pip install -r requirements-plots.txt
python -m rapido.figures replay evidence/score.json local-figures
```

## Measure on Apple Silicon

Use the full installation in the [README](README.md) with the pinned Reader V3 checkpoint. The download uses anonymous HTTPS and requires a volume with hard links such as APFS. Existing chunks must pass SHA-256 verification. A file absent from the source inventory represents implicit fill. Adding a local chunk there would change the input.

```sh
python -m unittest discover -s rapido -t .
python -m rapido.smoke reader-v3.pth
python -m rapido.fetch data
python -m rapido.fetch data --verify-only
python -m rapido.benchmark data reader-v3.pth maps
python -m rapido.score maps manifests local-score.json --villa evidence/villa
```

Use a new score filename if you also replayed the archives. The benchmark launches 12 serial processes and needs an unused output path. Keep other GPU workloads idle. In case of interruption keep the original folder, document the reason and use a new output directory with `--resume-from maps`. The loader accepts only a continuous prefix of completed runs with matching hashes. A completed run has an external wall record.

### Use the accelerated stem in a Python pipeline

```python
import torch
from rapido.reader import load_v3
from rapido.infer import make_forward, normalize

model = load_v3("reader-v3.pth", "mps")
predict = make_forward(model, reference=False)

@torch.inference_mode()
def ink_probability(tile):
    # Input is a uint8 NumPy array with 17 planes of 384 by 384 pixels.
    x = torch.from_numpy(normalize(tile))[None, None].to("mps")
    return predict(x)[0].cpu().numpy()
```

Use `reference=True` to keep every standard PyTorch operation. Build the callable once and leave the weights fixed. Both paths use the same second 3D convolution and 2D network. The specialist kernels implement the first 3D convolution, reductions for instance normalization, activation, online depth attention and max projection. They operate on float32 tensors. Reduction order and fused arithmetic can change rounding, particularly for nearly uniform tiles.

## Measurement design

Before the first run, we recorded SHA-256 digests locally. [The inventory](evidence/frozen.sha256) reproduces the entries for the protocol, inference, benchmark, scoring code and input manifests with repository-relative paths. Run `shasum -a 256 -c evidence/frozen.sha256` to check them. This is a local record without an independent timestamp.

The [frozen protocol](protocol-rapido.json) fixes the two inputs, crop coordinates, weight digest, schedule, rules for interruptions and acceptance thresholds. Kernel choices used synthetic tensors only. These scrolls were already known to the project. There is no new training or test of generalization to unseen ink.

The reference is our full Reader V3 implemented with standard PyTorch MPS operators. Both commands use batch one, level 0, forward layers 6–22 inclusive, 384-pixel tiles, stride 192, final tiles flush with the edges, a shared CPU preprocessing thread, and identical blending. Both skip raw all-zero tiles. Each tile uses histogram percentiles and median absolute deviation. The Hann window has a 0.001 floor. Probabilities are multiplied by 255 and truncated.

Mapping time starts just before opening Zarr and ends after the TIFF writer closes. It includes decoding, preprocessing, inference, blending and GPU synchronization. It excludes Python startup, loading the checkpoint, compiling shaders and two synthetic warm-ups. The parent process in [benchmark.py](rapido/benchmark.py) starts its timer before launching Python and stops it after the subprocess exits. This external wall time includes all of the above, TIFF readback and checksums. The receipt field `seconds_total` is internal to the child and is reported separately as `process_seconds`. Peak process RSS does not measure total GPU or unified memory. No cache flush was attempted.

Each method runs three times per surface. The two surfaces start in opposite orders. Round two reverses both, then round three repeats round one. The primary ratio is median reference mapping time divided by median Rapido mapping time, calculated separately for each surface. Three runs on one computer give limited information about variability.

The speed gate is at least 1.50× on each surface with a strictly shorter median external wall time. Every pair must have equal tile counts and sizes, at least 99.9% identical pixels and maximum absolute byte difference at most one. The same pixel gates apply to each method against our previously generated [Villa](https://github.com/ScrollPrize/villa/blob/514d256b8c73e4bf6f6ac8037245ec8237ae6d71/vesuvius/src/vesuvius/ink_detection/inference/infer.py) predictions. PHerc0841 uses the whole image. PHerc0139 uses rows [296, 3154) and columns [180, 3294) from the parent tiling grid. The Villa runs are independent checks of output, outside the timing comparison. The linked inference file matches the archived copy by SHA-256. We generated the references earlier with the same model tensors repackaged for loading. The w00 archive included a checkpoint and output hash receipt. For w035 we had the run log and tile metadata only. Both output hashes were recorded in the manifests before benchmarking. Removing `--villa` prevents a PASS verdict.

Full-image percentages include zeros. The report also includes the union of pixels where either map is nonzero and the number of pixels crossing 128. These are byte-level diagnostics. They say nothing about the correctness of any character.

## Sources and rights

The software is [MIT licensed](LICENSE). The external [Reader V3 weights](https://huggingface.co/domenicor046/reader-v3) are MIT licensed and downloaded separately. The loader verifies SHA-256 before calling `torch.load` with `weights_only=True`.

The [Villa project](https://github.com/ScrollPrize/villa) by the Vesuvius Challenge community provided the reference inference workflow under the [MIT license](https://github.com/ScrollPrize/villa/blob/514d256b8c73e4bf6f6ac8037245ec8237ae6d71/LICENSE). Rapido contains its own network implementation.

Scan source — [Vesuvius Challenge – CT Scans of Herculaneum Papyri, full author list and citation](https://scrollprize.org/data#how-to-cite). Input identifiers and exact public object keys are in the protocol, relative to [the public data bucket](https://vesuvius-challenge-open-data.s3.amazonaws.com/). The two SHA-256 manifests cover all stored objects at level 0, including array metadata.

The archived prediction TIFFs, including our earlier Villa outputs, and the ink comparison image are derived from those scans. They are distributed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) in accordance with the [data terms](https://scrollprize.org/data#licenses). Changes include layer selection, normalization, neural inference, tiling, grayscale quantization, cropping for display and difference plotting. No raw volumes, ink labels or checkpoints are bundled.
