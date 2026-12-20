# Reproduce the two paired surfaces

This is a research replay for a separate, clean checkout. Use [the session command](SESSION.md) for your own exports. Do not mix the two cases. The benchmark can represent separate surface charts on one canvas. The session command takes one registered chart at a time.

## Inputs and comparison

* **PHerc0306B.** The [source geometry](https://github.com/SirProdigle/pherc0306b-first-letters/tree/7e40c10c231b8ebe4c9ce6dbc92e4f931bee1ab3/submission/code/surface/inputs) and [right-end decision](https://github.com/SirProdigle/pherc0306b-first-letters/blob/7e40c10c231b8ebe4c9ce6dbc92e4f931bee1ab3/submission/code/surface/DECISION_touchup.json) define a local change. We reconstruct V0 and V5R_rightend on the same carrier before the later ARAP flattening. The hard mask contains 2,878 nodes. Including the tapered border, 4,468 XYZ entries change.
* **PHerc0343.** We put [w047 and w048](https://github.com/Nieuwlaar/pherc343-first-letters/tree/e8370f1f88a211166056df62ea6fcfffe4a1063e/outputs) on one grid using the [integer placements](https://github.com/Nieuwlaar/pherc343-first-letters/blob/e8370f1f88a211166056df62ea6fcfffe4a1063e/mesh/build_concat.py#L11-L26). The two charts remain separate before joining. We keep w048 in overlaps. The revised geometry is the published joined tifxyz. Comparing XYZ entries, including invalid markers, gives 2,497 changed nodes.

The surface edits belong to the cited projects. The earlier states are our reconstructions. We use our own fixed renderer for both versions, plus the same Reader V3 weights and inference path. The original authors used different processing. This test makes no claim to reproduce their published ink images.

## What the clock measured

One M4, one run of each path per surface, verified local CT and a warm model. Times cover layout, sampling, inference and blending. They exclude import, model load, input verification, CT page pre-touch, encoding, export and correctness checks. The initial computation is needed once to populate the cache.

| Surface | Initial | Revision from cache | Full revision | Timer ratio | Prediction cache | Process peak RSS |
|---|---:|---:|---:|---:|---:|---:|
| PHerc0306B | 119.74 s | 12.59 s | 121.97 s | 9.69× | 590 MB | 5.48 GB |
| PHerc0343 | 36.98 s | 8.38 s | 39.29 s | 4.69× | 202 MB | 4.10 GB |

The [frozen protocol](METHOD.md) called for wall time. The recorded [Python timer](../evidence/mesh/stages.log) used [mach_absolute_time](https://developer.apple.com/documentation/driverkit/mach_absolute_time), which pauses while the Mac sleeps. [System events](../evidence/mesh/sleep-all.log) show sleep during both processes. Stage boundaries were not timestamped individually. The ratios describe the recorded intervals only. Neither uninterrupted user latency nor the wall-time threshold can be established from this run. Both processes finished without a restart. No measurement was repeated.

The deterministic checks are independent of timing. Both replays matched the fresh slab and map, independent tile counts and 462,196 scalar CT checks across the two states of both surfaces, including blank regions. [Raw results](../evidence/mesh/score.json) preserve the original automatic verdict. The two edit sizes and their cache savings need not generalize to other surfaces. These tests do not establish adoption by the original authors.

## Recorded checks

[Design](METHOD.md) · [Local preregistration manifest](recorded.sha256) · [Geometry pins](geometry.json) · [Environment](environment.txt) · [Source URLs and digests](sources.json).

The original manifest includes the exact compiled kernel digest. It is a local record without an external timestamp. To reproduce, compile locally and record the new binary hash. The helper checks every other pinned file against the original. Different OS, compiler, framework, or hardware versions can change numerical results and timings. Local reports are written separately from the evidence in the repository.

## Run on a Mac with Apple silicon

Start from the repository root. Use Python 3.12 and Apple command line tools. The scan blocks alone occupy about 10.57 GB of storage. Each block must be available in the original raw Zarr representation. The first volume needs more than 4,065 simultaneous file descriptors. Check the process limit before starting. Use an otherwise idle machine, prevent sleep and keep the drive connected. The original Mac had 16 GB of unified memory.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r mesh/requirements.txt
curl -fsSL --retry 2 'https://huggingface.co/domenicor046/reader-v3/resolve/aee1d64bced4eb35546348f3d276b9e2a0b99c46/reader-v3.pth' -o reader-v3.pth
cd mesh
export PYTHONPATH=..
unset PYTORCH_MPS_FAST_MATH PYTORCH_MPS_PREFER_METAL
sh compile.sh
python download/fetch_replay.py .
python download/fetch_replay.py . --offline
python mesh_inputs.py .
python pin_build.py
python -m unittest test_mesh_inputs test_mesh_ink test_probe test_render test_mesh_trial
mkdir run
python bench_mesh.py 306 ../reader-v3.pth run &&
python bench_mesh.py 343 ../reader-v3.pth run &&
python score_mesh.py run
python check_numbers.py run
python difference_sizes.py run
python inspect_mesh.py run gallery
```

Open `gallery/index.html` locally. Keep all raw reports, including any STOP. The small synthetic driver test does not assert a speed ratio and can print STOP independently of the real benchmark. The real verdict is recorded only in `run/score.json` after both runs. The post-run commands read existing files and never run inference or score again.

## Reading the figures

The overview shows the CT plane at offset +0.5 voxel along the nearest grid normal. The blue-green and gold mask distinguishes any byte change in the prediction, including changes by one level. The two windows were chosen after scoring. Among full 512 × 512 windows at multiples of 128 pixels we took the closest to 50% changed input coverage, with ties in row and column order. No prediction value entered this selection. To rebuild from saved outputs, install Matplotlib 3.11.2 and run `python overview.py run overview.png`. The [offline gallery](../figures/mesh/gallery.html) shows every grid window with a change, 24 on the first surface and 22 on the second. The [distribution of change sizes](../evidence/mesh/difference-sizes.json) is a descriptive analysis after scoring. Crossing 128 means the value moved from below 128 to at least 128 or vice versa. It is not a validated ink threshold.

## Attribution

The [Vesuvius Challenge CT Scans of Herculaneum Papyri](https://scrollprize.org/data#how-to-cite), the [PHerc0306B data](https://github.com/SirProdigle/pherc0306b-first-letters#licence-credits-and-citation) and the [PHerc0343 meshes](https://github.com/Nieuwlaar/pherc343-first-letters#licence) are credited to the projects linked here. Derived figures are distributed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Changes include geometry reconstruction, CT sampling, inference and visualization. The [Reader V3 weights](https://huggingface.co/domenicor046/reader-v3) are downloaded separately and verified before loading. See [software and data terms](../REPRODUCE.md#sources-and-rights).
