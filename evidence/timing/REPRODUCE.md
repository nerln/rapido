# Reproduce the time-to-view experiment on a Mac

Copy the entire `evidence/timing/focus` directory to a new working directory outside the current checkout. Change into that new directory. Its top-level JSON files describe the published run. Your run writes to a new `proof` subdirectory. Required tools are Python 3.12, Git, curl and the Apple command line tools. The measurement requires MPS. The original software versions are listed in [runtime.txt](focus/runtime.txt).

## Environment and inputs

```sh
git clone https://github.com/nerln/rapido.git rapido
git -C rapido checkout --detach 7a795f0ddb8bd1080f544e9463ca3e1260c44036
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r runtime.txt
(cd rapido/mesh && sh build_focus.sh)
mkdir -p inputs proof
cp rapido/mesh/sources.json inputs/
curl -fsSL --retry 2 'https://huggingface.co/domenicor046/reader-v3/resolve/aee1d64bced4eb35546348f3d276b9e2a0b99c46/reader-v3.pth' -o reader-v3.pth
shasum -a 256 -c frozen.sha256
python code/obtain.py
```

The geometry inputs, level-0 metadata, 974 raw CT blocks and the Reader V3 checkpoint are checked against fixed SHA-256 values. The union of the original and joined chart needs 974 blocks. The actual joined chart needs 973. The measured workload is local, with an ordinary operating system page cache. Allow several GB of temporary space. Never run the experimental scripts with Python optimization enabled, since integrity checks rely on assertions.

## Measure

```sh
unset PYTORCH_MPS_FAST_MATH PYTORCH_MPS_PREFER_METAL PYTORCH_ENABLE_MPS_FALLBACK
python code/measure.py --preflight
caffeinate -i python -B -u code/measure.py
python code/verify.py
```

See [PLAN.md](focus/PLAN.md) for what is inside the timers. The experiment helper uses the public Rapido methods for all four arms. It takes the existing published locations in order and withholds the earlier pixels until scoring. The mesh code validates its own pinned geometry. The source loader verifies the checkpoint and uses weights-only loading. Two synthetic forward passes and one short synthetic blend precede measurement. Each sequence starts with a new CT reader and empty prediction cache. Threads may overlap CPU tile preparation with the GPU in the whole-map and independent-crop paths. The implementation differences are part of the measured workflows.

Every request has an elapsed time from the start of its arm and hashes of decoded ink and CT pixels. The first round also saves the arrays, including one complete map and central CT plane. Later round hashes must match the saved arrays. The scorer crops the decoded full-map TIFFs again, recounts pixel discrepancies and produces [requests.csv](focus/requests.csv) and [results.json](focus/results.json). Prior hashes from the public run are additional evidence and do not replace the new full-map reference. The raw timing files contain no external attestation of clock readings.

For the figure and self-contained HTML, use Python 3.12 with NumPy 2.2.6, Pillow 12.3.0 and Matplotlib 3.10.1 to run `python code/gallery.py`. These outputs do not require MPS. [Attribution and reuse](../../mesh/FOCUS.md#credit-and-licence).

The separate [whole-map CLI comparison](../../mesh/TIMING.md) provides original arguments, source pins, timings and decoded output evidence. This package contains no Villa code or checkpoints and does not launch another project. The [offline verifier](../../mesh/check_timing.py) works directly from this repository.
