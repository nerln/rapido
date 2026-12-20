# Focus same-device check (`focus_device.py`)

A small engineering check, not a benchmark. It checks that `focus.Focus` gives exactly the
same bytes as the original `Volume.full(mesh)` + `rapido.infer.blend` on **one** device,
using the pinned Reader V3. It does not compare backends against each other, use a real
scroll, use the network, run subprocesses or measure timing. The primary target is a
dedicated Linux WSL2 machine with an RTX 2070 SUPER 8 GB (`--device cuda`). The NUC and the
Mac are checked separately with the same script.

## Requirements

Python 3.12+, torch 2.12+ (already installed; this check does not install it), numpy, and
a C++17 compiler for `build_focus.sh`. pillow and scipy are optional: the check does not
use them and only reports their versions (`null` if missing). You also need the original
V3 checkpoint. `infer.load_v3` checks its SHA-256 and is the only way the weights are loaded.

WSL2 / RTX 2070 SUPER prerequisites:

- The torch build must support compute capability 7.5 (`sm_75`, or a `compute_7x` PTX entry
  ≤ 7.5). The script reads `torch.cuda.get_arch_list()`, records it in the report
  (`hardware.cuda_device.arch`) and exits with code 2 and an explanatory message if no
  entry can run on the GPU. Entries it cannot parse are recorded and never cause a rejection.
- On Linux `build_focus.sh` builds with `-Wall -Wextra -Werror` using `${CXX:-c++}`, normally
  GCC, while the code has only been built with clang. A new GCC warning stops the build.
  Write down the compiler name and version (`c++ --version`) with the result.

## Build and run (from `mesh/`)

    sh build_focus.sh
    PYTHONPATH=.. python focus_device.py --device cuda --checkpoint PATH/TO/V3.pt --out NEW.json

`--device` can be `cpu`, `cuda` or `mps`. The script refuses an `--out` that already
exists and reserves it at start-up (`open(..., "x")`), so nothing else can take the path
during the run. Hardware and versions are collected right after the prerequisite checks,
before any comparison. The JSON is written once all comparisons have finished. Run it once
and never retry. If the run fails, keep any empty or partial output and report the failure.
Exit 0 means PASS. FAIL or INCONCLUSIVE produces a report and exits 1.
A crash can also exit 1 and leave an incomplete file. Exit 2 indicates a usage or prerequisite error.

**MPS is a smoke test only.** MPS has no deterministic mode, so an R5 mismatch on MPS cannot
be told apart from MPS noise; the report says so in `scope`. On the Mac, the `--device cpu`
run is the only deterministic reference. CPU and MPS reports are never compared.

## Fixture (fixed before any run)

- Mesh: one chart of 30x34 nodes, 20 px per cell, so 600x680 px. Built only with `+`/`*`,
  so it is identical on every platform.
- CT: zyx 192x288x320, built from integer hashes and patterns. Byte-identical on every
  platform; the SHA-256 is in the report.
- Tile origins: rows `[0,192,216]`, cols `[0,192,296]`. Both axes end in a flush tile, for 9
  tiles in total.
- Forward: the same callable serves the reference and Focus. On cpu/cuda it is the
  reference `model(x)`. On MPS it is the Metal stem + network. All runs use batch 1,
  float32 and `torch.inference_mode`.
- Deterministic settings (cpu/cuda): `torch.use_deterministic_algorithms(True)`. On cuda
  also: cuDNN deterministic, no benchmark, no TF32, `CUBLAS_WORKSPACE_CONFIG=:4096:8` (unless
  already set). MPS gets no deterministic switch.
- Requests on one Focus session, as (x, y, w, h):
  A `(0,0,180,180)` cold → B `(120,40,560,140)` overlaps A, moves right and ends on the
  global right edge (flush column 296) → C returns to A.

## Preregistered rules (all must hold)

| Rule | Condition |
|---|---|
| R0 fixture | origins as above, slab 17x600x680, A and B overlap, center plane over A∪B has ≥32 distinct values |
| R1 reference | 9 tiles, 9 computed, separate forward counter = 9 |
| R2 cold reduced | A: tiles `[[0,0]]`, 0 hits, 1 call, 1 fetch whose keys = plan `needed` = plan `keys` = stats `keys`; calls < 9; A's keys are a strict subset of the full-mesh keys |
| R3 move/flush | B: tiles `[[0,0],[0,192],[0,296]]`, missing `[[0,192],[0,296]]`, 1 hit, 2 calls, 1 fetch = `needed`; `x+w = 680`; ink in A∩B is identical to A |
| R4 return | C: 1 hit, 0 calls, 0 fetches, no keys; ink and center digests equal A |
| R5 exact | for every request, ink equals the reference map crop and center equals `slab[8]` crop, byte for byte |
| R6 totals | Focus forward counter = sum of `stats.calls` = 3 < 9; exactly 2 provider calls |

In every request, `stats.empty` must be 0. `stats.fresh_empty_origins` is recorded but not
checked separately (with `empty` = 0 it is `[]`); extra stats fields never fail a rule. The forward and provider counters are kept by
the script itself, independently of `Focus` stats, and must agree with them.

**Verdict:** FAIL if any rule fails. INCONCLUSIVE if every rule passes but the reference
ink is constant over A∪B, because then exactness proves little. Otherwise PASS. These
rules are not changed after a run.

## Report contents

Verdict, rules, scope (deterministic or MPS smoke test), settings and inputs (mesh/CT/checkpoint SHA-256). Reference digests and
counts. For each request: plan, stats, the script's own counters, and ink/center SHA-256
for both Focus and the reference crop, plus the number of mismatched pixels and the max
difference. Also: CUDA memory (after load, plus peak allocated/reserved for the reference
phase, the Focus phase and overall), peak RSS, hardware (OS/kernel, WSL2 flag,
distribution, CPU model, logical CPUs, RAM, GPU name/capability/memory/SMs, torch CUDA arch list and whether it supports the GPU) and
versions (Python, torch, CUDA runtime, cuDNN, numpy, and pillow/scipy if installed). The report contains no local
paths, host or user names, GPU UUIDs or timings.
