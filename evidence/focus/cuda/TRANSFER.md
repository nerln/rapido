# Focus CUDA transfer check (`focus_transfer.py`): preregistration

A single compatibility check of `focus.Focus` on real public data on the WSL2 machine (RTX 2070
SUPER 8 GB, Python 3.14, torch 2.12.1+cu130). It is not a benchmark and makes no cross-backend claim.
These rules are fixed before the run and are not changed afterwards.

## Gate (all required before running, checked by the operator)

1. `focus_device.py --device cuda` on this machine reported **PASS** (DEVICE.md).
2. The separate MPS benchmark reported a positive opportunity.
3. No PHerc0343 CT is cached anywhere on the machine; the CT cache is created fresh inside `--out`.
4. `focus_ct.py` imports `numcodecs` lazily (only for compressed arrays). If it still imports it
   at module level, the script refuses with exit 2 before any output or download.

Nothing else (no unseen or future Mac result) is a prerequisite. Run once. If it fails, it is not
repeated; keep every output and report the result.

## Run (from `mesh/`)

    PYTHONPATH=.. python focus_transfer.py --checkpoint PATH/TO/V3.pt --out FRESH_DIR

`FRESH_DIR` must not exist; it is created at start and never removed. Exit codes: 0 PASS;
1 FAIL, INCONCLUSIVE or error (`error.json` written, outputs kept); 2 refused before any output.
Output on the console: `stage ...` progress lines and one final JSON result line only (Python
warnings are captured and counted in the report).

## Fixed inputs

- Surface: only `meta.json`, `x.tif`, `y.tif`, `z.tif` of the published joined mesh
  `concat_w047-w048_R5B2_z9500-11000.tifxyz`, downloaded once each (no redirects, no retries) from the
  pinned `sources.json` URLs; byte size and SHA-256 must match the pin before they are read with
  `mesh_session.read_surface` (scale from `meta.json`).
- CT: `PublicCT` on the official S3 level-0 array from the `ct/343/.zarray` pin in `sources.json`
  (equal to the URL prefix of every `343-ct.json` record). The `.zarray` bytes stored in the fresh
  cache must match the pinned size and SHA-256; the array must be uncompressed.
- Weights: `infer.load_v3` only. Forward: `infer.make_forward(model, True)` (reference `model(x)`),
  the same callable for Focus and oracle. Settings: `focus_device.configure(torch, "cuda")`,
  `CUBLAS_WORKSPACE_CONFIG=:4096:8` unless already `:16:8`.
- Windows (x, y, w, h), one Focus session: **A** `(4897, 549, 640, 640)` cold → **B**
  `(4549, 578, 640, 640)` overlapping A → **C** = A again.

## CT block budget and integrity (fail closed)

Before any CT block download, the proposed keys (union of the cold plans of A and B) must all have a
`343-ct.json` record (`bytes` = 128³, `zero_fill` false) and number ≤ 350, and surface files +
`.zarray` + proposed blocks must be ≤ 350 downloads. The provider wrapper accepts only proposed keys,
each at most once, and hashes every returned block itself; a SHA-256 different from its record
stops the run before that block is used. Note: transient HTTP failures inside `focus_ct.fetch`
are retried by that module (≤ 3 attempts per object, before the data is used); the script itself
never retries.

## Oracle (independent of Focus, same device)

For a window: covering global tiles from `infer.starts` (flush tiles included), y-major; their
bounding pixel box; the global `layout` of the whole mesh sliced to the cells under that box,
rendered with `Volume._render` into a 17-plane slab from exactly the blocks fetched so far
(A: after A; B: after B); `infer.prepare` per tile; the same forward; Hann weights accumulated on the
bounding box in y-major order; normalisation, clip and truncating cast; crop to the window last.
Expected keys are computed separately from the global layout (`keys_for`). No re-tiling, no Focus
call, no full-surface render or inference. C is compared with oracle A.

## Rules (all must hold)

| Rule | Condition |
|---|---|
| T0 inputs | A and B overlap; proposed keys = global-layout keys of A ∪ B; ≤ 350 blocks; ≤ 350 downloads in total |
| T1 cold A | tiles = covering(A), all missing, 0 hits; 1 fetch = plan `needed` = plan `keys` = stats `keys` = oracle keys; calls = forward counter = non-empty tiles; `empty` = oracle empty tiles |
| T2 move B | tiles = covering(B); missing = tiles not in A (non-empty, fewer than all); hits = the rest; 1 fetch = `needed` = global keys of the missing tiles; plan `keys` = oracle keys ⊆ fetched; calls = non-empty missing tiles; ink in A∩B identical to A |
| T3 return | tiles = covering(A), all hits, 0 calls, 0 fetches, no keys; ink and center SHA-256 equal A |
| T4 exact | A, B ink and center equal their oracle byte for byte; C equals oracle A (zero tolerance) |
| T5 CT integrity | every fetched block: own SHA-256 = record = `PublicCT` content = cache receipt; receipt ETag = record ETag; raw size; network bytes = 128³ × blocks; fetched = `needed` of A ∪ B ⊆ proposed |
| T6 totals | Focus forward counter = Σ `stats.calls`; provider calls = requests with non-empty `needed`; oracle forward counter = Σ oracle calls |

**Verdict:** FAIL if any rule fails; INCONCLUSIVE if all pass but the oracle ink of A or B is
constant; otherwise PASS. Any exception: ERROR (`error.json`, exit 1).

## Outputs in `FRESH_DIR`

`surface/` (pinned files), `ct-cache/` (fresh `PublicCT` cache with receipts), `A_ink.png`,
`A_ct.png`, `B_ink.png`, `B_ct.png` (exact 8-bit grayscale Focus ink and center CT plane, PNG
round-trip verified) and `report.json`: verdict, rules, settings, hardware/versions, input
digests, proposed keys and fetched block SHA-256, per-request plan/stats/counters/digests and
mismatch counts, oracle work (tiles, forward calls, empty tiles, cells, slab shape), work totals
including the return, download counts, CUDA memory after load and peak allocated per phase and
overall, peak RSS, warning counts. No local paths, host or user names, GPU UUIDs or timings.

## Afterwards

On receipt, the Mac compares the PNGs with its already available MPS reference full maps as
separate descriptive evidence only. That comparison does not change this verdict and supports no
backend superiority claim.

## Operator preflight and scope

Before the attempt, build locally with `sh build_focus.sh` from mesh on WSL, check the ELF library and imports, checkpoint digest and DNS for the two pinned hosts. No CT or model run during these checks. The fixed requests have been checked against the pinned block inventory on the Mac from geometry alone. The comparison shares the kernel, Reader V3, tile preparation and blending weights. It checks localized rendering, global coordinates, tile selection, reuse and window composition against a different implementation of that path. It cannot verify the model or the kernel in isolation.
