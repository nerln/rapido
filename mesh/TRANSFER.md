# Real-data CUDA check stopped before comparison

**No CUDA result on real CT.** The one attempted PHerc0343 compatibility check on an RTX 2070 SUPER reached the second view and exited with code 1. We kept the [error receipt](../evidence/focus/cuda/error.json) and did not repeat the run. The separate [synthetic test](DEVICE.md) passed on that device.

The check requested A at (4897, 549), B at (4549, 578) and a return to A, each 640 × 640 pixels. It stopped before the reference comparison or image export. The error guard combines an unexpected key, a duplicate within one call and any previously requested key into one error. The receipt alone cannot distinguish the three.

There is a defect in the check itself. It rejects a second request for a CT block even when a different tile needs it. In the [recorded Mac trace](../evidence/focus/343.json), A requested 175 block keys and B requested 75, with 36 in common. These are geometry counts for the same coordinates. The guard would reject that valid sequence. A repeated request does not imply a repeated network transfer. The guard runs before the CT cache lookup. This is a sufficient explanation for a stop on this path. It tells us nothing about the numerical agreement on CUDA.

The [original protocol](../evidence/focus/cuda/TRANSFER.md) and [unchanged check source](../evidence/focus/cuda/focus_transfer.py.txt) are historical evidence. The latter preserves the bytes recorded as `REPO/mesh/focus_transfer.py` in the Mac freeze. It was never used in the Mac trial. Do not run this archived check.

The Linux run used WSL2, Ubuntu 24.04.5, GNU C++ 13.3.0, Python 3.14.10, PyTorch 2.12.1+cu130 and CUDA 13.0. SHA-256 of the locally compiled Linux library was `082e676fcbaf2cfcf2178eeeb993605657563ac9808fa4c8e604dfdb3ef3afc0`. The Reader V3 checkpoint was the same pinned revision as for the Mac.
