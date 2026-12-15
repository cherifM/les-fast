# Performance

Measured with headless solver-only harnesses (no rendering) driving the
production WGSL shaders on 128×96×48 cells (589,824 cells), submits batched
with `onSubmittedWorkDone` every 30 steps, on an AMD Radeon iGPU (RADV
RENOIR, shared system memory) via Chrome 159 / ANGLE-Vulkan. A discrete
GPU (e.g. RTX 3060 Laptop) will be substantially faster; re-measure with
the same harness before quoting comparative numbers.

## Results (this machine, integrated GPU)

| Solver | Steps | Time | MLUPS | Effective bandwidth* |
|---|---:|---:|---:|---:|
| D3Q27 TRT | 600 | 2.00 s | 177 | 41 GB/s |
| D3Q19 BGK | 600 | 1.04 s | 340 | 57 GB/s |

\* Effective bandwidth = MLUPS × bytes/cell/step (f read + f write + macro
write): D3Q27 232 B, D3Q19 168 B. RADV Renoir shared-memory bandwidth is
roughly 60–100 GB/s theoretical, so both solvers are within ~2× of the
roofline here; the remaining gap is compute (strain/actuator/trbFluc).

## Notable finding: velocity-table construction

The D3Q27 tables were originally built as per-call `array<...>()` literals
inside `cxi()`/`cyi()`/… (hundreds of calls per cell). On RADV this was
catastrophically slow (8 MLUPS). Switching to global `const` arrays
(177 MLUPS, ~19×) fixed it; D3Q19 (smaller tables) was less affected
(327 → 340 MLUPS). Lesson: keep hot lookup tables as module-scope consts.

## In-app measurement

The perf HUD (when the device exposes `timestamp-query`) shows per-frame
GPU times for solve/particles/draw passes and MLUPS derived from the
wall-clock step rate. On this ANGLE test environment `timestamp-query`
is unavailable, so the HUD stays hidden there; on standard Chrome/Dawn
it populates automatically.

## Reproduce

Solver-only bench page: allocate the production buffers/pipelines for a
domain, run N steps with periodic `onSubmittedWorkDone` sync, time with
`performance.now()`. (Harness used during development; the Playwright
`e2e/kernel.spec.ts` covers correctness of the same kernels.)
