# Performance

Measured with headless solver-only harnesses (no rendering) driving the
production WGSL shaders on 128×96×48 cells (589,824 cells), submits batched
with `onSubmittedWorkDone` every 30 steps, via Chrome 159 / ANGLE-Vulkan.
Two GPUs on the same machine were measured: the AMD Radeon iGPU
(RADV RENOIR, shared system memory) and the discrete RTX 3060 Laptop
(engaged via `VK_ICD_FILENAMES=nvidia_icd.json` + PRIME offload env;
confirmed at 99% utilisation in `nvidia-smi`).

## Results (current shaders)

| Solver | GPU | Steps | Time | MLUPS | Effective bandwidth* |
|---|---|---:|---:|---:|---:|
| D3Q27 TRT | AMD iGPU (RADV) | 600 | 1.73 s | 205 | 48 GB/s |
| D3Q27 TRT | RTX 3060 Laptop | 600 | 1.45 s | 244 | 57 GB/s |
| D3Q19 BGK | AMD iGPU (RADV) | 600 | 1.10 s | 321 | 54 GB/s |
| D3Q19 BGK | RTX 3060 Laptop | 600 | 0.87 s | 405 | 68 GB/s |

\* Effective bandwidth = MLUPS × bytes/cell/step (f read + f write + macro
write): D3Q27 232 B, D3Q19 168 B.

The near-identical MLUPS on both GPUs (205 vs 244) shows the kernels are
**compute/latency-bound, not DRAM-bound**: the RTX 3060 has ~6× the memory
bandwidth of the shared-memory iGPU but only ~1.2× the throughput. The
remaining cost is per-cell arithmetic (streaming BC branches, equilibrium
and Guo evaluations, actuator segment loops with transcendentals).

## Optimisation history (all algebraically exact, GPU-reverified)

| Change | Effect |
|---|---|
| Velocity tables: per-call `array<...>()` literals → global `const` arrays | D3Q27 on RADV: 8 → 177 MLUPS (~19×) |
| Smagorinsky Π from raw second moments (analytic equilibrium moment) instead of per-population feq evaluations | included in current numbers |
| Actuator kernel: single `exp(-q2)` with early-out instead of two exps | included |
| Redundant `normalize()` calls removed in actuator tangent force (unit by construction) | included |
| TRT collision: direct feS/feA + gS/gA pair formulas (half the equilibrium/Guo evals) | +15% RADV, +18% RTX |
| `windVector()` hoisted out of `streamedPop` (was per-population sin/cos in source; compiler already hoisted it — no measurable change, kept for clarity) | neutral |

Stability and accuracy were re-verified after each change (600 steps at
18 m/s bounded; kernel e2e max error unchanged at 1.2×10⁻⁶).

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
`e2e/kernel.spec.ts` covers correctness of the same kernels.) To select
the discrete GPU on PRIME systems, launch Chrome with
`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json` and confirm
engagement via `nvidia-smi` utilisation during the run.
