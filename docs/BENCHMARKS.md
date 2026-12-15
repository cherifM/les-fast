# Benchmarks & Results

Measured numbers behind the README claims. All GPU runs below were made
with headless solver-only harnesses (or the Playwright kernel test)
driving the production WGSL shaders on an AMD Radeon iGPU (RADV RENOIR,
shared system memory) via Chrome 159 / ANGLE-Vulkan, unless noted.
Discrete-GPU numbers will differ (typically much faster); re-run the
harnesses before quoting comparative figures.

## 1. Solver throughput (MLUPS)

Small domain 128×96×48 = 589,824 cells, batched submits synced every
30 steps, no rendering. Effective bandwidth uses f read + f write +
macro write bytes/cell-step (D3Q27: 232 B, D3Q19: 168 B).

| Solver | GPU | Steps | Time | MLUPS | Effective BW |
|---|---|---:|---:|---:|---:|
| D3Q27 TRT (current) | AMD iGPU (RADV) | 600 | 1.73 s | 205 | 48 GB/s |
| D3Q27 TRT (current) | RTX 3060 Laptop | 600 | 1.45 s | 244 | 57 GB/s |
| D3Q19 BGK (current) | AMD iGPU (RADV) | 600 | 1.10 s | 321 | 54 GB/s |
| D3Q19 BGK (current) | RTX 3060 Laptop | 600 | 0.87 s | 405 | 68 GB/s |
| D3Q27 TRT (per-call table arrays, before) | AMD iGPU | 300 | 21.96 s | 8.1 | 1.9 GB/s |

Near-identical throughput on both GPUs indicates the kernels are
compute/latency-bound (actuator loops, equilibrium/Guo algebra), not
DRAM-bound. Optimisations applied since the first measurement (all
algebraically exact): global-const velocity tables (19× on D3Q27),
Π from raw second moments (no per-population equilibrium evals),
single-exp actuator kernel with early-out, redundant normalizes
removed, direct TRT ±-mode equilibrium/Guo formulas. MLUPS gained a
further ~15% on RADV and ~18% on RTX from the last three.
See `docs/PERFORMANCE.md` for methodology and roofline notes.

## 2. Kernel accuracy vs float64 CPU reference

Playwright test `e2e/kernel.spec.ts`: pure BGK D3Q19 (no forcing,
τ = 0.60), 40×32×24 box, 8 steps, interior compared (margin 10 cells
from every boundary, 960 cells):

| Quantity | Value |
|---|---|
| Max abs error (ρ, u components) | **1.2 × 10⁻⁶** |
| Worst cell | (29, 21, 12), ρ: GPU 0.97376788 vs CPU 0.97376666 |
| Cells compared | 960 |
| Assertion bound | 2 × 10⁻⁴ (guards against vacuous/empty comparisons) |

## 3. Stability matrix (steps to divergence; ∞ = stable ≥ run length)

Divergence = first NaN / ρ explosion in macro readback. Default TI=0.08,
Cs=0.17 run config unless noted.

| Solver / τ₀ | 10 m/s (0.10 lat.) | 18 m/s (0.18 lat.) |
|---|---|---|
| D3Q27 TRT, τ₀=0.53 | ~100 steps | ~100 steps |
| D3Q27 TRT, τ₀=0.53, wake=0 | ~100 steps | — |
| D3Q27 TRT, τ₀=0.53, Cs=0 | ~100 steps | — |
| D3Q27 TRT, τ₀=0.56 | stable ≥1000 | ~100 steps |
| **D3Q27 TRT, τ₀=0.60 (shipped)** | **stable ≥3000** | **stable ≥600** |
| D3Q19 BGK, τ₀=0.53 | stable ≥400 | stable ≥600 |
| **D3Q19 BGK, τ₀=0.60 (shipped)** | **stable ≥400** | **stable ≥600** |

The shipped τ₀=0.60 (ν_mol = 0.0333) is the stability-safe floor for TRT
at the UI wind-speed range (4–20 m/s); both solvers share it so A/B
comparisons use identical molecular viscosity.

## 4. Wake validation (summary)

Full protocol and tables: `docs/VALIDATION.md`. Single turbine
(R = 6 cells, Ct = 0.78), centreline deficit vs Gaussian (k=0.04):

| Downstream | Sim TI=0 (1000 steps, Ct′) | Gaussian | Sim TI=0 (old, 3000 steps) |
|-----------:|---:|---:|---:|
| +10 cells (0.8D) | 0.348 | 0.432 | 0.192 |
| +20 cells (1.7D) | 0.254 | 0.286 | 0.127 |
| +40 cells (3.3D) | 0.147 | 0.158 | 0.051 |
| +60 cells (5.0D) | 0.097 | 0.101 | 0.014 |
| +100 cells (8.3D) | 0.008 | 0.052 | −0.017 |

## 5. Live diagnostics sample

Default run at ~45 s (same hardware, D3Q27, Small domain):

| Quantity | Value |
|---|---|
| Max Mach (sampled) | 0.23 |
| Mass drift vs initial ρ=1 | +0.4% |
| Mean kinetic energy | 4.6 × 10⁻³ |
| NaN cells | 0 |

## 6. Test inventory

| Suite | Count | Command |
|---|---:|---|
| Vitest unit tests | 40 | `npm test` |
| Playwright kernel test | 1 | `npm run e2e` |
| Playwright smoke test | 1 | `npm run e2e` |
| Lint / format / typecheck | — | `npm run lint`, `npm run format:check`, `npm run typecheck` |
| WGSL validation (Naga) | 7 shaders | `cargo wgsl` |
