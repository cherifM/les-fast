# Validation — single-turbine wake vs analytical models

Measured on a real GPU (RTX 3060 / AMD RADV via ANGLE-Vulkan, Chrome 159)
by running the D3Q27 solver headlessly (3000 steps, no rendering) and
sampling the hub-height centreline velocity downstream of one turbine.

## Setup

- Domain 128×96×48, single turbine at (25, 48), hub height 24 cells,
  rotor radius R = 6 cells, Ct = 0.78, yaw 0
- Wind 10 m/s (0.10 lattice), FROM 270° (+x flow), wakeStrength = 1.0
- Log-law inflow (z₀ = 0.5 cells), ν_mol = 0.0333 (τ₀ = 0.60)
- 3000 steps ≈ 2.3 domain flow-throughs (advective time ≈ 1280 steps)
- Analytical references: Bastankhah & Porté-Agel Gaussian and Jensen
  top-hat, wake decay k = 0.04, same formulas as `WakeComparisonPanel`

## Results (TI = 0, laminar inflow) — current solver (Ct′ + wall model)

Centreline velocity deficit `1 − U/U_hub` at hub height, 1000 steps,
wakeStrength = 1.0, with the Shapiro Ct′ actuator correction and the
free-slip + log-law wall-stress bottom condition:

| Downstream | Sim (LBM) | Gaussian | Jensen |
|-----------:|----------:|---------:|-------:|
| +10 cells (0.8D)  | 0.348 | 0.432 | 0.467 |
| +20 cells (1.7D)  | 0.254 | 0.286 | 0.413 |
| +30 cells (2.5D)  | 0.189 | 0.207 | 0.369 |
| +40 cells (3.3D)  | 0.147 | 0.158 | 0.331 |
| +60 cells (5.0D)  | 0.097 | 0.101 | 0.271 |
| +80 cells (6.7D)  | 0.057 | 0.071 | 0.226 |
| +100 cells (8.3D) | 0.008 | 0.052 | 0.191 |

Lateral profile at +40 (sim): dy=0 → 0.147, dy=±6 → 0.086, dy=±12 → 0.004
(wake wider than Gaussian laterally, centreline decay matches well).

### Previous solver (pre-Ct′, bounce-back wall, 3000 steps) for contrast

| Downstream | Sim (old) | Gaussian |
|-----------:|----------:|---------:|
| +10 cells  | 0.192 | 0.432 |
| +20 cells  | 0.127 | 0.286 |
| +40 cells  | 0.051 | 0.158 |
| +60 cells  | 0.014 | 0.101 |
| +100 cells | −0.017 | 0.052 |

The Ct′ = Ct/(1−a)² correction (a from momentum theory) plus the
wall-stress bottom condition moved the centreline deficit from
~40% of Gaussian to within ~10–20% out to 5D.

## Previous results (TI = 0, laminar inflow, superseded)

| Downstream | Sim (LBM) | Gaussian | Jensen |
|-----------:|----------:|---------:|-------:|
| +10 cells (0.8D)  | 0.192 | 0.432 | 0.467 |
| +20 cells (1.7D)  | 0.127 | 0.286 | 0.413 |
| +30 cells (2.5D)  | 0.081 | 0.207 | 0.369 |
| +40 cells (3.3D)  | 0.051 | 0.158 | 0.331 |
| +60 cells (5.0D)  | 0.014 | 0.101 | 0.271 |
| +80 cells (6.7D)  | −0.007 | 0.071 | 0.226 |
| +100 cells (8.3D) | −0.017 | 0.052 | 0.191 |

Lateral profile at +40 cells (sim deficit): dy=0 → 0.051, dy=±6 → 0.010,
dy=±12 → −0.041 (outside the wake).

## Interpretation

The simulated wake is **weaker and recovers faster** than both analytical
models at this resolution/settings:

- Centreline deficit is roughly 40–50% of the Gaussian value in the near
  wake and decays to ~0 by 5–7D, vs. Gaussian still ~0.07–0.10 there.
- The wake is also narrower than the Gaussian shape at +40 cells.

Likely contributors (known modelling compromises, in expected order):

1. **High molecular viscosity**: τ₀ = 0.60 (ν_mol = 0.0333 lattice units)
   is required for TRT stability at wind speeds up to 20 m/s
   (τ₀ ≤ 0.56 diverges; verified on GPU). This diffuses the wake rapidly.
2. **Coarse rotor resolution**: R = 6 cells (12 cells/diameter) with
   σ_axial = 1.5, σ_ε = 0.75 cell Gaussian smoothing smears the deficit.
3. **Laminar inflow (TI=0)**: no ambient turbulence to sustain the deficit
   shape the analytical models assume (their k was calibrated for the
   turbulent atmospheric boundary layer).

## TI = 0.08 run (operational default, time-averaged)

Same setup with TI = 0.08, sampling the macro field every 100 steps
from step 1500 to 3000 and averaging (16 samples):

| Downstream | Sim deficit (avg) | Gaussian | Sim U |
|-----------:|------------------:|---------:|------:|
| +10 cells  | 0.075 | 0.432 | 0.0925 |
| +20 cells  | −0.006 | 0.286 | 0.1006 |
| +40 cells  | −0.110 | 0.158 | 0.1110 |
| +60 cells  | −0.165 | 0.101 | 0.1165 |
| +100 cells | −0.217 | 0.052 | 0.1217 |

Lateral profile at +40 (averaged): dy=0 → −0.110, dy=±6 → −0.18/−0.12,
dy=±12 → −0.20/−0.18 (i.e. centreline is *slower* than its surroundings —
the wake signature is present relatively, on top of a downstream
speed-up bias).

Interpretation: even time-averaged over 1500 steps, the downstream mean
velocity rises ~+20% by +100 cells. Two contributors:

1. **Incomplete phase averaging**: the largest inflow structures have
   temporal periods up to ~16,000 steps (phase rate 0.004·U₀), so a
   1500-step window does not average them out — coherent fast/slow
   streaks persist and advect downstream (Taylor hypothesis).
2. **Small mass/momentum drift**: mean density rose ~2% over 3000 steps
   in both TI=0 and TI=0.08 runs (extrapolated inflow + zero-gradient
   outflow are not exactly flux-balanced).

A production-grade TI validation needs ≥15,000-step averaging windows.
The laminar (TI=0) table above remains the cleanest comparison.

## How to reproduce

The measurement used a throwaway harness page driving `lbmD3Q27.wgsl`
directly (same initialisation as `LbmD3Q27Solver`, single turbine,
3000 steps, macro readback). The in-app equivalent: set TI slider to
0.01 (minimum), wake strength 1.0, place one turbine via the layout
editor, run ~3000 steps, and compare disc velocities between turbines
in a row against `WakeComparisonPanel`'s Gaussian curve.

## Bottom line

With the Ct′ actuator correction and the wall-stress bottom condition,
the centreline deficit tracks the Gaussian model within ~10–20% out to
5D at this coarse resolution (R = 6 cells); the wake remains somewhat
wider laterally than Gaussian and recovers fully by ~8D. Analytical
comparisons in the UI are therefore useful engineering references, with
the caveats above (viscosity floor, coarse rotor, TI averaging).
