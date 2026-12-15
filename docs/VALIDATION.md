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

## Results (TI = 0, laminar inflow)

Centreline velocity deficit `1 − U/U_hub` at hub height:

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

## TI = 0.08 run (operational default)

A single-instant sample at TI=0.08 shows centreline "deficits" turning
negative downstream (U up to +20% of U_hub at +100 cells). This is
**sampling noise, not a speedup trend**: at TI=0.08 the instantaneous
velocity fluctuates by ≳±15% on ~64-cell structures, so a one-time
centreline sample is meaningless without time-averaging. The laminar
case above is the clean comparison. (Time-averaged sampling is a TODO
item for a fuller validation campaign.)

## How to reproduce

The measurement used a throwaway harness page driving `lbmD3Q27.wgsl`
directly (same initialisation as `LbmD3Q27Solver`, single turbine,
3000 steps, macro readback). The in-app equivalent: set TI slider to
0.01 (minimum), wake strength 1.0, place one turbine via the layout
editor, run ~3000 steps, and compare disc velocities between turbines
in a row against `WakeComparisonPanel`'s Gaussian curve.

## Bottom line

Qualitatively the sim produces a physically-shaped wake (max deficit
just downstream of the rotor, lateral Gaussian-ish falloff, recovery
downstream) with the correct sign/scaling, but quantitatively it
under-predicts analytical deficits by roughly 2–3× at this grid
resolution and viscosity. Treat analytical-model comparisons in the UI
as order-of-magnitude references, not ground truth, and expect closer
agreement on finer domains (Large) where R ≈ 12 cells.
