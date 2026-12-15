# Architecture (current)

> Replaces the original planning doc. For the historical feature plan and
> review history, see `todo.md`; for user-facing docs, see `README.md`.

## Overview

Browser-only WebGPU LBM/LES wind-farm simulator. One React component
(`src/app/OffshoreWindFarmLab.tsx`) owns the GPU device, the single RAF frame
loop, solver/renderer/particle instances, direction & speed sweeps, yaw
optimisation, and all UI panels.

## Source layout

```
src/
├── main.tsx                  StrictMode root + ErrorBoundary
├── app/
│   └── OffshoreWindFarmLab.tsx   Device/init, frame loop (with backpressure),
│                                 restart lifecycle (destroy + generation token),
│                                 sweeps, gusts, video export, keyboard/touch
├── solver/
│   ├── lbmD3Q27.wgsl/.ts     D3Q27 TRT (Λ=3/16) + Smagorinsky + ALM + Guo forcing
│   ├── lbmD3Q19.wgsl/.ts     D3Q19 BGK, same physics (generated, see below)
│   ├── gen/                  WGSL parts (common head/tail, tables, mains)
│   ├── metricsShader.wgsl    Disc-plane axial metrics per turbine
│   └── SolverMetrics.ts      Double-buffered async readback (read AFTER submit)
├── render/
│   ├── scene3D.wgsl          Ray-marched slices/turbines/particles/fog
│   ├── renderer3D.ts         Pipeline, offscreen snapshot readback
│   ├── particles.wgsl,
│   │   ParticleSystem.ts     RK2 tracers, sub-stepped, wind-aware seeding
│   └── camera.ts             Orbit camera (touch pinch supported by app layer)
├── components/               LbmConfig, MetricsChart, AepPanel (Rayleigh/
│                               Weibull/ERA5 + Monte Carlo), WakeComparisonPanel,
│                               AblProfile, WindRose, Era5Importer,
│                               TurbineLayoutEditor (presets + JSON + per-turbine yaw),
│                               DirectionSweep, SpeedSweep, ReportExporter, ui
├── data/layoutPresets.ts     Layout presets + JSON serialize/parse/scale
└── utils/
    ├── weibull.ts            MLE Weibull fit + PDF
    └── monteCarloAep.ts      Seeded MC AEP uncertainty (P10/P50/P90)
```

## WGSL generation

The two solver shaders share most physics code. Edit only the parts in
`src/solver/gen/parts/`, then run:

```bash
npm run gen:shaders   # assembles lbmD3Q19.wgsl / lbmD3Q27.wgsl
```

CI verifies the generated files are in sync (`git diff --exit-code`) and
validates all WGSL with Naga (`cargo wgsl`).

## Key invariants

- Solvers require dx=dt=1 and nx,ny,nz ≥ 2 (enforced in constructors);
  buffer sizes are checked against device limits before allocation.
- τ₀=0.60 in both solvers (τ₀≤0.56 TRT-diverges at high wind; verified on GPU).
- Metrics `read()` must be called after `queue.submit()` (before = Dawn drops
  the whole command buffer).
- Frame loop has backpressure: ≤1 submitted frame in flight
  (`onSubmittedWorkDone` gate) — prevents unbounded queue growth on slow GPUs.
- `physToLat` conversions: wind m/s × 0.01 → lattice units.
