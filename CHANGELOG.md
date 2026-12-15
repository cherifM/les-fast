# Changelog

All notable changes to this project are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versioning follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed (real-GPU verification pass)
- Metrics readback now starts after `queue.submit()` (was: Dawn dropped every
  metrics frame — "used in submit while mapped" — freezing metrics at zero)
- Frame backpressure via `onSubmittedWorkDone()` gate (unbounded submission
  queues starved `mapAsync` and OOM-crashed slower GPUs)
- TRT stability: τ₀ raised 0.53 → 0.60 in both solvers (τ₀≤0.56 diverged to
  NaN within ~100 steps at high wind; 0.60 verified stable at 18 m/s)

### Added
- GPU resource lifecycle: `destroy()` on all GPU-owning classes, called on
  restart/unmount (previously every restart leaked ~760 MB on Large)
- Single RAF loop with generation token (no zombie loops on restart/unmount);
  auto-yaw survives restarts; GPU/validation errors surfaced in UI
- Direction-aware boundary conditions (flow axis = inflow/outflow, lateral =
  periodic) with non-equilibrium-extrapolation inflow, both WGSL solvers
- Guo body forcing (BGK + TRT ± split): delivered momentum = F exactly
- Normalised actuator-line force: integrated thrust = ½·Ct·A·u², scales ∝R²
- TRT magic parameter Λ=3/16 satisfied exactly (ω⁻ derived from clamped τ⁺)
- Rotor metrics sampled on the disc plane (axial component, disc-normal plane)
- Shared log-law + Monin-Obukhov ψm profile (TS init ≡ WGSL inflow);
  hub height passed via params instead of hardcoded 24 cells
- Weber/AEP extras: Weibull MLE distribution mode, Monte Carlo P10/P50/P90
  uncertainty, layout presets + JSON export/import with domain scaling
- GPU-readback report snapshot (WebGPU canvas `toDataURL` is unreliable)
- Solver device-limit guards and degenerate-domain validation
- `?e2e=1` diagnostic hook (step/metrics/snapshot) for Playwright smoke tests

### Removed
- Dead code: `volumeRenderer`, `turbineRenderer`, `wakeIsoSurfaces`,
  `sliceRenderer.wgsl` (contained the shader twice), four stub solver shaders

### Infrastructure
- Vitest unit suite (29 tests: inflow profile, Weibull, ERA5 parser, wake
  models, layout JSON, Monte Carlo)
- GitHub Actions CI: typecheck + tests + build; Naga WGSL validation job
