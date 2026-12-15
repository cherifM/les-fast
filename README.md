# WebGPU LBM/LES Offshore Wind Farm Workbench

A real-time, browser-based Large Eddy Simulation (LES) of an offshore wind farm using the Lattice-Boltzmann Method (LBM), powered entirely by [WebGPU](https://gpuweb.github.io/gpuweb/). No server backend required — runs in Chrome/Edge 113+.

![Screenshot](./screenshot.png)

---

## Features

### Physics

| Feature | Details |
|---------|---------|
| **D3Q27 TRT solver** | 27-velocity LBM with Two-Relaxation-Time collision (magic parameter Λ = 3/16) — fully isotropic, eliminates checkerboard instability |
| **D3Q19 BGK solver** | Alternative single-relaxation-time solver for comparison |
| **Smagorinsky SGS** | Sub-grid scale turbulence closure; Cs ∈ [0.05, 0.28] |
| **Actuator Line Method** | 3-blade × 8-segment rotating rotor; Prandtl tip-loss; tangential (wake-rotation) force; TSR = 6 |
| **Log-law ABL** | Atmospheric boundary layer inflow with roughness length z₀; replaces power-law |
| **Atmospheric stability** | Monin-Obukhov length L: stable (L>0) suppresses turbulence; unstable (L<0) enhances it |
| **Coriolis force** | Configurable Coriolis parameter f = 2Ω sin(lat); produces Ekman spiral |
| **Multi-scale inflow turbulence** | 3-octave sinusoidal (Kolmogorov-inspired) with Taylor frozen-turbulence advection and wall damping |

### Boundary Conditions

| Boundary | Type |
|----------|------|
| Flow-axis upstream face | Turbulent inflow: log-law + fluctuations, non-equilibrium extrapolation (reduced acoustic reflection) |
| Flow-axis downstream face | Zero-gradient (Neumann) outlet |
| Lateral faces | Periodic |
| Bottom (z=0) | Full bounce-back (no-slip) |
| Top (z=NZ) | Free-slip specular reflection |

The horizontal boundary roles follow the wind direction: the dominant wind axis
gets the inflow/outlet faces and the lateral axis is periodic, so arbitrary wind
directions (and the direction sweep) are physically consistent. Ground/sky walls
take precedence at corners.

### Visualisation

- **Wake deficit** — blue→red deficit colormap on 24 horizontal + 3 vertical XY/XZ slices
- **Vorticity (ωz)** — z-component of vorticity using 5-point finite differences
- **Q-criterion** — 2D Q = Ω² − S² vortex identification
- **Particle streaklines** — 64 Lagrangian tracers (RK2 advection) with 12-point ring-buffer trails; half seeded at rotor tip positions (helical tip vortices); rendered as tubes via ray-segment closest approach
- **Atmospheric haze** — exponential distance fog
- **Turbine geometry** — tower, nacelle, rotor disc, rotating blades with Phong lighting

### Analysis & Engineering Tools

| Tool | Description |
|------|-------------|
| **Convergence charts** | Power P(t), thrust T(t), disc velocity u/U₀ per turbine; CSV export |
| **AEP Calculator** | Annual Energy Production from Rayleigh (k=2) or ERA5 speed histogram; capacity factor; CO₂ offset; toggle between distributions |
| **Wake Comparison Panel** | Side-by-side: Gaussian (Bastankhah & Porté-Agel) vs Jensen (Top-Hat) analytical models vs LBM simulation; configurable wake decay k |
| **ABL Wind Profile** | Live log-law + power-law + TI(z) vertical profile chart |
| **Wind Rose** | 16-sector × 4-speed-bin polar frequency histogram from ERA5 data |
| **ERA5 Metocean Import** | Drag-and-drop CSV; auto-detects u100/v100, u10/v10, or wspd/wdir columns; computes site stats (mean speed, direction, dominant sector); applies settings to simulation |
| **Turbine Layout Editor** | Canvas drag-drop editor: add/move/delete turbines over the full domain; apply layout restarts the solver with new positions |
| **Multi-Direction LBM Sweep** | Runs solver for N directions (4–16), records steady-state farm power; polar power chart; direction-weighted AEP when ERA5 data is loaded |
| **Report Exporter** | Full HTML report with canvas snapshot, physics parameters, turbine performance table, embedded CSV |
| **Auto-yaw Optimization** | Gradient-ascent yaw control: perturbs global yaw offset, keeps change if farm power improves >1% |

---

## Quick Start

```bash
git clone <this-repo>
cd LES
npm install
npm run dev
# Open http://localhost:5173 in Chrome/Edge 113+ (WebGPU required)
```

### Requirements

- **Chrome 113+** or **Edge 113+** with WebGPU enabled
- GPU with WebGPU support (integrated or discrete; ~2 GB VRAM for Large domain)
- Node.js 18+ for development

---

## Architecture

```
src/
├── app/
│   └── OffshoreWindFarmLab.tsx     Main React component; RAF loop; sweep state machine; sim orchestration
├── solver/
│   ├── lbmD3Q27.wgsl               D3Q27 TRT collision + ALM + Coriolis + log-law ABL
│   ├── lbmD3Q27.ts                 TypeScript wrapper; ring-ping-pong buffers
│   ├── lbmD3Q19.wgsl               D3Q19 BGK + same physics as D3Q27
│   ├── lbmD3Q19.ts                 D3Q19 wrapper; SolverParams type
│   ├── metricsShader.wgsl          GPU metrics: disc-averaged U/P/T per turbine
│   └── SolverMetrics.ts            Async GPU readback for convergence monitoring
├── render/
│   ├── scene3D.wgsl                Ray-marched scene: slices, turbines, particles, haze
│   ├── renderer3D.ts               Render pipeline; camera + particle buffer management
│   ├── particles.wgsl              Lagrangian particle advection (RK2, ring buffer)
│   ├── ParticleSystem.ts           Particle system: helical tip + uniform grid seeding
│   └── camera.ts                   Orbit camera; uniform buffer packing (all f32)
└── components/
    ├── LbmConfig.tsx               Collapsible config: solver, domain, physics, ABL sliders
    ├── MetricsChart.tsx            3-panel canvas charts (P/T/u) + CSV export
    ├── AepPanel.tsx                AEP calculator (Rayleigh or ERA5 histogram)
    ├── WakeComparisonPanel.tsx     Jensen vs Gaussian vs LBM comparison
    ├── AblProfile.tsx              Vertical ABL wind profile visualiser
    ├── ReportExporter.tsx          HTML report generator with canvas snapshot
    ├── WindRose.tsx                16-sector × 4-bin polar frequency chart
    ├── Era5Importer.tsx            ERA5 CSV parser + wind rose + metocean stats
    ├── TurbineLayoutEditor.tsx     Canvas drag-drop turbine layout editor
    └── DirectionSweep.tsx          Multi-direction LBM sweep + polar power chart
```

---

## ERA5 Data Format

The ERA5 importer accepts CSV files from the [Copernicus Climate Data Store](https://cds.climate.copernicus.eu/). Download **ERA5 hourly data on pressure levels or single levels** for `100m u-component of wind` and `100m v-component of wind`.

Supported column formats (auto-detected, comma or semicolon delimited):

| Priority | Columns | Level |
|----------|---------|-------|
| 1st | `u100`, `v100` | 100 m (hub height) |
| 2nd | `u10`, `v10` | 10 m (fallback) |
| 3rd | `wspd`, `wdir` | Pre-computed |

Example CSV header: `time,latitude,longitude,u100,v100`

Wind direction is computed as **meteorological FROM direction**: `atan2(-u, -v)` — matching the simulation's `windDirectionDeg` convention (270° = westerly inflow).

After loading, click **↗ Apply mean wind to simulation** to set the speed and direction sliders from the ERA5 site mean.

---

## Physical Model Details

### LBM Collision (D3Q27 TRT)

The Two-Relaxation-Time scheme relaxes symmetric and antisymmetric modes at different rates:

```
f_out[q] = f[q] - ω⁺·(f_sym - f_eq_sym) - ω⁻·(f_asym - f_eq_asym)
```

where:
- **ω⁺** = 1/τ⁺ is determined by the Smagorinsky viscosity (τ⁺ = 0.60 + 3·ν_SGS, clamped to [0.60, 1.96]; ν_mol = 0.033 — τ₀≤0.56 was verified to TRT-diverge at high wind speeds, so 0.60 is the stability-safe floor, shared by both solvers)
- **ω⁻** = 1/τ⁻, with magic parameter Λ = (τ⁺−½)(τ⁻−½) = 3/16, derived from the *clamped* τ⁺ so the pair satisfies Λ exactly at every cell

The magic parameter eliminates grid-scale oscillations and improves boundary-condition accuracy. Body forces (actuator line + Coriolis) use **Guo forcing** — source `(1−ω/2)·G` split into TRT ± modes with the half-force velocity — so the delivered momentum is exactly **F** in both solvers.

### Actuator Line Method (ALM)

Each turbine has 3 blades × 8 radial segments = 24 Gaussian force points. Force
magnitudes are normalised so the integrated thrust equals ½·Ct·A·u_disc²
(annulus weight 2rΔr/R² per blade segment, unit-integral Gaussian
(2π)^1.5·σ_axial·σ_ε²), and scale ∝ R² across domain presets:

```
F_seg   = ½ · Ct_eff · A · u_disc² · tipLoss(r/R) · (2·r·Δr/R²)/3
F_axial = -wakeStrength · F_seg · kernel / ((2π)^1.5 · σ_axial · σ_ε²)
F_tang  = F_axial · 0.08 · (r/R)          (wake rotation)
```

Prandtl tip-loss: `F = acos(exp(-3(1-r/R) / (2(r/R)²))) × 2/π`

### Atmospheric Boundary Layer

Log-law inflow profile:
```
U(z) = U_hub × ln(z/z₀) / ln(z_hub/z₀)
```

Monin-Obukhov stability correction (Businger-Dyer):
- Stable (L>0): turbulence multiplier `1/φ_m = 1/(1 + 5ζ)` — suppresses turbulence
- Unstable (L<0): turbulence multiplier `1/φ_m = (1−16ζ)^(−¼)` — enhances convective mixing

(The multipliers above are the reciprocal of the Businger–Dyer φ_m profile
function, applied to inflow turbulence intensity; the mean profile itself uses
the integrated ψ_m correction.)

---

## Domain Sizes

| Preset | Cells | ~Physical | VRAM |
|--------|-------|-----------|------|
| Small  | 128×96×48   | 1.3×1.0×0.5 km | ~150 MB |
| Medium | 192×128×64  | 1.9×1.3×0.65 km | ~370 MB |
| Large  | 256×160×80  | 2.6×1.6×0.8 km | ~770 MB |

(D3Q19 uses ~30% less than the D3Q27 figures above.)

Physical scale assumes dx ≈ 10 m (rotor diameter ≈ 120 m for Small preset).

---

## Keyboard / Mouse Controls

| Action | Control |
|--------|---------|
| Orbit camera | Left-drag |
| Pan camera | Right-drag |
| Zoom | Scroll wheel |
| Reset camera | Button in sidebar |

---

## References

1. Bastankhah, M. & Porté-Agel, F. (2014). *A new analytical model for wind-turbine wakes*. Renewable Energy, 70, 116–123.
2. Jensen, N.O. (1983). *A note on wind generator interaction*. Risø-M-2411.
3. Lallemand, P. & Luo, L.-S. (2000). *Theory of the lattice Boltzmann method: Dispersion, dissipation, isotropy, Galilean invariance, and stability*. Phys. Rev. E, 61(6), 6546.
4. Smagorinsky, J. (1963). *General circulation experiments with the primitive equations*. Monthly Weather Review, 91(3), 99–164.
5. Sørensen, J.N. & Shen, W.Z. (2002). *Numerical modeling of wind turbine wakes*. J. Fluids Eng., 124(2), 393–399.
6. Businger, J.A. et al. (1971). *Flux-profile relationships in the atmospheric surface layer*. J. Atmos. Sci., 28(2), 181–189.

---

## License

MIT — see [LICENSE](./LICENSE).
