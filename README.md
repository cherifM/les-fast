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
| West (x=0) | Turbulent inflow equilibrium (log-law + fluctuations) |
| East (x=NX) | Zero-gradient (Neumann) outlet |
| North/South (y) | Periodic |
| Bottom (z=0) | Full bounce-back (no-slip) |
| Top (z=NZ) | Free-slip specular reflection |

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
| **AEP Calculator** | Annual Energy Production from Rayleigh (k=2) wind distribution; capacity factor; CO₂ offset |
| **Wake Comparison Panel** | Side-by-side: Gaussian (Bastankhah & Porté-Agel) vs Jensen (Top-Hat) analytical models vs LBM simulation; configurable wake decay k |
| **ABL Wind Profile** | Live log-law + power-law + TI(z) vertical profile chart |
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
│   └── OffshoreWindFarmLab.tsx     Main React component; RAF loop; sim orchestration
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
    ├── AepPanel.tsx                AEP calculator (Rayleigh distribution)
    ├── WakeComparisonPanel.tsx     Jensen vs Gaussian vs LBM comparison
    ├── AblProfile.tsx              Vertical ABL wind profile visualiser
    └── ReportExporter.tsx          HTML report generator with canvas snapshot
```

---

## Physical Model Details

### LBM Collision (D3Q27 TRT)

The Two-Relaxation-Time scheme relaxes symmetric and antisymmetric modes at different rates:

```
f_out[q] = f[q] - ω⁺·(f_sym - f_eq_sym) - ω⁻·(f_asym - f_eq_asym)
```

where:
- **ω⁺** = 1/τ⁺ is determined by the Smagorinsky viscosity (τ⁺ = 0.504 + 3·ν_SGS)
- **ω⁻** = 1/τ⁻, with magic parameter Λ = (τ⁺−½)(τ⁻−½) = 3/16

The magic parameter eliminates grid-scale oscillations and improves boundary-condition accuracy.

### Actuator Line Method (ALM)

Each turbine has 3 blades × 8 radial segments = 24 Gaussian force points:

```
F_axial = -½ · Ct_eff · kernel(r,z) · tipLoss(r/R) · |u_disc| · u_disc
F_tang  = F_axial · 0.08 · (r/R)          (wake rotation)
```

Prandtl tip-loss: `F = acos(exp(-3(1-r/R) / (2(r/R)²))) × 2/π`

### Atmospheric Boundary Layer

Log-law inflow profile:
```
U(z) = U_hub × ln(z/z₀) / ln(z_hub/z₀)
```

Monin-Obukhov stability correction (Businger-Dyer):
- Stable (L>0): `φ_m = 1/(1 + 5ζ)` — suppresses turbulence
- Unstable (L<0): `φ_m = (1−16ζ)^(−¼)` — enhances convective mixing

---

## Domain Sizes

| Preset | Cells | ~Physical | VRAM |
|--------|-------|-----------|------|
| Small  | 128×96×48   | 1.3×1.0×0.5 km | ~150 MB |
| Medium | 192×128×64  | 1.9×1.3×0.65 km | ~350 MB |
| Large  | 256×160×80  | 2.6×1.6×0.8 km | ~650 MB |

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
