# TODO — Planned Enhancements

## 2. Weibull Distribution Fit to ERA5 Data — DONE (2026-12-15)

Implemented in `src/utils/weibull.ts` (MLE shape via Newton iteration, scale
c=(mean v^k)^(1/k)) and wired into `AepPanel.tsx` as a third distribution mode
(Rayleigh / Weibull / ERA5 histogram) showing fitted k/c *and* a histogram
overlay chart (ERA5 bars + fitted curve). Unit tests in
`tests/weibull.test.ts` (recovers k=2.3/c=9 from synthetic quantiles).

**Goal**: Replace the fixed Rayleigh assumption (k=2) in `AepPanel.tsx` with a proper Weibull fit computed from the uploaded ERA5 records.

**What to implement**:
- **MLE / Least-squares Weibull fit** to the ERA5 speed histogram:
  - Estimate shape parameter `k` (Weibull k) and scale parameter `c` using the Method of Moments or Maximum Likelihood Estimation
  - `k` controls the distribution shape (Rayleigh = k=2; offshore typically k=2.0–2.4; onshore k=1.6–2.0)
  - `c` is the Weibull scale (related to mean by `Vmean = c × Γ(1+1/k)`)
- **UI changes** in `AepPanel.tsx`:
  - Add "Weibull fit" as a third distribution option (alongside Rayleigh and ERA5 histogram)
  - Display fitted k and c parameters
  - Show fitted Weibull curve overlaid on the ERA5 histogram
- **AEP formula update**:
  - Replace `rayleighPDF(v, vmean)` with `weibullPDF(v, k, c)`
  - `PDF(v) = (k/c) × (v/c)^(k−1) × exp(−(v/c)^k)`

**Files to modify**: `src/components/AepPanel.tsx`, `src/components/Era5Importer.tsx`

**References**:
- IEC 61400-1 §11.9 (wind resource assessment)
- Carta et al. (2009) _Review of wind speed distributions and their application in wind energy analysis_

---

## 3. Uncertainty Quantification — Monte Carlo Wind Variability — DONE (2026-12-15)

Implemented in `src/utils/monteCarloAep.ts` (seeded mulberry32 + Box–Muller;
speed-scale σ=√(6%²+2.5%²) via density resampling, wake σ=7.5% factor;
P10/P50/P90/mean + mini-histogram) and wired into `AepPanel.tsx`
("Run MC (N=1000)" + P-bars + histogram). Runs synchronously in <10 ms, so
no Web Worker is needed. Deterministic AEP refactored into
`computeFarmAep`/`distProbs` (shared). Unit tests in
`tests/monteCarlo.test.ts`.

**Goal**: Propagate wind speed uncertainty through the AEP calculation using Monte Carlo sampling, to produce confidence intervals (P10/P50/P90) rather than a single AEP estimate.

**What to implement**:
- **Uncertainty sources**:
  - Interannual variability: σ_IAV ≈ 6% of mean wind speed (typical offshore)
  - Measurement uncertainty: σ_meas ≈ 2–3% (anemometer calibration)
  - Wake model uncertainty: σ_wake ≈ 5–10% of farm power
- **Monte Carlo engine** (pure TypeScript, runs in a Web Worker to avoid blocking UI):
  - Draw N=1000 samples of `Vmean ~ N(μ, σ_IAV²)` and Weibull k ± uncertainty
  - Compute AEP for each sample using the power curve
  - Report P10, P50, P90 percentiles
- **UI**: 
  - Add "Run MC (N=1000)" button in `AepPanel.tsx`
  - Show P10/P50/P90 bars below the AEP summary
  - Mini histogram of the AEP distribution
- **Performance**: Target <500 ms for N=1000 samples (pure JS is fast enough for this)

**Files to create**: `src/utils/monteCarloAep.ts` (or Web Worker file)  
**Files to modify**: `src/components/AepPanel.tsx`

**References**:
- DNV-ST-0437 §9 (wind resource uncertainty)
- Clifton et al. (2016) _IEA Wind TCP Task 32: Workshop on Wind Lidar Uncertainty_

---

## 4. Turbine Layout Export / Import as JSON — DONE (2026-12-15)

Implemented in `src/data/layoutPresets.ts` (presets `grid_5x2`, `staggered_3x3`
(8 turbines — offset middle column), `cluster_3`; versioned JSON serialise +
validated/scaled parse) with UI in `TurbineLayoutEditor.tsx` (preset dropdown,
⬇/⬆ JSON buttons). Unit tests in `tests/layout.test.ts`.

**Goal**: Allow users to save their custom turbine layouts to a JSON file and reload them in a future session, or share layouts between users.

**What to implement**:

### 4a. Export
- **"Export layout" button** in `TurbineLayoutEditor.tsx`
- Serialises the turbine array to JSON:
  ```json
  {
    "version": 1,
    "domain": { "nx": 128, "ny": 96, "nz": 48 },
    "turbines": [
      { "x": 35, "y": 20, "z": 0, "radius": 6, "hubHeight": 24, "ct": 0.78, "yawDeg": 0 },
      ...
    ]
  }
  ```
- Triggers `URL.createObjectURL(new Blob([json], {type:'application/json'}))` download

### 4b. Import
- **"Import layout" button** (file input) in `TurbineLayoutEditor.tsx`
- Parses JSON, validates fields (nx/ny bounds check, radius > 0, etc.)
- If domain doesn't match current preset, show warning: "Layout was designed for NX×NY×NZ — scaling to current domain?"
- **Scaling**: if the user confirms, rescale `x`, `y` proportionally: `x_new = x_old × (nx_new / nx_old)`
- Loads turbines into editor canvas without triggering restart yet (user clicks Apply)

### 4c. Layout presets (optional)
- Bundle 2–3 example layouts in the source as JSON:
  - `"grid_5x2"` — 5 columns × 2 rows, 7D spacing
  - `"staggered_3x3"` — classic offshore stagger
  - `"cluster_3"` — 3 tight clusters of 3
- Accessible from a "Load preset" dropdown in the editor

**Files to modify**: `src/components/TurbineLayoutEditor.tsx`  
**Files to create** (optional): `src/data/layoutPresets.ts`

---

# Review — Full Code Review Fixes (2026-12-15)

All review findings implemented. `tsc --noEmit` ✅, `vite build` ✅, all 5 WGSL
shaders validated with Naga (`cargo wgsl`) ✅. Not yet run in a real GPU browser —
visual/physics behaviour (wake strength with the new actuator normalisation,
TRT τ₀=0.53) should be spot-checked in Chrome.

## Phase 0 — stability
- `destroy()` on both solvers, `SolverMetrics`, `Renderer3D`, `ParticleSystem`;
  called on restart/unmount (previously every Restart leaked ~760 MB on Large)
- Single RAF loop + generation token (no more duplicate `loop`/`loop2` zombie
  loops); auto-yaw now survives restarts; restart failures surface via
  `setGpuError` instead of a silent black screen; StrictMode-safe init
- D3Q19 uniform ring actually rotates (was dead code — all batched steps saw
  the final `time`); D3Q19 shader compilation check added; `uncapturederror` surfaced
- `SolverMetrics.read()` never wedges/rejects; 0-turbine dispatch guarded;
  metrics attributed to dispatch-time sweep/gen; sweep cleared on restart
- Deleted dead code: `volumeRenderer`, `turbineRenderer`, `wakeIsoSurfaces`,
  `sliceRenderer.wgsl` (contained the shader twice), 4 stub solver `.wgsl`s

## Phase 1 — quick wins
- Periodic-seam z off-by-one (`gid.z` → wrapped `sz`); turbulence RMS normalisation 0.87 → 0.57
- Wake slices composite front-to-back for downward rays; XZ slices honour viz mode;
  chronological particle trails (no teleport streaks); disc interior/nacelle entry fixes
- Particles advect on accumulated solver time (sub-stepped RK2), wind-aware reseeding,
  live `uRef`; wake-panel deficit normalised by lattice uRef
- Panels draw correctly when opened late (`open` in effect deps); >8 turbines plotted
  with cycling colours; deferred object-URL revokes; ERA5 spread `RangeError` fixed

## Phase 2 — physics
- Direction-aware BCs: flow axis = inflow/outflow, lateral axis periodic (both shaders);
  ground/sky precedence at corners; non-equilibrium-extrapolation inflow
- Guo forcing (BGK + TRT ± split, half-force velocity): delivered momentum = F exactly
  (was ω·F, ~15× solver-dependent)
- Actuator normalisation: integrated thrust = ½·Ct·A·u², scales ∝ R², matches metrics
- TRT: τ₀=0.53, ω₋ derived from clamped τ₊ ⇒ Λ=3/16 exact (was unreachable at τ₀=0.504)
- Metrics sampled on the disc plane ⊥ disc normal, axial component (was hub-height x–y slice, |u|)
- Shared log-law + Monin-Obukhov ψm profile in TS init and WGSL; hub height via params
  (17th field) instead of hardcoded 24 cells; strain one-sided at faces

## Known remaining items
- Smagorinsky strain still from un-streamed `fIn` neighbours (race-free, one-step lag) — documented in code
- Report snapshot uses GPU readback (`Renderer3D.captureSnapshot`); verify in Chrome
- `plan.md` still references the deleted stub files (historical doc, harmless)

---

# Review 2 — Tests, CI, Weibull, Layout Presets (2026-12-15)

- **Vitest suite** (`tests/`, 24 tests, all passing): ABL profile/ψm parity,
  Weibull MLE recovery, ERA5 parser (u100/v100, wspd/wdir, fallback, NaN rows,
  200k-record stats), Jensen/Gaussian/farm wake models, layout presets +
  JSON round-trip/scaling/validation.
- **CI** (`.github/workflows/ci.yml`): typecheck + tests + production build on
  push/PR; separate job validates all WGSL with Naga (`cargo wgsl`).
- **Weibull AEP mode**: MLE fit to ERA5 speeds in `AepPanel` (k, c shown),
  third toggle beside Rayleigh/ERA5.
- **Layout presets/JSON**: preset dropdown (Grid 5×2, Staggered, Cluster ×3),
  export/import with domain scaling + validation messages in the editor.
- Still pending for a real GPU browser: visual calibration of wake strength /
  TRT τ₀, report snapshot check (no WebGPU adapter in the dev container).

---

# Review 3 — Monte Carlo UQ + domain validation (2026-12-15)

- **Monte Carlo AEP uncertainty** in `AepPanel`: "Run MC (N=1000)" propagates
  interannual (6%), measurement (2.5%) and wake-model (7.5%) uncertainty into
  P10/P50/P90 bars (seeded PRNG, reproducible per run).
- Refactored AEP maths: `distProbs` memo + shared `computeFarmAep`/`pcTurbine`
  in `src/utils/monteCarloAep.ts` (panel and MC use the same code path).
- Solver constructors now reject degenerate domains (nx,ny,nz ≥ 2).
- Tests: 29 passing (5 new MC tests). tsc/build/WGSL all green.

---

# Review 5 — Remaining-list completion (2026-12-15)

Everything from the remaining-items list that is implementable in-repo:

- **Hygiene**: LICENSE, CHANGELOG, Dependabot, release workflow, trimmed
  `.gitignore`, refreshed `plan.md`, README VRAM corrected, screenshot regenerated.
- **WGSL dedupe**: shaders generated from shared parts (`npm run gen:shaders`);
  CI drift check; GPU-verified identical stability at 18 m/s.
- **App**: ErrorBoundary; ui.tsx extraction; touch/pinch controls; keyboard
  shortcuts + help overlay; responsive mobile panel; localStorage settings +
  layout persistence; metrics history decimation; per-turbine yaw (UI +
  solver API + per-turbine auto-yaw); gust modulation; speed sweep panel;
  WebM recording; GPU timestamp perf HUD (feature-gated); device-limit guards.
- **Quality**: ESLint (0 errors/warnings) + Prettier (CI-enforced);
  Playwright smoke test (real-GPU verified locally, SwiftShader-tolerant in CI).
- **Validation**: `docs/VALIDATION.md` — single-turbine wake vs Gaussian/Jensen
  measured on GPU (3000 steps): sim deficit ≈40–50% of Gaussian near wake,
  recovers by ~5D (high ν_mol=0.033 + coarse R=6 cells); TI=0.08 needs
  time-averaged sampling (documented).

## Still open (needs hardware/time beyond this session)
- ~~Time-averaged wake validation campaign (TI>0 sampling)~~ — DONE (Review 6, 7)
- ~~Smagorinsky strain from streamed fields~~ — investigated: streamed-field
  strain tripped the GPU watchdog (D3Q27 device-lost at first dispatch);
  reverted to neighbour-moment lag, documented in `common-tail.inc`.
  The BC pull itself was still deduped into `streamedPop` (verified neutral).
- Cross-platform manual testing (macOS/Windows/Firefox/Safari) — CI E2E matrix
  (ubuntu/windows/macos, SwiftShader) added; real-GPU manual pass still manual
- ~~Iso-surface extraction~~ — DONE: marching tetrahedra + overlay (Review 6)
- ~~Component extraction of the main app file beyond ui.tsx~~ — DONE for
  HelpOverlay + keyboard/video hooks; frame loop stays in the app by design

---

# Review 6 — todo.md completion pass (2026-12-15)

- **Strain/BC refactor**: pull BCs deduped into `streamedPop` (gen parts);
  streamed-field strain tried and reverted (GPU watchdog on integrated GPU —
  cost ~7×Q evaluations/cell), documented in code. GPU-verified: both solvers
  stable 400 steps at 18 m/s, D3Q19 stats bitwise-identical to pre-refactor.
- **Time-averaged validation**: TI=0.08, 16 samples over steps 1500–3000 —
  downstream mean still rises ~+20% by +100 cells (long-period inflow modes
  not phase-averaged + ~2% mass drift); documented in `docs/VALIDATION.md`.
  (Found+fixed a double-count bug in the harness centreline sample.)
- **Iso-surface**: marching-tetrahedra extractor (`src/render/isoSurface.ts`,
  unit-tested) + GPU overlay pipeline in `Renderer3D` (also in snapshots),
  deficit referenced to local log profile, periodic async extraction in app
  loop, UI toggle + level slider (persisted). GPU-verified: discrete wake
  blobs behind each turbine.
- **AEP completions**: Weibull-vs-ERA5-histogram overlay chart; Monte Carlo
  mini-histogram under P10/P50/P90 bars (+ `histEdges/histCounts` in result).
- **Layout import**: confirm-before-scaling dialog when domains differ.
- **Extraction**: `HelpOverlay`, `useKeyboardShortcuts`, `useVideoRecorder`.
- **CI**: E2E matrix ubuntu/windows/macos.
- Vitest scoped to `tests/` (was swallowing the Playwright spec). 33 tests.

---

# Review 7 — ideas.md verification ladder + physics upgrades (2026-12-15)

Implemented from `ideas.md` in its suggested order (smart subset):

1. **Diagnostics + MLUPS**: GPU diagnostics monitor (Mach, mass drift, KE,
   NaN/neg-pop counts, hub probe) with HUD + auto-pause guard; MLUPS in perf
   HUD. Bench on RADV iGPU: D3Q27 177 MLUPS, D3Q19 340 MLUPS — after fixing
   a 19× slowdown from per-call WGSL table-array construction (now global
   const arrays). See `docs/PERFORMANCE.md`.
2. **Kernel checks**: lattice isotropy/moments unit tests (both lattices),
   TRT Λ formula test, and a Playwright kernel test comparing the real
   D3Q19 WGSL against a float64 CPU reference (interior, <2e-4) — passes
   on real GPU. Smoke test now also asserts finite metrics.
3. **Physics**: Hou non-equilibrium strain (local/streamed, replaces
   finite-difference lag); divergence-free curl inflow turbulence;
   regularized (Hermite-projected) inflow; sponge + top damping layers;
   free-slip bottom + log-law wall stress (Moeng-style); actuator Ct′
   correction — validation centreline deficit now tracks Gaussian within
   ~10–20% to 5D (was 2–3× weak); geostrophic forcing param + PI
   hub-speed control (freestream probe). φ_m relabelled as 1/φ_m
   turbulence multiplier in README/code.
4. Deliberately NOT done (documented): cumulant/RR collision (TRT τ₀=0.60
   is the safe baseline per ideas.md itself), Mann/precursor inflow
   (curl turbulence is the cheap divergence-free step), layout rotation
   for sweeps (direction-aware BCs mitigate), convective outlet
   (sponge covers the robust 80%), thermal D3Q7 (stability multiplier
   retained, correctly labelled).

---

# Review 8 — ideas.md Phase A verification + performance (2026-12-15)

- **Taylor–Green check**: KE decay matches analytic ν within ~2% at N=48;
  short-time L2 errors 1.6e-3/1.2e-3/0.7e-3 at N=24/32/48 (smoke-grade,
  transient-dominated). D3Q19 consistent.
- **Actuator-disc benchmark**: metrics thrust ≡ applied Ct′ thrust
  (0.5698); measured induction a=0.159 vs theory 0.265 (coarse viscous ALM).
- **Grid convergence**: Small/Medium/Large wake deficits measured; near-wake
  deficit grows with refinement (Large overshoots Gaussian), far wake
  recovers faster than Gaussian at all resolutions. Non-monotone vs the
  analytical model — Medium closest overall.
- **Acoustic pulse**: apparent outlet reflection ≈0.55 incl. spreading/
  damping (sponge outlet); energy decays 131→11 over 400 steps.
- **Performance**: Π from raw moments, single-exp actuator kernel, redundant
  normalizes removed, direct TRT ±-mode algebra, hoisted windVector.
  D3Q27: 205 MLUPS (RADV) / 244 (RTX 3060); D3Q19: 321 / 405. RTX engaged
  via VK_ICD_FILENAMES (99% util); both GPUs similar ⇒ compute-bound.
- **AA in-place streaming deferred**: with direction-aware inflow/outflow/
  wall BCs + regularized inlet, AA is high-risk and traffic-neutral
  (swap pass reads/writes the same population volume); memory saving is
  its only certain win. Revisit only if Large-preset memory becomes the
  binding constraint.
- Kernel e2e test had a vacuous comparison loop (NZ=16 < 2×margin);
  fixed box/margin + compared-count assertion. Real maxDiff 1.217e-6.
- App bug found en route: Medium/Large exceed default 128 MB
  maxStorageBufferBindingSize — app now requests adapter max limits.

---

# Review 9 — ideas.md remaining items (2026-12-15)

Implemented:
- **ABL profile validation**: downstream U(z) tracks log law within
  ~5–10% for z≥3 cells (z=1 coarse-cell wall effect as expected).
- **Charnock roughness**: negative roughness sentinel = α (slider shows
  "Charnock α=…"); TS fixed-point solve for z0(α, U_hub), used by both
  init and WGSL inflow/wall stress via effectiveRoughness(). Unit-tested.
  Note: at 10 m/cell the physical Charnock z0 (~1e-4 cells) saturates at
  the shaders' 0.1-cell floor — Charnock here means "smoothest offshore
  setting", with the floor providing the coarse-grid minimum.
- **Tower drag**: cylinder drag on cells within 1.5 cells of tower axes.
- **Curl inflow extended to 5 octaves** (RMS-normalised by Monte Carlo of
  the exact formula; divisor 0.0815).

Investigated and deliberately not adopted:
- **Regularised BGK for D3Q27** (τ₀=0.52 and 0.56): both diverged at
  18 m/s (~150/~225 steps) — 2nd-order Hermite regularisation is
  insufficient here (full RR needs 3rd-order recursive terms). Reverted
  to TRT τ₀=0.60 (git-reverted experiment; stability stats identical).
- **AA in-place streaming**: high BC-integration risk, traffic-neutral;
  memory-only win. Deferred.
- **Convective outlet**: sponge already gives apparent R≈0.55 (incl.
  spreading); convective needs prev-plane state plumbing — deferred.
- **Mann-box inflow**: spectral tensor from memory is unverifiable
  against a reference here; curl-5-octave retained.
- **Blade-element ALM**: Ct′ retained; BEM needs validated polar data
  and a separate design pass.
- **Perf**: Π-moments, single-exp actuator, redundant-normalize removal,
  TRT pair algebra, hoisted windVector → D3Q27 205/244 MLUPS (RADV/RTX),
  D3Q19 321/405. Both GPUs similar ⇒ compute-bound (see PERFORMANCE.md).

---

# Review 4 — Real-GPU verification findings (2026-12-15)

Ran the app on a real GPU (RTX 3060/AMD via ANGLE-Vulkan + Playwright) and found
three bugs invisible to unit tests:
1. **Metrics readback order**: `mapAsync()` before `queue.submit()` made Dawn
   drop every metrics frame ("used in submit while mapped") — metrics froze at
   zero. Readback now starts after submit.
2. **No frame backpressure**: submitting every RAF on a slow GPU grows the
   submission queue unboundedly (starves `mapAsync`, OOM-crashes device).
   Frames are now gated on `onSubmittedWorkDone()`.
3. **TRT divergence**: τ₀=0.53 diverged to NaN within ~100 steps (even at
   F=0/CS=0; D3Q19 unaffected). τ₀=0.56 stable at 10 m/s but not 18 m/s;
   **τ₀=0.60 verified stable at 18 m/s** (600+ steps, bounded ρ/|u|) — adopted
   for both solvers. uDisc evolves smoothly (0.091→0.079 over 300 steps).
- `screenshot.png` regenerated from the live GPU sim (offscreen capture;
  this sandbox's Vulkan-WSI present path is broken even for trivial shaders,
  unrelated to app code).
- `?e2e=1` hook exposes step/metrics/snapshot for Playwright smoke tests.
