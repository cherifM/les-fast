# Fix: screen flickering on Windows

## Root cause
All GPU work for a frame (sim steps, metrics, particles, screen render) is recorded
into one command encoder and submitted once. `SolverMetrics.dispatch()` records a
`copyBufferToBuffer` into a SINGLE staging buffer while `read()` may still have that
buffer mapped via `mapAsync`. Copying into a mapped buffer makes the whole command
buffer invalid → the submit (including the render pass) is dropped → the frame is
never presented → flicker. Worse on Windows because readback latency is higher.

## Plan (minimal change)
- [ ] Double-buffer the metrics staging buffer in `SolverMetrics.ts`:
      - two staging buffers + per-buffer `inFlight` flags + `latestSlot`
      - `dispatch()` copies into the slot that is NOT currently being read (skips if busy)
      - `read()` maps `latestSlot` only when it is free
- [ ] (Safety) Reconfigure the WebGPU context after a canvas resize so the swapchain
      can't present a stale/mismatched texture on Windows.
- [ ] `npx tsc --noEmit` + `npx vite build` to verify.
- [ ] Ask user to retest on Windows (WebGPU can't be verified headless).

## Review
- `SolverMetrics.ts`: replaced the single `staging` buffer with two staging buffers
  (`staging[]`), per-buffer `inFlight[]` flags, and `latestSlot`. `dispatch()` now
  copies into the slot not being read (skips if both busy); `read()` maps `latestSlot`
  only when free. This guarantees a metrics copy is never recorded into a mapped
  buffer, so the per-frame command buffer stays valid and the render is always
  presented — eliminating the dropped-frame flicker.
- `OffshoreWindFarmLab.tsx`: the resize ResizeObserver now reconfigures the WebGPU
  context after changing the canvas backing store, so the swapchain can't present a
  stale texture on resize (secondary flicker source on Windows/D3D12).
- Verified: `npx tsc --noEmit` clean; `npx vite build` succeeds.
- Not testable headless — needs a retest on the Windows machine.


---

# Plan: transient / acoustics / work reduction — branch experiments (step by step)

Robustness + accuracy are hard gates: an experiment merges to `main` only if it
passes them; otherwise the branch is deleted and the rejection is recorded here
(same precedent as the reverted regularised-BGK experiment). One change per
branch, branched from current `main`. Nothing here is implemented yet — this
plan awaits user approval before any branch is created.

## Grounding in current code (`main@5fdb13c`)
- Already done: ABL log-law init via `inflowProfileScale()` + Charnock
  `effectiveRoughness()` in both `_initDistributions()`; sinusoidal TI seed
  perturbations; downstream/top sponge in `extraForces` (0.03 / 0.02);
  regularised inlet populations.
- Not done: ρ=1 everywhere at init; init perturbations are independent sines,
  NOT divergence-free (the WGSL `turbFluc` curl form is not mirrored in TS
  init); no wake-deficit initial field; no precursor; no grid sequencing.
- Acoustics: outlet is zero-gradient pull in `streamedPop` (reflective for
  sound); top/bottom are specular mirrors; D3Q27 TRT `ω−` is slaved to the
  Smagorinsky `ω+` through Λ=3/16, so bulk viscosity is NOT independent;
  D3Q19 BGK single-ω has no bulk/shear split at all.
- Measurement assets already exist: `/tmp/opencode/wgsltest/{tg,pulse,disc,
  bench,profile}.html`, `DiagnosticsMonitor` (Mach, mass drift, NaN),
  `WakeComparisonPanel.farmDeficit` (Bastankhah Gaussian, unit-tested),
  Phase A gates in `docs/VALIDATION.md`.

## Universal per-branch gate (all branches)
1. `npm test` (42 unit), `typecheck`, `lint`, `build` green; `npm run gen:shaders`
   + clean `git diff` if WGSL parts touched; Naga shader validation.
2. Physics spot-checks vs `main` baseline long run: steady disc power/thrust
   and hub speed within ~2%, no NaN/Mach>0.6 in `DiagnosticsMonitor`, mass
   drift not worse.
3. The branch's own metric (below) must show a real improvement — "no harm"
   alone does not justify a merge.
4. Record numbers + merge/reject decision in this file's Review section.

## Branches, in order
- [ ] **0. `exp/baseline-transient-harness`** (prerequisite, no solver change):
      quantify today's transient — steps until disc power / hub speed settle
      within a few % of the long-run mean, initial Mach/density ringing decay.
      Without this baseline no later "win" is claimable.
- [ ] **1. `exp/smart-init-wake`** (highest expected win, init-only, zero risk
      to steady physics): multiply the ABL init field by
      `(1 − farmDeficit(x,y,z))` per cell (shared helper in `lbmD3Q19.ts`,
      used by both solvers; Gaussian model, k≈0.04). Unit tests: zero deficit
      upstream of every turbine, peak at wake centreline, superposition cap.
      Gate: time-to-steady ↓ vs branch 0; steady values unchanged (gate 2).
- [x] **2a. `exp/divfree-init`** — REJECTED in branch 0 harness (no measurable benefit): mirror the WGSL curl (`turbFluc` at t=0)
      in the TS init perturbations so the initial field is divergence-free.
      Cheap; likely part of the acoustic shock actually comes from here.
- [x] **2b. `exp/consistent-pressure`** — REJECTED in branch 0 harness (4× worse ρ ringing):
      ρ_init from Bernoulli of the initial field,
      `ρ ≈ 1 − |u|²/(2cs²)`, vs ρ=1. Note at u_lat=0.1 this is only ~1.5%
      and the ABL is sheared/turbulent, not irrotational — measure initial
      density-ringing amplitude in the harness; keep only if it clearly drops.
- [x] **3. `exp/bulk-viscosity`** — MERGED (ω_b=0.7 default + density anchor): decouple the trace/bulk mode
      from shear (separate τ_bulk < τ_shear → higher bulk viscosity) instead
      of Λ-slaved ω−. Sweep τ_bulk; measure acoustic-pulse decay (`pulse.html`)
      AND Taylor–Green decay + disc momentum (bulk must not damp physical
      shear/vorticity). D3Q19 BGK cannot do this without MRT — defer unless
      D3Q27 proves the win. Separate sub-branch `exp/outlet-sponge`: sweep
      downstream sponge strength/width and outlet treatment; pulse-reflection
      vs last-turbine wake damping tradeoff.
- [x] **4. `exp/grid-sequencing`** — REJECTED (650 vs 550 equiv steps):: spin up on Small preset, transfer to
      Medium/Large (first via macro→equilibrium reconstruction; full-f
      interpolation only if the cheap version proves insufficient). Gate:
      total wall-time to steady (coarse + transfer + fine) < fine-only.
      Plumbing lives in `startSim`/restart path.
- [x] **5. `exp/higher-ma`** — REJECTED at accuracy gate (−3.7% @0.18):
      regularised/TRT at u_lat 0.15+ with Ma² error quantified vs baseline.
      Precedent: RR-BGK at τ₀=0.52/0.56 diverged at 18 m/s and was reverted.
      Only resurrects if branches 1–3 + TRT stability margins prove it safe
      at 18–20 m/s; default mapping `PHYS_TO_LAT` stays untouched otherwise.
- [ ] **6. `exp/precursor-abl`** (defer; largest infra): periodic precursor
      box + saved snapshot reused as init/inflow planes. Conflicts with the
      current direction-aware inflow/periodic-lateral BCs (needs fringe/
      recycling); cache invalidation on any ABL param change. Revisit only
      after 1–4 are measured.
- [ ] **7. multi-level refinement — recommend NOT doing**: multi-block AMR
      with per-level dt is a kernel-architecture rewrite in our single-kernel
      WGSL design; accuracy/robustness risk dwarfs the payoff here. The cheap
      proxy is branch 4 (shorter/coarser spin-up, then extend).

## Branch 0 results — `exp/baseline-transient-harness` (D3Q27, Small farm, 3000 steps)
Harness: `/tmp/opencode/wgsltest/transient.html` (8 turbines, sampled disc power
ΣuDisc³, ρ RMS/mean, hub probe every 50 steps; settle = stays within 5% of
final-500-step mean power).
- TI=0: power settles at ~600 steps, refPower 4.398e-3. BUT mean ρ drifts
  +1.24% by step 3000 (ρRMS growth is mostly mean drift) — a slow mass
  imbalance at inflow/outflow, invisible in power. Tracked for branch 3.
- TI=0.08 (app default): settle ~700 steps, refPower 4.310e-3, mean ρ stable
  (~+0.1%), ρRMS decays 3.7e-3 → 2.2e-3.
- Harness probes (same page, init variants): wake-init TI=0 settle 600→100,
  TI=0.08 700→550, steady power within 0.02% both; early ρRMS +~40% (wake
  deficit field is not divergence-free). Curl-only init: no measurable change
  (700→700, ρRMS 3.69e-3→3.65e-3). Bernoulli ρ: clearly worse (early ρRMS
  1.41e-2 vs 3.69e-3 baseline, steady power −0.5%).
- Decisions: branch 2a (div-free init) REJECTED as standalone (no measured
  benefit); branch 2b (Bernoulli ρ) REJECTED (4× acoustic ringing). Branch 1
  (wake init) proceeds to repo implementation.

## Branch 3 results — `exp/bulk-viscosity` (MERGED)
- τ− override (Λ decoupling): NO effect on acoustic pulse (R .554→.551) —
  in TRT the trace/bulk mode is even-parity, relaxed by ω⁺; τ− controls
  odd/ghost modes only. Rejected as designed; replaced by MRT-style bulk
  replacement: extra term ±(ω⁺−ω_b)·f_bulk(neq) with Hermite trace
  projection `1.5·w_q·(|c_q|²−1)·trΠ` (mass/momentum conserving).
  Additive form (+ω_b on top) is unstable (ω⁺+0.6>2 → R=1.46, 0.9 diverges);
  replacement form ω_b=0.7 stable: pulse R .554→.510 alone, TG KE ratio
  identical (0.9836 @N48 D3Q27, 0.9827 D3Q19), farm steady power −0.02%,
  early ρRMS −8% (TI=0.08). Adopted as default `bulkOmega=0.7` (both solvers).
- Sponge gain sweep: 0.06 marginally better pulse (R .530) but shifts farm
  power +0.8% (last turbine row sits at sponge edge) — rejected, kept 0.03;
  0.12/0.2 self-reflect (R .67/.70).
- BUG FOUND + FIXED (pre-existing on main): global density level drifts
  linearly, unsaturated (+1.24% @3000, +4.15% @10000 steps, TI=0 and TI=0.08)
  because inflowPop extrapolated interior ρ (free integrator mode).
  Fix: inflow equilibrium anchored at ρ=1 (proj term unchanged, massless).
  Result: mean ρ = 1.0002 @6000 steps; pulse R improves further to .359
  (with ω_b=0.7; inlet absorbs instead of re-radiating); TI=0 steady power
  −1.9% vs drifting baseline (baseline power itself crept +1.3%/10k steps —
  anchored value is the well-defined incompressible limit).
- New SolverParams: bulkOmega (default 0.7), spongeDown/spongeTop (defaults
  = previous constants). Metrics binding unchanged (72-byte view).

## Branch 4 results — `exp/grid-sequencing-exp` (REJECTED, harness only)
Coarse (64×48×24, R=3) 800 steps → trilinear macro transfer → fine equilibrium
refill (`seq.html`): fine settle 550 steps, total 650 equiv. fine steps vs
550 fine-only with wake-init — no win. Equilibrium refill discards
non-equilibrium/TI structure and the coarse wake deficit is too shallow
(power starts 3.6e-3, overshoots 4.59e-3 @400). With smart-init already
cutting TI=0 settle to ~100 steps, sequencing cannot pay for its transfer.
Full-f interpolation would cost more plumbing for the same physics limit.
No repo code merged.

## Branch 5 results — `exp/higher-ma-probe` (REJECTED at accuracy gate)
Current solvers (TRT + bulk fix) are stable at u_lat 0.15/0.18/0.20 (TI=0.08,
3000 steps, no NaN) — good robustness news at/above the 20 m/s UI max.
But normalised power P/U³ drifts −0.5% (0.15), −3.7% (0.18), −6.3% (0.20)
vs the 0.10 baseline (D3Q19 similar): compressibility error exceeds the
~2% accuracy gate well before any step-count saving matters, and changing
PHYS_TO_LAT would invalidate every calibration in docs/VALIDATION.md.
No remapping merged. (Precursor ABL branch 6 remains deferred per plan —
largest infra, conflicts with direction-aware BCs; multi-level AMR branch 7
remains rejected — kernel rewrite risk. Both recorded, no branches created.)

## Review — branch experiment programme (2026-12-15)
Merged to main: smart wake-deficit init (settle 600→100 steps TI=0, steady
power within 0.02%), MRT bulk-mode replacement ω_b=0.7 (pulse reflection
.554→.359 combined with inlet anchor, TG decay identical), and the
fixed-density inflow anchor fixing a pre-existing linear density drift
(+4.15%/10k steps → mean ρ=1.0002 @6000). Rejected with data: div-free init
(no effect), Bernoulli ρ init (4× ringing), τ− decoupling (bulk mode is
even-parity in TRT), stronger sponge (+0.8% power shift, self-reflection),
grid sequencing (no win over wake-init), higher-Ma remapping (−3.7% @0.18).
Deferred: precursor ABL; rejected outright: multi-level AMR (rewrite risk).
All gates per branch: 43 unit tests, tsc, eslint, build, shader sync,
TG/disc/pulse/transient harness spot-checks on the real GPU.
