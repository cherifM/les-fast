I have some points below are "check that this is really what the shader does". The plan has three parts: a way to prove correctness, physics problems I'd fix first, and solver upgrades.

## 1. How to know it is correct: a verification ladder

Build this before adding features. Every new method should arrive with its own test.

**A. Kernel-level checks (cheap, automatic)**
- Write a float64 CPU reference of the D3Q27/D3Q19 kernels. Compare GPU f32 against it for a few hundred steps on a small box, and report the max relative error.
- Check that the equilibrium moments are exact, the weights are isotropic, and Λ = (τ⁺−½)(τ⁻−½) = 3/16 holds per cell.
- Check mass and momentum conservation in a periodic box.
- Run these tests in headless Chromium with WebGPU enabled (Playwright) or with Dawn in Node, so they run in CI.

**B. Canonical benchmarks, in this order**

| Test | What it proves | Reference |
|---|---|---|
| Taylor-Green vortex (low Re) | 2nd-order convergence, viscosity | analytic |
| Couette / Poiseuille | wall position of the bounce-back | analytic |
| Taylor-Green Re=1600 | SGS dissipation behaviour | Brachet 1983 spectral DNS |
| Acoustic pulse and convected vortex through the outlet | reflection coefficient of your BCs | analytic / DNS |
| Channel flow with a wall model (Re_τ 550–5200) | the WLES implementation | Moser-Kim-Mansour, Lee-Moser DNS |
| Neutral ABL precursor | log-law, u*, TI(z), spectra | Monin-Obukhov theory, Kaimal/Mann |
| Single actuator disc | thrust and induction vs momentum theory | a = C_T/4 for small a |
| Single-turbine wake | deficit, added turbulence | wind-tunnel data (Chamorro & Porté-Agel), published LES |
| Small farm (Horns Rev / Lillgrund) | farm efficiency | published LES/SCADA |

USe FLORIS as the sanity layer. LES should not agree with Bastankhah or Jensen exactly, but it should land in a plausible envelope.

**C. Numerical hygiene**
- Run grid convergence at 3 resolutions, and check domain size and blockage independence.
- Check statistical stationarity and use enough averaging time (at least 10–20 flow-throughs).
- Add a live diagnostics overlay: max Mach (keep u_lat below about 0.1), min τ, negative-population count, total mass drift, kinetic energy, and NaN detection.
- Add a guard that switches on regularisation or limiting when the Mach number or τ crosses a threshold.

## 2. Physics issues to fix first

These are likely to matter more than adding new collision operators.

1. **Wall model (WLES).** A full bounce-back at z=0 is a no-slip wall, but your ABL is rough-wall log-law. At practical resolutions that does not give the right surface stress. The standard fix:
   - Use free-slip (specular) at the bottom.
   - Sample the velocity at the 1st or 2nd cell height and solve the log law for u* with z₀, plus the stability correction.
   - Apply τ_w = ρu*² as a body force or modified bounce-back, aligned with the local horizontal velocity (Moeng 1984; Malaspinas & Sagaut 2014 for LBM).
   - For offshore, use a Charnock z₀ = α u*²/g (α ≈ 0.011–0.018), with an optional wave-age model.

2. **ABL driving.** With a fixed inflow plus Coriolis, you get inertial oscillations, not a true Ekman spiral. You need geostrophic pressure-gradient forcing, and ideally a PI controller that holds hub-height speed. Precursor-run it periodically to a statistically steady ABL, then use that as the inflow.

3. **Inflow turbulence.** Three sinusoidal octaves are not divergence-free and lack correct spectra and coherence. Options, in increasing quality:
   - Mann box (the wind-energy standard, IEC-compatible).
   - Synthetic eddy method or a divergence-free Fourier method.
   - A real precursor simulation with recycling or mapped planes. This is the best option.

4. **Stratification.** Monin-Obukhov is a surface-layer profile law, not a body force. Scaling ν_SGS by a stability function is a hack. The physically sound route is a second distribution (D3Q7 or D3Q19 for temperature) with a Boussinesq buoyancy force and an SGS heat flux (Pr_t ≈ 1/3). Also check your φ_m: the Businger-Dyer stable form is φ_m = 1+5ζ, and the README has the inverse. That is fine if it is used as a viscosity multiplier, but it is mislabelled as φ_m.

5. **Actuator line.** What you describe (thrust normalised to ½·Ct·A·u², hardcoded 0.08·r/R tangential force) is an actuator disc distributed over blade lines. For a real ALM:
   - Use blade-element forces with airfoil polars (NREL 5MW or IEA 15MW) and local relative velocity.
   - Choose ε ≥ 2Δx, and ε_opt ≈ 0.25·chord (Martínez-Tossas & Meneveau 2019).
   - Aim for R/Δx ≥ 20–30. If you stay with Ct, use the Ct' = Ct/(1−a)² formulation (Shapiro et al. 2018), because you sample the disc velocity, not the freestream.
   - Add tower and nacelle drag via immersed boundary.

6. **Wind direction handling.** Periodic lateral faces with oblique inflow make wakes wrap around the domain. Rotating the turbine layout into the grid, instead of rotating the wind, is physically cleaner and makes the direction sweep correct.

7. **Top and outlet.** Free-slip on top reflects gravity and inertia waves, and a zero-gradient outlet reflects acoustics. See the boundary conditions below.

## 3. State-of-the-art LBM upgrades

**Collision operators (D3Q27)**
- Cumulant LBM (Geier et al. 2015) is the strongest for high-Re LES and is what the Braunschweig GPU wind/urban work uses (Lenz et al. 2019).
- Recursive-regularised LBM (Malaspinas 2015) is a cheaper, very stable alternative, and a good first step on GPU.
- Entropic or KBC (Karlin-Bösch-Chikatamarla) is also an option.
- TRT with τ ≥ 0.6 is a safe baseline. Your note that lower τ diverged suggests the solver is stability-limited, which is the usual argument for moving to cumulant or regularised.

**SGS models**
- Replace constant-Cs Smagorinsky with WALE or Vreman. These vanish in pure shear and near walls.
- Better for the ABL is Lagrangian scale-dependent dynamic (Bou-Zeid et al. 2005).
- In LBM, compute strain from the non-equilibrium moments (Hou et al. 1996), which is local and GPU-friendly.

**Boundary conditions**
- Outlet: combine a convective (Orlanski/Sommerfeld) condition with a sponge layer. The sponge ramps τ upward (Xu & Sagaut 2013) and adds a Rayleigh-style relaxation toward the target state. It is the most robust option on GPU. Characteristic NSCBC for LBM (Izquierdo & Fueyo 2008) is the more rigorous alternative.
- Top: use a Rayleigh/Klemp-Lilly damping layer, not a bare free-slip.
- Inlet: use a regularised velocity inlet (Latt et al.) instead of plain non-equilibrium extrapolation.
- Test all of them with the acoustic-pulse and vortex-through-outlet tests above.

**Performance**
- Measure MLUPS first and compare it with the memory-bandwidth roofline (D3Q19 f32 ≈ 152 B/cell/step). Then compare with FluidX3D numbers.
- Use in-place streaming (AA-pattern or esoteric twist) to halve memory.
- Store shifted populations (f − w) to improve f32 accuracy.
- Consider FP16 storage with FP32 arithmetic.
- Make the ALM force spreading a gather, not atomics.
- For farm scale, add multi-level grid refinement around rotors and wakes. This is a later phase.

## Suggested order

1. Test harness, CPU reference, diagnostics, and a MLUPS benchmark.
2. Wall model with free-slip bottom, plus geostrophic forcing and a precursor ABL with Mann or recycled inflow.
3. Convective outlet, sponge layers, and the BC acoustic tests.
4. Recursive-regularised or cumulant collision, plus WALE or dynamic SGS.
5. Real ALM, plus layout rotation instead of wind rotation.
6. Thermal stratification, then grid refinement.

