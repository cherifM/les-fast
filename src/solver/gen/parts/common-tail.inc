fn cellIndex(x: u32, y: u32, z: u32) -> u32 {
  return z * u32(params.nx) * u32(params.ny) + y * u32(params.nx) + x;
}
fn fIdx(cell: u32, q: u32) -> u32 { return cell * Q + q; }

// ── BGK equilibrium (same formula, different weights) ─────────
fn equilibrium(q: u32, rho: f32, u: vec3<f32>) -> f32 {
  let cv = vec3<f32>(f32(cxi(q)), f32(cyi(q)), f32(czi(q)));
  let cu = dot(cv, u);
  let uu = dot(u, u);
  return weight(q) * rho * (1.0 + 3.0*cu + 4.5*cu*cu - 1.5*uu);
}

// ── Wind helpers ─────────────────────────────────────────────
fn windVector() -> vec3<f32> {
  let a = radians(params.windDirectionDeg);
  return vec3<f32>(-sin(a), -cos(a), 0.0);
}
// Monin-Obukhov ψm (integrated Businger-Dyer φm); mirrors psiM() in lbmD3Q19.ts
fn psiM(zeta: f32) -> f32 {
  if (zeta > 0.0) { return -5.0 * zeta; }                 // stable: φm = 1+5ζ
  let x = pow(max(1.0 - 16.0 * zeta, 0.0), 0.25);         // unstable
  return 2.0*log((1.0+x)*0.5) + log((1.0+x*x)*0.5) - 2.0*atan(x) + 1.5707963;
}
fn inflowSpeed(iz: u32) -> f32 {
  let z0   = max(params.roughness, 0.1);          // roughness length in lattice cells
  let z    = max(f32(iz) * params.dx, z0 * 1.01); // avoid log(0)
  var zRef = params.hubHeight * params.dx;        // reference = hub height
  if (zRef < z0 * 1.01) { zRef = params.nz * 0.5 * params.dx; }
  var psiZ = 0.0; var psiRef = 0.0;
  if (abs(params.stabilityL) >= 0.5) {            // stability correction to the mean profile
    psiZ   = psiM(z / params.stabilityL);
    psiRef = psiM(zRef / params.stabilityL);
  }
  let num = log(z / z0) - psiZ;
  let den = max(log(zRef / z0) - psiRef, 0.001);
  return params.windSpeed * num / den;
}

// Turbulence-intensity stability multiplier: 1/φm (Businger-Dyer φm is
// 1+5ζ stable / (1-16ζ)^-1/4 unstable; we apply its reciprocal to TI).
fn stabilityFactor(iz: f32) -> f32 {
  let L = params.stabilityL;
  if (abs(L) < 0.5) { return 1.0; }   // effectively neutral
  let zeta = iz * params.dx / L;
  if (L > 0.0) {
    // Stable: suppress turbulence — 1/phi_m = 1/(1+5z)
    return max(1.0 / (1.0 + 5.0 * max(zeta, 0.0)), 0.1);
  } else {
    // Unstable: enhance turbulence — 1/phi_m = (1-16z)^(-1/4)
    return min(pow(max(1.0 - 16.0 * zeta, 0.01), -0.25), 3.0);
  }
}

// ── Multi-scale correlated turbulence ─────────────────────────
fn turbFluc(iy: f32, iz: f32, t: f32) -> vec3<f32> {
  let ti = params.turbulenceIntensity;
  let U0 = params.windSpeed;
  if (ti < 0.001) { return vec3<f32>(0.0); }
  let wd   = clamp(iz / 6.0, 0.0, 1.0);
  let damp = wd * (2.0 - wd);
  let ft   = U0 * t;

  // Divergence-free fluctuations: u = curl(A) for a vector potential
  // A(y,z,t) built from 3 sine octaves (analytic derivatives below).
  // A depends only on (y,z,t), so u = (dAz/dy - dAy/dz, dAx/dz, -dAx/dy)
  // and div(u) = d2Ax/dydz - d2Ax/dzdy = 0 identically.
  // Octave wavevectors (ky,kz): (0.098,0.049), (0.196,0.130), (0.524,0.262);
  // amplitudes (0.50, 0.25, 0.12, 0.06, 0.03). RMS(u) ~= 0.0815 before scaling.
  let c1x = cos(0.098*iy + 0.049*iz + 0.004*ft + 1.11);
  let c2x = cos(0.196*iy + 0.130*iz + 0.013*ft + 2.37);
  let c3x = cos(0.524*iy + 0.262*iz + 0.034*ft + 3.72);
  let c4x = cos(0.900*iy + 0.450*iz + 0.060*ft + 0.70);
  let c5x = cos(1.600*iy + 0.800*iz + 0.110*ft + 2.90);
  let c1y = cos(0.098*iy + 0.049*iz + 0.005*ft + 4.21);
  let c2y = cos(0.196*iy + 0.130*iz + 0.011*ft + 1.53);
  let c3y = cos(0.524*iy + 0.262*iz + 0.031*ft + 5.15);
  let c4y = cos(0.900*iy + 0.450*iz + 0.055*ft + 3.30);
  let c5y = cos(1.600*iy + 0.800*iz + 0.105*ft + 5.90);
  let c1z = cos(0.098*iy + 0.049*iz + 0.006*ft + 2.87);
  let c2z = cos(0.196*iy + 0.130*iz + 0.016*ft + 3.14);
  let c3z = cos(0.524*iy + 0.262*iz + 0.025*ft + 4.71);
  let c4z = cos(0.900*iy + 0.450*iz + 0.065*ft + 1.90);
  let c5z = cos(1.600*iy + 0.800*iz + 0.115*ft + 4.40);

  // dAx/dy, dAx/dz (only Ax derivatives needed for v,w)
  let daxdy = -(0.098*0.50*c1x + 0.196*0.25*c2x + 0.524*0.12*c3x + 0.900*0.06*c4x + 1.600*0.03*c5x);
  let daxdz = -(0.049*0.50*c1x + 0.130*0.25*c2x + 0.262*0.12*c3x + 0.450*0.06*c4x + 0.800*0.03*c5x);
  // u = dAz/dy - dAy/dz
  let u = -(0.098*0.50*c1z + 0.196*0.25*c2z + 0.524*0.12*c3z + 0.900*0.06*c4z + 1.600*0.03*c5z)
          + (0.049*0.50*c1y + 0.130*0.25*c2y + 0.262*0.12*c3y + 0.450*0.06*c4y + 0.800*0.03*c5y);
  let v = daxdz;
  let w = -daxdy;

  let stabMod = stabilityFactor(iz);
  return (ti * U0 * damp * stabMod / 0.0815) * vec3<f32>(u, v, w);   // 0.0815 = RMS(u) Monte-Carlo'd
}

// ── Actuator Line Method (ALM) — rotating 3-blade rotor ───────
// Replaces simple actuator disc with physically realistic tip vortex generation.
// 3 blades × 8 radial segments = 24 Gaussian force points per turbine.
// Includes: Prandtl tip-loss, wake rotation (tangential force), TSR = 6.
fn actuatorForce(pos: vec3<f32>, u: vec3<f32>) -> vec3<f32> {
  let wdir  = windVector();
  var force = vec3<f32>(0.0);
  let nt    = u32(params.turbineCount);

  for (var i = 0u; i < nt; i = i + 1u) {
    let tb     = turbines[i];
    let centre = vec3<f32>(tb.x, tb.y, tb.hubHeight);
    let yawTotal = radians(tb.yawDeg + params.yawOffset);
    let discNorm = normalize(vec3<f32>(
      wdir.x*cos(yawTotal) - wdir.y*sin(yawTotal),
      wdir.x*sin(yawTotal) + wdir.y*cos(yawTotal), 0.0));

    // Pre-cull: skip cells far from disc hub
    let dist2hub = length(pos - centre);
    if (dist2hub > tb.radius * 2.5) { continue; }

    // Disc-plane basis: tangent1 horizontal, tangent2 vertical (z)
    let tangent1 = normalize(vec3<f32>(-discNorm.y, discNorm.x, 0.0));
    let tangent2 = vec3<f32>(0.0, 0.0, 1.0);

    // Rotor angular velocity: TSR = Ω R / U0 = 6
    let omega  = 6.0 * params.windSpeed / max(tb.radius * params.dx, 0.001);
    let theta0 = omega * params.time;

    let cosYaw  = cos(yawTotal);
    // Ct' correction (Shapiro et al.): ALM samples disc velocity, so use
    // Ct' = Ct/(1-a)^2 with induction a from momentum theory.
    let aInd    = 0.5 * (1.0 - sqrt(max(1.0 - tb.ct, 0.0)));
    let ctPrime = tb.ct / max((1.0 - aInd) * (1.0 - aInd), 0.01);
    let ctEff   = ctPrime * cosYaw * cosYaw;
    let sigA    = 1.5;    // axial Gaussian width (cells)
    let sigEps  = 0.75;   // spanwise Gaussian width per segment (cells)

    for (var b = 0u; b < 3u; b = b + 1u) {
      let angle = theta0 + f32(b) * 2.0944;  // 2π/3 = 2.0944 rad

      for (var k = 0u; k < 8u; k = k + 1u) {
        let frac  = (f32(k) + 0.5) / 8.0;     // 0.0625 → 0.9375
        let rSeg  = frac * tb.radius;

        // Blade segment world position
        let bPt = centre
          + rSeg * (cos(angle) * tangent1 + sin(angle) * tangent2);

        // Cell ↔ segment geometry
        let rel   = pos - bPt;
        let axial = dot(rel, discNorm);
        let rPerp = length(rel - axial * discNorm);  // distance from segment in disc plane

        let q2 = (axial*axial) / (2.0*sigA*sigA) + (rPerp*rPerp) / (2.0*sigEps*sigEps);
        if (q2 > 7.0) { continue; }   // exp(-7) < 0.001: same cutoff, one exp
        let kernel = exp(-q2);

        // Prandtl tip-loss factor: reduces force near blade tip
        let F   = 3.0 * (1.0 - frac) / max(2.0 * frac * frac, 0.001);
        let tipLoss = (2.0 / 3.14159) * acos(clamp(exp(-F), 0.0, 1.0));

        let uDisc = dot(u, discNorm);
        // Normalised actuator-line force: total thrust = ½·Ct·A·u² with the
        // annulus weight (2·r·Δr/R²)/3 per blade segment, spread over cells by
        // the unit-integral Gaussian (2π)^1.5·σA·σE². Integrated thrust now
        // scales ∝ R² and matches the metrics thrust definition.
        let drSeg  = tb.radius / 8.0;
        let segW   = tipLoss * (2.0 * rSeg * drSeg / max(tb.radius * tb.radius, 0.001)) / 3.0;
        let area   = 3.14159 * tb.radius * tb.radius;
        let fSeg   = 0.5 * ctEff * area * max(uDisc, 0.0) * uDisc * segW;
        let gaussN = 15.7496 * sigA * sigEps * sigEps;   // (2π)^1.5 σA σE²
        let fAxial = -params.wakeStrength * fSeg * kernel / gaussN;

        // Tangential (torque) force: adds wake rotation for helical tip vortices.
        // No normalize(): tangent1⊥tangent2 (both unit) ⇒ bladeRadDir is unit,
        // and cross of two perpendicular unit vectors is already unit.
        let bladeRadDir = cos(angle)*tangent1 + sin(angle)*tangent2;
        let tangDir     = cross(discNorm, bladeRadDir);
        let fTang       = fAxial * 0.08 * (rSeg / max(tb.radius, 1.0));

        force += fAxial * discNorm + fTang * tangDir;
      }
    }
  }
  return force;
}

// One population streamed into cell (gx,gy,gz) this step — the single
// implementation of the direction-aware pull BCs, shared by the main loop
// and by strain estimation. (gx,gy,gz) must be an in-domain cell.
fn streamedPop(q: u32, gx: i32, gy: i32, gz: i32, wv: vec3<f32>) -> f32 {
  let nx = i32(params.nx); let ny = i32(params.ny); let nz = i32(params.nz);
  let sx = gx - cxi(q);
  let sy = gy - cyi(q);
  let sz = gz - czi(q);
  let flowX = abs(wv.x) >= abs(wv.y);   // wv hoisted by caller (no per-pop sin/cos)
  let izC = u32(clamp(gz, 0, nz - 1));

  if (sz < 0) {
    // Ground (z=0): free-slip specular; surface stress via wall model in extraForces
    return fIn[fIdx(cellIndex(u32(gx), u32(gy), u32(gz)), zMirror(q))];
  } else if (sz >= nz) {
    // Sky (z=NZ): free-slip specular reflection
    let cx = u32(clamp(sx, 0, nx - 1));
    let cy = u32(clamp(sy, 0, ny - 1));
    return fIn[fIdx(cellIndex(cx, cy, u32(nz) - 1u), zMirror(q))];
  } else if (flowX) {
    // sz guaranteed in [0, nz) here — safe for periodic wraps
    if (sx < 0) {
      if (wv.x > 0.0) {
        let uInf = inflowSpeed(izC) * wv + turbFluc(f32(gy), f32(gz), params.time);
        return inflowPop(q, cellIndex(0u, u32(gy), u32(gz)), uInf);
      }
      return fIn[fIdx(cellIndex(u32(nx) - 1u, u32(gy), u32(sz)), q)];   // outflow
    } else if (sx >= nx) {
      if (wv.x > 0.0) {
        return fIn[fIdx(cellIndex(u32(nx) - 1u, u32(gy), u32(sz)), q)]; // outflow
      }
      let uInf = inflowSpeed(izC) * wv + turbFluc(f32(gy), f32(gz), params.time);
      return inflowPop(q, cellIndex(u32(nx) - 1u, u32(gy), u32(gz)), uInf);
    } else if (sy < 0) {
      return fIn[fIdx(cellIndex(u32(sx), u32(ny) - 1u, u32(sz)), q)];    // periodic
    } else if (sy >= ny) {
      return fIn[fIdx(cellIndex(u32(sx), 0u, u32(sz)), q)];              // periodic
    }
    return fIn[fIdx(cellIndex(u32(sx), u32(sy), u32(sz)), q)];
  } else {
    // Flow along ±y: y faces inflow/outflow, x faces periodic
    if (sy < 0) {
      if (wv.y > 0.0) {
        let uInf = inflowSpeed(izC) * wv + turbFluc(f32(gx), f32(gz), params.time);
        return inflowPop(q, cellIndex(u32(gx), 0u, u32(gz)), uInf);
      }
      return fIn[fIdx(cellIndex(u32(sx), u32(ny) - 1u, u32(sz)), q)];
    } else if (sy >= ny) {
      if (wv.y > 0.0) {
        return fIn[fIdx(cellIndex(u32(sx), u32(ny) - 1u, u32(sz)), q)];
      }
      let uInf = inflowSpeed(izC) * wv + turbFluc(f32(gx), f32(gz), params.time);
      return inflowPop(q, cellIndex(u32(gx), u32(ny) - 1u, u32(gz)), uInf);
    } else if (sx < 0) {
      return fIn[fIdx(cellIndex(u32(nx) - 1u, u32(sy), u32(sz)), q)];    // periodic
    } else if (sx >= nx) {
      return fIn[fIdx(cellIndex(0u, u32(sy), u32(sz)), q)];              // periodic
    }
    return fIn[fIdx(cellIndex(u32(sx), u32(sy), u32(sz)), q)];
  }
}

// ── Smagorinsky τ from non-equilibrium moments (Hou et al. 1996) ──
// Strain is obtained locally from the streamed populations' second
// non-equilibrium moment Π (no neighbour reads, no one-step lag):
//   S = -Π/(2·rho·cs²·τ),  τ = τ0 + 3(CsΔ)²|S|  ⇒  τ² − τ0·τ − 3(CsΔ)²A = 0
// with A = τ·|S| = sqrt(2·Π:Π)/(2·rho·cs²). Solved in closed form below.
fn tauFromPi2(pi2: f32, rho: f32) -> f32 {
  let cs2 = 1.0 / 3.0;
  let A = sqrt(max(2.0 * pi2, 0.0)) / (2.0 * max(rho, 0.001) * cs2);
  let cs = params.smagorinskyCs;
  let tau0 = 0.60;   // stability-verified floor (see smagorinskyTau note)
  let disc = sqrt(tau0 * tau0 + 12.0 * cs * cs * params.dx * params.dx * A);
  return 0.5 * (tau0 + disc);
}

// ── Guo forcing source (dt=1) ───────────────────────────────────
// G_i = w_i·[(c_i-u)/cs² + (c_i·u)c_i/cs⁴]·F, cs²=1/3. Added to the collision
// as (1-ω/2)·G (per TRT mode), which delivers exactly F of momentum per step
// when the equilibrium is evaluated at the half-force velocity u+F/(2ρ).
fn guoSource(q: u32, u: vec3<f32>, F: vec3<f32>) -> f32 {
  let ci = vec3<f32>(f32(cxi(q)), f32(cyi(q)), f32(czi(q)));
  return weight(q) * (3.0 * dot(ci - u, F) + 9.0 * dot(ci, u) * dot(ci, F));
}

// Inflow population: equilibrium at the target velocity plus the
// *regularized* non-equilibrium part extrapolated from the first interior
// cell (Hermite projection onto the stress modes only — Latt et al.
// regularized inlet; drops ghost/higher-order modes vs plain extrapolation).
fn inflowPop(q: u32, interiorCell: u32, uInf: vec3<f32>) -> f32 {
  var rhoI = 0.0; var uI = vec3<f32>(0.0);
  for (var qq = 0u; qq < Q; qq++) {
    let fq = fIn[fIdx(interiorCell, qq)];
    rhoI += fq;
    uI += fq * vec3<f32>(f32(cxi(qq)), f32(cyi(qq)), f32(czi(qq)));
  }
  rhoI = max(rhoI, 0.001);
  uI = uI / rhoI;

  // Second non-equilibrium moment Pi (full, from interior cell)
  var pxx = 0.0; var pyy = 0.0; var pzz = 0.0;
  var pxy = 0.0; var pxz = 0.0; var pyz = 0.0;
  for (var qq = 0u; qq < Q; qq++) {
    let fnEq = fIn[fIdx(interiorCell, qq)] - equilibrium(qq, rhoI, uI);
    let cv = vec3<f32>(f32(cxi(qq)), f32(cyi(qq)), f32(czi(qq)));
    pxx += fnEq * cv.x * cv.x;
    pyy += fnEq * cv.y * cv.y;
    pzz += fnEq * cv.z * cv.z;
    pxy += fnEq * cv.x * cv.y;
    pxz += fnEq * cv.x * cv.z;
    pyz += fnEq * cv.y * cv.z;
  }

  let ci = vec3<f32>(f32(cxi(q)), f32(cyi(q)), f32(czi(q)));
  let cs2 = 1.0 / 3.0;
  let contract = (ci.x * ci.x - cs2) * pxx + (ci.y * ci.y - cs2) * pyy + (ci.z * ci.z - cs2) * pzz
               + 2.0 * (ci.x * ci.y * pxy + ci.x * ci.z * pxz + ci.y * ci.z * pyz);
  // 1/(2 cs^4) = 4.5 for cs^2 = 1/3; projection has zero mass/momentum.
  let proj = weight(q) * 4.5 * contract;
  // Density level anchored at rho=1 (not extrapolated rhoI): with rhoI the
  // global density level is a free integrator mode and drifts linearly
  // (+4%/10k steps measured) whenever inflow/outflow mass fluxes differ by
  // a fixed fraction. Fixed inlet density bounds the level (flux imbalance
  // then equilibrates); proj above is massless so conservation is intact.
  return equilibrium(q, 1.0, uInf) + proj;
}

// ── Extra body forces: geostrophic + wall stress + sponge ───────
// F = geoForce·ŵ (pressure gradient along mean wind)
//   + wall stress on the bottom two layers (Moeng-style log-law u* from the
//     local horizontal velocity, fixed z0 from params.roughness)
//   + Rayleigh-style relaxation toward the inflow profile in a top damping
//     layer and a downstream sponge (damps top/outlet reflections).
fn extraForces(gid: vec3<u32>, u: vec3<f32>) -> vec3<f32> {
  var F = vec3<f32>(0.0);
  let wv = windVector();
  F += wv * params.geoForce;

  if (gid.z <= 1u) {
    let zh = max(f32(gid.z) + 0.5, 1.5) * params.dx;
    let uh = vec2<f32>(u.x, u.y);
    let sp = length(uh);
    if (sp > 1e-8) {
      var psi = 0.0;
      if (abs(params.stabilityL) >= 0.5) { psi = psiM(zh / params.stabilityL); }
      let denom = max(log(zh / max(params.roughness, 0.1)) - psi, 0.05);
      let ustar = 0.4 * sp / denom;
      let tauW = ustar * ustar;
      F += vec3<f32>(-uh.x / sp, -uh.y / sp, 0.0) * (tauW * 0.5);
    }
  }

  // Tower drag: cylinder drag on cells within ~1.5 cells of a tower axis
  // below hub height (0.5·Cd·D·|u|·u per unit volume, Cd≈1, D≈2 cells).
  {
    let nt = u32(params.turbineCount);
    for (var i = 0u; i < nt; i = i + 1u) {
      let tb = turbines[i];
      if (f32(gid.z) >= tb.hubHeight) { continue; }
      let dx = f32(gid.x) - tb.x;
      let dy = f32(gid.y) - tb.y;
      if (dx * dx + dy * dy > 2.25) { continue; }
      let uh = vec2<f32>(u.x, u.y);
      let sp = length(uh);
      if (sp > 1e-8) {
        F += vec3<f32>(-uh.x / sp, -uh.y / sp, 0.0) * (sp * sp);
      }
    }
  }

  let uTarget = inflowSpeed(gid.z) * wv;
  let nzF = params.nz;
  let topStart = nzF * 0.8;
  if (f32(gid.z) > topStart) {
    let sf = (f32(gid.z) - topStart) / max(nzF - topStart, 1.0);
    F += (-params.spongeTop * sf * sf) * (u - uTarget);
  }
  let proj = f32(gid.x) * wv.x + f32(gid.y) * wv.y;
  let L = params.nx * abs(wv.x) + params.ny * abs(wv.y);
  let start = L * 0.85;
  if (proj > start) {
    let sf = (proj - start) / max(L - start, 1.0);
    F += (-params.spongeDown * sf * sf) * (u - uTarget);
  }
  return F;
}
