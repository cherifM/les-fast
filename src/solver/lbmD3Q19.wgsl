// ============================================================
//  D3Q19 Lattice-Boltzmann · Smagorinsky LES · Actuator-Disc
//  WebGPU compute shader – full LES quality rewrite
// ============================================================

struct Params {
  nx: f32, ny: f32, nz: f32, dx: f32,
  dt: f32, windSpeed: f32, windDirectionDeg: f32, turbulenceIntensity: f32,
  smagorinskyCs: f32, wakeStrength: f32, turbineCount: f32, time: f32,
  yawOffset: f32,
  coriolisF:  f32,   // Coriolis parameter f=2Ω sin(lat) in lattice units
  roughness:  f32,   // roughness length z0 in lattice cells
  stabilityL: f32,   // Monin-Obukhov length: >0 stable, <0 unstable, 0 neutral
  hubHeight:  f32,   // hub/reference height in cells for the log-law profile
};

struct Turbine {
  x: f32, y: f32, z: f32, radius: f32,
  hubHeight: f32, ct: f32, yawDeg: f32, pad0: f32,
};

@group(0) @binding(0) var<storage, read>       fIn:        array<f32>;
@group(0) @binding(1) var<storage, read_write> fOut:       array<f32>;
@group(0) @binding(2) var<storage, read_write> fluidMacro: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read>       turbines:   array<Turbine>;
@group(0) @binding(4) var<uniform>             params:     Params;

const Q: u32 = 19u;

fn cxi(q: u32) -> i32 { var t = array<i32,19>(0,1,-1,0,0,0,0,1,-1,1,-1,1,-1,1,-1,0,0,0,0); return t[q]; }
fn cyi(q: u32) -> i32 { var t = array<i32,19>(0,0,0,1,-1,0,0,1,-1,-1,1,0,0,0,0,1,-1,1,-1); return t[q]; }
fn czi(q: u32) -> i32 { var t = array<i32,19>(0,0,0,0,0,1,-1,0,0,0,0,1,-1,-1,1,1,-1,-1,1); return t[q]; }
fn weight(q: u32) -> f32 {
  if (q == 0u) { return 1.0/3.0; }
  if (q <= 6u) { return 1.0/18.0; }
  return 1.0/36.0;
}
fn oppositeDir(q: u32) -> u32 {
  var o = array<u32,19>(0u,2u,1u,4u,3u,6u,5u,8u,7u,10u,9u,12u,11u,14u,13u,16u,15u,18u,17u);
  return o[q];
}
// z-specular: flip cz, keep cx,cy  (verified against D3Q19 velocity table)
fn zMirror(q: u32) -> u32 {
  var m = array<u32,19>(0u,1u,2u,3u,4u,6u,5u,7u,8u,9u,10u,13u,14u,11u,12u,17u,18u,15u,16u);
  return m[q];
}

fn cellIndex(x: u32, y: u32, z: u32) -> u32 {
  return z * u32(params.nx) * u32(params.ny) + y * u32(params.nx) + x;
}
fn fIdx(cell: u32, q: u32) -> u32 { return cell * Q + q; }

// ── BGK equilibrium ──────────────────────────────────────────
fn equilibrium(q: u32, rho: f32, u: vec3<f32>) -> f32 {
  let cv = vec3<f32>(f32(cxi(q)), f32(cyi(q)), f32(czi(q)));
  let cu = dot(cv, u);
  let uu = dot(u, u);
  return weight(q) * rho * (1.0 + 3.0*cu + 4.5*cu*cu - 1.5*uu);
}

// ── Wind helpers ─────────────────────────────────────────────
fn windVector() -> vec3<f32> {
  // FROM direction → negate: wind FROM 270° flows EAST (+x)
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
  let z0   = max(params.roughness, 0.1);
  let z    = max(f32(iz) * params.dx, z0 * 1.01);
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

fn stabilityFactor(iz: f32) -> f32 {
  let L = params.stabilityL;
  if (abs(L) < 0.5) { return 1.0; }
  let zeta = iz * params.dx / L;
  if (L > 0.0) {
    return max(1.0 / (1.0 + 5.0 * max(zeta, 0.0)), 0.1);
  } else {
    return min(pow(max(1.0 - 16.0 * zeta, 0.01), -0.25), 3.0);
  }
}

// ── Multi-scale correlated turbulence (replaces uncorrelated noise) ──────────
//
//  3 octaves of sinusoidal waves with Kolmogorov-inspired amplitude scaling.
//  Taylor's frozen turbulence: features advect at mean wind speed U0.
//  Wall-damping near the ground.
fn turbFluc(iy: f32, iz: f32, t: f32) -> vec3<f32> {
  let ti = params.turbulenceIntensity;
  let U0 = params.windSpeed;
  if (ti < 0.001) { return vec3<f32>(0.0); }

  // Ground damping: ramp from 0 at z=0 to 1 above z=6 cells
  let wd   = clamp(iz / 6.0, 0.0, 1.0);
  let damp = wd * (2.0 - wd);

  // Frozen turbulence: temporal phase equivalent to spatial advection
  let ft   = U0 * t;

  // Octave 1 — large eddies (~96/1.5 ≈ 64 cells, k≈0.098)
  let u1 = sin(0.098*iy + 0.049*iz + 0.004*ft + 1.11)  * 0.50
         + sin(0.049*iz + 0.024*iy + 0.006*ft + 4.21)  * 0.50;
  let v1 = sin(0.098*iz + 0.049*iy + 0.005*ft + 2.87)  * 0.50
         + sin(0.049*iy + 0.024*iz + 0.007*ft + 5.33)  * 0.50;
  let w1 = sin(0.098*iy + 0.003*ft + 0.66)              * 0.40;

  // Octave 2 — medium eddies (~32 cells, k≈0.196)
  let u2 = sin(0.196*iy + 0.130*iz + 0.013*ft + 2.37)  * 0.25
         + sin(0.130*iz + 0.065*iy + 0.018*ft + 0.83)  * 0.25;
  let v2 = sin(0.196*iz + 0.098*iy + 0.011*ft + 3.14)  * 0.25
         + sin(0.130*iy + 0.065*iz + 0.016*ft + 1.57)  * 0.25;
  let w2 = sin(0.196*iy + 0.130*iz + 0.008*ft + 2.09)  * 0.20;

  // Octave 3 — small eddies (~12 cells, k≈0.524)
  let u3 = sin(0.524*iz + 0.262*iy + 0.034*ft + 3.72)  * 0.12;
  let v3 = sin(0.524*iy + 0.262*iz + 0.031*ft + 5.15)  * 0.12;
  let w3 = sin(0.524*iy + 0.524*iz + 0.025*ft + 4.71)  * 0.10;

  let u_ = u1 + u2 + u3;   // RMS ≈ 0.57 → normalise so RMS fluctuation = TI·U0
  let v_ = v1 + v2 + v3;
  let w_ = w1 + w2 + w3;

  let stabMod = stabilityFactor(iz);
  return (ti * U0 * damp * stabMod / 0.57) * vec3<f32>(u_, v_, w_);
}

// ── Actuator Line Method (ALM) — rotating 3-blade rotor ───────
// 3 blades × 8 radial segments = 24 Gaussian force points per turbine.
// Produces physical tip vortices, wake rotation, and Prandtl tip-loss.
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

    if (length(pos - centre) > tb.radius * 2.5) { continue; }

    let tangent1 = normalize(vec3<f32>(-discNorm.y, discNorm.x, 0.0));
    let tangent2 = vec3<f32>(0.0, 0.0, 1.0);

    let omega  = 6.0 * params.windSpeed / max(tb.radius * params.dx, 0.001);
    let theta0 = omega * params.time;
    let cosYaw = cos(yawTotal);
    let ctEff  = tb.ct * cosYaw * cosYaw;
    let sigA   = 1.5;
    let sigEps = 0.75;

    for (var b = 0u; b < 3u; b = b + 1u) {
      let angle = theta0 + f32(b) * 2.0944;
      for (var k = 0u; k < 8u; k = k + 1u) {
        let frac  = (f32(k) + 0.5) / 8.0;
        let rSeg  = frac * tb.radius;
        let bPt   = centre + rSeg*(cos(angle)*tangent1 + sin(angle)*tangent2);
        let rel   = pos - bPt;
        let axial = dot(rel, discNorm);
        let rPerp = length(rel - axial*discNorm);
        let kernel = exp(-(axial*axial)/(2.0*sigA*sigA)) * exp(-(rPerp*rPerp)/(2.0*sigEps*sigEps));
        if (kernel < 0.001) { continue; }
        let F2      = 3.0*(1.0-frac) / max(2.0*frac*frac, 0.001);
        let tipLoss = (2.0/3.14159) * acos(clamp(exp(-F2), 0.0, 1.0));
        let uDisc   = dot(u, discNorm);
        // Normalised actuator-line force: total thrust = ½·Ct·A·u² with the
        // annulus weight (2·r·Δr/R²)/3 per blade segment, spread over cells by
        // the unit-integral Gaussian (2π)^1.5·σA·σE². Integrated thrust now
        // scales ∝ R² and matches the metrics thrust definition.
        let drSeg  = tb.radius / 8.0;
        let segW   = tipLoss * (2.0 * rSeg * drSeg / max(tb.radius*tb.radius, 0.001)) / 3.0;
        let area   = 3.14159 * tb.radius * tb.radius;
        let fSeg   = 0.5 * ctEff * area * max(uDisc, 0.0) * uDisc * segW;
        let gaussN = 15.7496 * sigA * sigEps * sigEps;   // (2π)^1.5 σA σE²
        let fAxial = -params.wakeStrength * fSeg * kernel / gaussN;
        let bladeRad = normalize(cos(angle)*tangent1 + sin(angle)*tangent2);
        let tangDir  = normalize(cross(discNorm, bladeRad));
        force += fAxial * discNorm + (fAxial * 0.08 * rSeg / max(tb.radius,1.0)) * tangDir;
      }
    }
  }
  return force;
}

// ── Proper S_ij from fIn finite differences ──────────────────
fn velocityFromFin(x: u32, y: u32, z: u32) -> vec3<f32> {
  let nx   = u32(params.nx); let ny = u32(params.ny); let nz = u32(params.nz);
  let cell = cellIndex(min(x,nx-1u), min(y,ny-1u), min(z,nz-1u));
  var rho  = 0.0; var uv = vec3<f32>(0.0);
  for (var q = 0u; q < Q; q++) {
    let fq = fIn[fIdx(cell, q)];
    rho   += fq;
    uv    += fq * vec3<f32>(f32(cxi(q)), f32(cyi(q)), f32(czi(q)));
  }
  return uv / max(rho, 0.001);
}

fn computeStrainMag(gid: vec3<u32>) -> f32 {
  let nx = u32(params.nx); let ny = u32(params.ny); let nz = u32(params.nz);
  let xp = min(gid.x+1u,nx-1u); let xm = select(0u,gid.x-1u,gid.x>0u);
  let yp = min(gid.y+1u,ny-1u); let ym = select(0u,gid.y-1u,gid.y>0u);
  let zp = min(gid.z+1u,nz-1u); let zm = select(0u,gid.z-1u,gid.z>0u);
  let uxp = velocityFromFin(xp,gid.y,gid.z); let uxm = velocityFromFin(xm,gid.y,gid.z);
  let uyp = velocityFromFin(gid.x,yp,gid.z); let uym = velocityFromFin(gid.x,ym,gid.z);
  let uzp = velocityFromFin(gid.x,gid.y,zp); let uzm = velocityFromFin(gid.x,gid.y,zm);
  // One-sided differences at faces: divide by the actual index spacing (1 at a
  // face, 2 in the interior) instead of always halving.
  let ix = 1.0 / (max(f32(xp) - f32(xm), 1.0) * params.dx);
  let iy = 1.0 / (max(f32(yp) - f32(ym), 1.0) * params.dx);
  let iz = 1.0 / (max(f32(zp) - f32(zm), 1.0) * params.dx);
  let dudx=(uxp.x-uxm.x)*ix; let dudy=(uyp.x-uym.x)*iy; let dudz=(uzp.x-uzm.x)*iz;
  let dvdx=(uxp.y-uxm.y)*ix; let dvdy=(uyp.y-uym.y)*iy; let dvdz=(uzp.y-uzm.y)*iz;
  let dwdx=(uxp.z-uxm.z)*ix; let dwdy=(uyp.z-uym.z)*iy; let dwdz=(uzp.z-uzm.z)*iz;
  let s11=dudx; let s22=dvdy; let s33=dwdz;
  let s12=0.5*(dudy+dvdx); let s13=0.5*(dudz+dwdx); let s23=0.5*(dvdz+dwdy);
  let ts = 2.0*(s11*s11+s22*s22+s33*s33 + 2.0*(s12*s12+s13*s13+s23*s23));
  return sqrt(max(ts, 0.0));
}

fn smagorinskyTau(strainMag: f32) -> f32 {
  // Base viscosity ν_mol = (τ₀-0.5)/3 = 0.0333 at τ₀=0.60. Matches the D3Q27
  // TRT floor (τ₀≤0.56 TRT-diverges at high wind; verified on GPU), so both
  // solvers share the same molecular viscosity for fair A/B comparison.
  let tau0  = 0.60;
  let cs    = params.smagorinskyCs;
  let nuSgs = cs * cs * params.dx * params.dx * strainMag;
  // τ_eff = τ₀ + 3·ν_SGS  (standard Smagorinsky-LBM relation)
  return tau0 + 3.0 * nuSgs;
}

// ── Guo forcing source (dt=1) ───────────────────────────────────
// G_i = w_i·[(c_i-u)/cs² + (c_i·u)c_i/cs⁴]·F, cs²=1/3. Added to the collision
// as (1-ω/2)·G, which delivers exactly F of momentum per step when the
// equilibrium is evaluated at the half-force velocity u+F/(2ρ).
fn guoSource(q: u32, u: vec3<f32>, F: vec3<f32>) -> f32 {
  let ci = vec3<f32>(f32(cxi(q)), f32(cyi(q)), f32(czi(q)));
  return weight(q) * (3.0 * dot(ci - u, F) + 9.0 * dot(ci, u) * dot(ci, F));
}

// Inflow population: equilibrium at the target velocity plus the
// non-equilibrium part extrapolated from the first interior cell.
// (Pure-equilibrium inflow reflects acoustic waves; this reduces that.)
fn inflowPop(q: u32, interiorCell: u32, uInf: vec3<f32>) -> f32 {
  var rhoI = 0.0; var uI = vec3<f32>(0.0);
  for (var qq = 0u; qq < Q; qq++) {
    let fq = fIn[fIdx(interiorCell, qq)];
    rhoI += fq;
    uI += fq * vec3<f32>(f32(cxi(qq)), f32(cyi(qq)), f32(czi(qq)));
  }
  rhoI = max(rhoI, 0.001);
  uI = uI / rhoI;
  return equilibrium(q, rhoI, uInf)
       + (fIn[fIdx(interiorCell, q)] - equilibrium(q, rhoI, uI));
}

// ── Main compute ──────────────────────────────────────────────
@compute @workgroup_size(8, 8, 4)
fn lbm_collide_stream(@builtin(global_invocation_id) gid: vec3<u32>) {
  let nx = u32(params.nx); let ny = u32(params.ny); let nz = u32(params.nz);
  if (gid.x >= nx || gid.y >= ny || gid.z >= nz) { return; }
  let cell = cellIndex(gid.x, gid.y, gid.z);

  // Direction-aware horizontal boundaries: the flow axis (dominant wind
  // component) gets inflow/outflow faces; the lateral axis is periodic.
  // Ground/sky walls take precedence at corners.
  let wv    = windVector();
  let flowX = abs(wv.x) >= abs(wv.y);

  // ── Pull streaming ──────────────────────────────────────────
  var f: array<f32, 19>;
  for (var q = 0u; q < Q; q++) {
    let sx = i32(gid.x) - cxi(q);
    let sy = i32(gid.y) - cyi(q);
    let sz = i32(gid.z) - czi(q);

    if (sz < 0) {
      // Ground (z=0): full bounce-back (no-slip)
      f[q] = fIn[fIdx(cell, oppositeDir(q))];
    } else if (sz >= i32(nz)) {
      // Sky (z=NZ): free-slip specular reflection
      let cx = u32(clamp(sx, 0, i32(nx) - 1));
      let cy = u32(clamp(sy, 0, i32(ny) - 1));
      f[q] = fIn[fIdx(cellIndex(cx, cy, nz-1u), zMirror(q))];
    } else if (flowX) {
      // sz is now guaranteed in [0, nz) — safe for periodic wraps below
      if (sx < 0) {
        if (wv.x > 0.0) {
          let uInf = inflowSpeed(gid.z) * wv + turbFluc(f32(gid.y), f32(gid.z), params.time);
          f[q] = inflowPop(q, cellIndex(0u, gid.y, gid.z), uInf);
        } else {
          f[q] = fIn[fIdx(cellIndex(nx-1u, gid.y, u32(sz)), q)];   // outflow (zero-gradient)
        }
      } else if (sx >= i32(nx)) {
        if (wv.x > 0.0) {
          f[q] = fIn[fIdx(cellIndex(nx-1u, gid.y, u32(sz)), q)];   // outflow
        } else {
          let uInf = inflowSpeed(gid.z) * wv + turbFluc(f32(gid.y), f32(gid.z), params.time);
          f[q] = inflowPop(q, cellIndex(nx-1u, gid.y, gid.z), uInf);
        }
      } else if (sy < 0) {
        f[q] = fIn[fIdx(cellIndex(u32(sx), ny-1u, u32(sz)), q)];   // periodic
      } else if (sy >= i32(ny)) {
        f[q] = fIn[fIdx(cellIndex(u32(sx), 0u, u32(sz)), q)];      // periodic
      } else {
        f[q] = fIn[fIdx(cellIndex(u32(sx), u32(sy), u32(sz)), q)];
      }
    } else {
      // Flow along ±y: y faces are inflow/outflow, x faces periodic
      if (sy < 0) {
        if (wv.y > 0.0) {
          let uInf = inflowSpeed(gid.z) * wv + turbFluc(f32(gid.x), f32(gid.z), params.time);
          f[q] = inflowPop(q, cellIndex(gid.x, 0u, gid.z), uInf);
        } else {
          f[q] = fIn[fIdx(cellIndex(u32(sx), ny-1u, u32(sz)), q)];
        }
      } else if (sy >= i32(ny)) {
        if (wv.y > 0.0) {
          f[q] = fIn[fIdx(cellIndex(u32(sx), ny-1u, u32(sz)), q)];
        } else {
          let uInf = inflowSpeed(gid.z) * wv + turbFluc(f32(gid.x), f32(gid.z), params.time);
          f[q] = inflowPop(q, cellIndex(gid.x, ny-1u, gid.z), uInf);
        }
      } else if (sx < 0) {
        f[q] = fIn[fIdx(cellIndex(nx-1u, u32(sy), u32(sz)), q)];   // periodic
      } else if (sx >= i32(nx)) {
        f[q] = fIn[fIdx(cellIndex(0u, u32(sy), u32(sz)), q)];      // periodic
      } else {
        f[q] = fIn[fIdx(cellIndex(u32(sx), u32(sy), u32(sz)), q)];
      }
    }
  }

  // ── Macroscopic variables (pre-force) ─────────────────────────
  var rho = 0.0; var u = vec3<f32>(0.0);
  for (var q = 0u; q < Q; q++) {
    rho += f[q];
    u   += f[q] * vec3<f32>(f32(cxi(q)), f32(cyi(q)), f32(czi(q)));
  }
  rho = max(rho, 0.001);
  u   = u / rho;

  // ── Body force (Guo) ──────────────────────────────────────────
  let pos = vec3<f32>(f32(gid.x), f32(gid.y), f32(gid.z)) * params.dx;
  let fCor     = params.coriolisF;
  let coriolis = vec3<f32>(fCor * u.y, -fCor * u.x, 0.0);
  let Fvec     = actuatorForce(pos, u) + coriolis;
  let uHalf    = u + Fvec * (0.5 * params.dt / rho);   // half-force velocity

  // ── Smagorinsky SGS ─────────────────────────────────────────
  let SM    = computeStrainMag(gid);
  let tau   = clamp(smagorinskyTau(SM), 0.60, 1.96);
  let omega = 1.0 / tau;

  // ── BGK collision with Guo forcing ───────────────────────────
  for (var q = 0u; q < Q; q++) {
    let feq = equilibrium(q, rho, uHalf);
    fOut[fIdx(cell, q)] = f[q] - omega * (f[q] - feq)
                        + (1.0 - omega * 0.5) * guoSource(q, u, Fvec);
  }

  fluidMacro[cell] = vec4<f32>(rho, uHalf.x, uHalf.y, uHalf.z);
}
