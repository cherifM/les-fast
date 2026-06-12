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

fn inflowSpeed(iz: u32) -> f32 {
  let z0   = max(params.roughness, 0.1);
  let z    = max(f32(iz) * params.dx, z0 * 1.01);
  let zRef = 24.0 * params.dx;
  return params.windSpeed * log(z / z0) / max(log(zRef / z0), 0.001);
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

  let u_ = u1 + u2 + u3;   // amplitude ≈ ±0.87 → normalise
  let v_ = v1 + v2 + v3;
  let w_ = w1 + w2 + w3;

  let stabMod = stabilityFactor(iz);
  return (ti * U0 * damp * stabMod / 0.87) * vec3<f32>(u_, v_, w_);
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
        let fAxial  = -0.5*ctEff*params.wakeStrength*kernel*tipLoss
                    * max(uDisc,0.0)*uDisc * (1.0/24.0);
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
  let i2  = 0.5 / params.dx;
  let dudx=(uxp.x-uxm.x)*i2; let dudy=(uyp.x-uym.x)*i2; let dudz=(uzp.x-uzm.x)*i2;
  let dvdx=(uxp.y-uxm.y)*i2; let dvdy=(uyp.y-uym.y)*i2; let dvdz=(uzp.y-uzm.y)*i2;
  let dwdx=(uxp.z-uxm.z)*i2; let dwdy=(uyp.z-uym.z)*i2; let dwdz=(uzp.z-uzm.z)*i2;
  let s11=dudx; let s22=dvdy; let s33=dwdz;
  let s12=0.5*(dudy+dvdx); let s13=0.5*(dudz+dwdx); let s23=0.5*(dvdz+dwdy);
  let ts = 2.0*(s11*s11+s22*s22+s33*s33 + 2.0*(s12*s12+s13*s13+s23*s23));
  return sqrt(max(ts, 0.0));
}

fn smagorinskyTau(strainMag: f32) -> f32 {
  // Lower base viscosity: ν_mol = (τ₀-0.5)/3 = 0.004/3 ≈ 0.00133 → Re≫1
  let tau0  = 0.504;
  let cs    = params.smagorinskyCs;
  let nuSgs = cs * cs * params.dx * params.dx * strainMag;
  // τ_eff = τ₀ + 3·ν_SGS  (standard Smagorinsky-LBM relation)
  return tau0 + 3.0 * nuSgs;
}

// ── Main compute ──────────────────────────────────────────────
@compute @workgroup_size(8, 8, 4)
fn lbm_collide_stream(@builtin(global_invocation_id) gid: vec3<u32>) {
  let nx = u32(params.nx); let ny = u32(params.ny); let nz = u32(params.nz);
  if (gid.x >= nx || gid.y >= ny || gid.z >= nz) { return; }
  let cell = cellIndex(gid.x, gid.y, gid.z);

  // ── Pull streaming ──────────────────────────────────────────
  var f: array<f32, 19>;
  for (var q = 0u; q < Q; q++) {
    let sx = i32(gid.x) - cxi(q);
    let sy = i32(gid.y) - cyi(q);
    let sz = i32(gid.z) - czi(q);

    if (sx < 0) {
      // Inflow (west face): turbulent equilibrium with power-law profile
      let uInf = inflowSpeed(gid.z) * windVector();
      let turb = turbFluc(f32(gid.y), f32(gid.z), params.time);
      f[q] = equilibrium(q, 1.0, uInf + turb);

    } else if (sx >= i32(nx)) {
      // Outlet (east face): zero-gradient Neumann
      f[q] = fIn[fIdx(cellIndex(nx-1u, gid.y, gid.z), q)];

    } else if (sy < 0) {
      // South: periodic
      f[q] = fIn[fIdx(cellIndex(u32(sx), ny-1u, gid.z), q)];

    } else if (sy >= i32(ny)) {
      // North: periodic
      f[q] = fIn[fIdx(cellIndex(u32(sx), 0u, gid.z), q)];

    } else if (sz < 0) {
      // Ground (z=0): full bounce-back (no-slip)
      f[q] = fIn[fIdx(cell, oppositeDir(q))];

    } else if (sz >= i32(nz)) {
      // Sky (z=NZ): free-slip specular reflection (FIXED: was copying wrong q)
      let wallCell = cellIndex(u32(sx), u32(sy), nz-1u);
      f[q] = fIn[fIdx(wallCell, zMirror(q))];

    } else {
      f[q] = fIn[fIdx(cellIndex(u32(sx), u32(sy), u32(sz)), q)];
    }
  }

  // ── Macroscopic variables ───────────────────────────────────
  var rho = 0.0; var u = vec3<f32>(0.0);
  for (var q = 0u; q < Q; q++) {
    rho += f[q];
    u   += f[q] * vec3<f32>(f32(cxi(q)), f32(cyi(q)), f32(czi(q)));
  }
  rho = max(rho, 0.001);
  u   = u / rho;

  // ── Actuator-disc body force + Coriolis ─────────────────────
  let pos      = vec3<f32>(f32(gid.x), f32(gid.y), f32(gid.z)) * params.dx;
  let fCor     = params.coriolisF;
  let coriolis = vec3<f32>(fCor * u.y, -fCor * u.x, 0.0);
  u           += params.dt * (actuatorForce(pos, u) + coriolis) / rho;

  // ── Smagorinsky SGS ─────────────────────────────────────────
  let SM    = computeStrainMag(gid);
  let tau   = smagorinskyTau(SM);
  let omega = clamp(1.0 / tau, 0.51, 1.96);

  // ── BGK collision ────────────────────────────────────────────
  for (var q = 0u; q < Q; q++) {
    let feq = equilibrium(q, rho, u);
    fOut[fIdx(cell, q)] = f[q] - omega * (f[q] - feq);
  }

  fluidMacro[cell] = vec4<f32>(rho, u.x, u.y, u.z);
}
