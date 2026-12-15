// ============================================================
//  scene3D.wgsl — Ray-marched 3-D scene for WebGPU
//  Enhanced: 24 H-slices + 3 V-slices, lower deficit threshold,
//            visible wakes, proper turbine geometry
// ============================================================

// Camera uniform — 6 × vec4<f32> = 96 bytes, ALL f32
struct Camera {
  eye_fov:  vec4<f32>,   //  0-15: eye.xyz, tan(fovY/2)
  rgt_asp:  vec4<f32>,   // 16-31: right.xyz, aspect
  up_time:  vec4<f32>,   // 32-47: up.xyz, simTime
  fwd_wdir: vec4<f32>,   // 48-63: forward.xyz, windDirRad
  grid_spd: vec4<f32>,   // 64-79: nx,ny,nz,windSpeedLat (all f32)
  turb_pad: vec4<f32>,   // 80-95: turbineCount, vizMode, 0, 0
};

struct TurbineV {
  x: f32, y: f32, z: f32, radius: f32,
  hubHeight: f32, ct: f32, yawDeg: f32, pad0: f32,
};

@group(0) @binding(0) var<uniform>         cam:        Camera;
@group(0) @binding(1) var<storage, read>   fluidMacro: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read>   turbinesBuf:array<TurbineV>;
@group(0) @binding(3) var<storage, read>   particleBuf:array<vec4<f32>>;  // N_PAR*TRAIL × vec4
@group(0) @binding(4) var<storage, read>   headBuf:    array<u32>;        // ring head per particle

const N_PAR:  u32 = 64u;
const TRAIL:  u32 = 12u;

// ── Vertex stage ──────────────────────────────────────────────
struct VOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };

@vertex fn vs_main(@builtin(vertex_index) vi: u32) -> VOut {
  // Correct full-screen triangle: (-1,-1), (3,-1), (-1,3)
  // Hypotenuse goes from (3,-1) to (-1,3), passing through (1,1) — covers full screen.
  // Old triangle (-1,3)(3,3)(-1,-1) had hypotenuse along y=x, only covering upper-left half.
  let x = select(-1.0, 3.0, vi == 1u);   // vi=0:-1  vi=1:3  vi=2:-1
  let y = select(-1.0, 3.0, vi == 2u);   // vi=0:-1  vi=1:-1 vi=2:3
  // UV in [0,1]×[0,1] for the visible screen region
  let u = (x + 1.0) * 0.5;
  let v = 1.0 - (y + 1.0) * 0.5;
  return VOut(vec4<f32>(x, y, 0.0, 1.0), vec2<f32>(u, v));
}

// ── Domain helpers ────────────────────────────────────────────
fn domNx() -> u32 { return u32(cam.grid_spd.x); }
fn domNy() -> u32 { return u32(cam.grid_spd.y); }
fn domNz() -> u32 { return u32(cam.grid_spd.z); }
fn uRef()  -> f32 { return cam.grid_spd.w; }   // lattice wind speed

fn macroAt(ix: u32, iy: u32, iz: u32) -> vec4<f32> {
  let nx = domNx(); let ny = domNy(); let nz = domNz();
  let sx = min(ix, nx-1u); let sy = min(iy, ny-1u); let sz = min(iz, nz-1u);
  return fluidMacro[sz*ny*nx + sy*nx + sx];
}

// Bilinear sample of XY-plane at given z
fn sampleXY(xy: vec2<f32>, iz: u32) -> vec4<f32> {
  let p0  = floor(xy); let frc = clamp(xy - p0, vec2<f32>(0.0), vec2<f32>(1.0));
  let ix  = u32(clamp(p0.x, 0.0, f32(domNx())-1.001));
  let iy  = u32(clamp(p0.y, 0.0, f32(domNy())-1.001));
  return mix(
    mix(macroAt(ix, iy, iz),   macroAt(ix+1u, iy, iz),   frc.x),
    mix(macroAt(ix, iy+1u, iz),macroAt(ix+1u, iy+1u, iz),frc.x),
    frc.y);
}

// Bilinear sample of XZ-plane at given y
fn sampleXZ(xz: vec2<f32>, iy: u32) -> vec4<f32> {
  let p0  = floor(xz); let frc = clamp(xz - p0, vec2<f32>(0.0), vec2<f32>(1.0));
  let ix  = u32(clamp(p0.x, 0.0, f32(domNx())-1.001));
  let iz  = u32(clamp(p0.y, 0.0, f32(domNz())-1.001));
  return mix(
    mix(macroAt(ix, iy, iz),   macroAt(ix+1u, iy, iz),   frc.x),
    mix(macroAt(ix, iy, iz+1u),macroAt(ix+1u, iy, iz+1u),frc.x),
    frc.y);
}

// ── Wake colormap: blue=no deficit → red=strong deficit ───────
fn wakeCol(deficit: f32) -> vec3<f32> {
  let t = clamp(deficit * 2.5, 0.0, 1.0);
  return vec3<f32>(smoothstep(0.3,0.8,t), (1.0-abs(t-0.5)*2.0)*0.8, 1.0-smoothstep(0.0,0.5,t));
}

// ── Vorticity colormap: black → purple → cyan → white ─────────
fn vortCol(v: f32) -> vec3<f32> {
  let t = clamp(v, 0.0, 1.0);
  let r = smoothstep(0.0, 0.6, t);
  let g = smoothstep(0.5, 1.0, t) * 0.8;
  let b = smoothstep(0.0, 0.4, t);
  return vec3<f32>(r, g, b);
}

// ── Q-criterion colormap: transparent (Q<0) → yellow → white ──
fn qCol(q: f32) -> vec3<f32> {
  let t = clamp(q, 0.0, 1.0);
  return mix(vec3<f32>(0.9,0.7,0.0), vec3<f32>(1.0,1.0,1.0), t);
}

// ── Finite-difference helpers for vorticity / Q-criterion ─────
fn vorticityZ(xy: vec2<f32>, iz: u32) -> f32 {
  // ωz = ∂v/∂x − ∂u/∂y  (z-component, in-plane)
  let xp = sampleXY(xy + vec2<f32>(1.0, 0.0), iz);
  let xm = sampleXY(xy + vec2<f32>(-1.0,0.0), iz);
  let yp = sampleXY(xy + vec2<f32>(0.0, 1.0), iz);
  let ym = sampleXY(xy + vec2<f32>(0.0,-1.0), iz);
  let dvdx = (xp.z - xm.z) * 0.5;
  let dudy = (yp.y - ym.y) * 0.5;
  return abs(dvdx - dudy);
}

fn qCriterionZ(xy: vec2<f32>, iz: u32) -> f32 {
  // 2D Q in XY plane: Q = Ω12² − S12² − ½(S11²+S22²)
  let xp = sampleXY(xy + vec2<f32>(1.0, 0.0), iz);
  let xm = sampleXY(xy + vec2<f32>(-1.0,0.0), iz);
  let yp = sampleXY(xy + vec2<f32>(0.0, 1.0), iz);
  let ym = sampleXY(xy + vec2<f32>(0.0,-1.0), iz);
  let dudx = (xp.y - xm.y) * 0.5;
  let dvdy = (yp.z - ym.z) * 0.5;
  let dudy = (yp.y - ym.y) * 0.5;
  let dvdx = (xp.z - xm.z) * 0.5;
  let s12  = 0.5*(dudy + dvdx);
  let o12  = 0.5*(dudy - dvdx);
  return o12*o12 - s12*s12 - 0.5*(dudx*dudx + dvdy*dvdy);
}

// XZ-plane analogues for the vertical slices: ωy = ∂u/∂z − ∂w/∂x, 2D Q in XZ
fn vorticityY(xz: vec2<f32>, iy: u32) -> f32 {
  let xp = sampleXZ(xz + vec2<f32>(1.0, 0.0), iy);
  let xm = sampleXZ(xz + vec2<f32>(-1.0,0.0), iy);
  let zp = sampleXZ(xz + vec2<f32>(0.0, 1.0), iy);
  let zm = sampleXZ(xz + vec2<f32>(0.0,-1.0), iy);
  let dudz = (zp.y - zm.y) * 0.5;
  let dwdx = (xp.w - xm.w) * 0.5;
  return abs(dudz - dwdx);
}

fn qCriterionXZ(xz: vec2<f32>, iy: u32) -> f32 {
  let xp = sampleXZ(xz + vec2<f32>(1.0, 0.0), iy);
  let xm = sampleXZ(xz + vec2<f32>(-1.0,0.0), iy);
  let zp = sampleXZ(xz + vec2<f32>(0.0, 1.0), iy);
  let zm = sampleXZ(xz + vec2<f32>(0.0,-1.0), iy);
  let dudx = (xp.y - xm.y) * 0.5;
  let dwdz = (zp.w - zm.w) * 0.5;
  let dudz = (zp.y - zm.y) * 0.5;
  let dwdx = (xp.w - xm.w) * 0.5;
  let s13  = 0.5*(dudz + dwdx);
  let o13  = 0.5*(dudz - dwdx);
  return o13*o13 - s13*s13 - 0.5*(dudx*dudx + dwdz*dwdz);
}

// ── Turbine geometry ──────────────────────────────────────────
fn hitTurbines(ro: vec3<f32>, rd: vec3<f32>) -> vec3<f32> {
  // returns (t, geomId, turbineIdx): geomId 1=tower, 2=nacelle, 3=disc, 4=blade
  var best = vec3<f32>(1e9, 0.0, 0.0);
  let nt   = u32(cam.turb_pad.x);

  for (var i = 0u; i < nt; i = i + 1u) {
    let tb  = turbinesBuf[i];
    let hub = vec3<f32>(tb.x, tb.y, tb.hubHeight);

    // Wind direction for disc normal
    let wd  = cam.fwd_wdir.w;   // windDirRad
    let dn  = vec3<f32>(-sin(wd + radians(tb.yawDeg)),
                        -cos(wd + radians(tb.yawDeg)), 0.0);

    // --- Tower (vertical cylinder) ---
    let tO  = vec2<f32>(ro.x - tb.x, ro.y - tb.y);
    let tD  = rd.xy;
    let a2  = dot(tD, tD);
    let b2  = 2.0 * dot(tO, tD);
    let c2  = dot(tO, tO) - 1.0*1.0;   // radius = 1 cell
    let disc2 = b2*b2 - 4.0*a2*c2;
    if (disc2 >= 0.0 && a2 > 0.0001) {
      let t2 = (-b2 - sqrt(disc2)) / (2.0*a2);
      if (t2 > 0.1) {
        let ph = ro.z + rd.z*t2;
        if (ph >= 0.0 && ph <= tb.hubHeight + 2.0 && t2 < best.x) {
          best = vec3<f32>(t2, 1.0, f32(i));
        }
      }
    }

    // --- Nacelle (sphere test; use entry distance, not closest approach) ---
    let dtN  = hub - ro; let tN = dot(dtN, rd);
    let cnN  = ro + rd*tN - hub;
    let dN2  = dot(cnN, cnN);
    if (tN > 0.1 && dN2 < 6.25) {
      let tEntry = tN - sqrt(6.25 - dN2);
      if (tEntry > 0.1 && tEntry < best.x) {
        best = vec3<f32>(tEntry, 2.0, f32(i));
      }
    }

    // --- Rotor disc (thin disc intersection) ---
    let denom = dot(rd, dn);
    if (abs(denom) > 0.001) {
      let tD2 = dot(hub - ro, dn) / denom;
      if (tD2 > 0.1 && tD2 < best.x) {
        let hp = ro + rd*tD2 - hub;
        let r  = length(hp);
        if (r < tb.radius) {
          // Blades: 3 blades × 120°, each ±0.22 rad wide
          let simT = cam.up_time.w * 0.003;   // slow blade spin
          let a0 = fract(simT) * 6.283;
          let a1 = fract(simT + 0.333) * 6.283;
          let a2b = fract(simT + 0.667) * 6.283;
          let radHp = atan2(dot(cross(dn, hp), vec3<f32>(0.0,0.0,1.0)), dot(hp, vec3<f32>(0.0,0.0,1.0)));
          let bl = min(min(
            abs(fract((radHp - a0)/(6.283)+0.5)-0.5),
            abs(fract((radHp - a1)/(6.283)+0.5)-0.5)),
            abs(fract((radHp - a2b)/(6.283)+0.5)-0.5));
          if (bl * 6.283 < 0.22) {
            best = vec3<f32>(tD2, 4.0, f32(i));   // blade
          } else {
            best = vec3<f32>(tD2, 3.0, f32(i));   // disc interior + rim
          }
        }
      }
    }
  }
  return best;
}

// ── Sky gradient ──────────────────────────────────────────────
fn skyCol(rd: vec3<f32>) -> vec3<f32> {
  let t  = clamp(rd.z * 1.5 + 0.3, 0.0, 1.0);
  let ho = mix(vec3<f32>(0.55,0.65,0.75), vec3<f32>(0.18,0.42,0.82), t);
  // Sun disc along wind direction
  let wd = cam.fwd_wdir.w;
  let sd = normalize(vec3<f32>(-sin(wd)*0.8, -cos(wd)*0.8, 0.5));
  let sg = max(dot(rd, sd), 0.0);
  return ho + vec3<f32>(1.0,0.95,0.7) * pow(sg, 64.0) * 1.5;
}

// ── Ocean surface ─────────────────────────────────────────────
fn oceanCol(hp: vec2<f32>) -> vec3<f32> {
  // Hex-tiled grid for scale reference
  let gx = fract(hp.x * 0.1) - 0.5;
  let gy = fract(hp.y * 0.1) - 0.5;
  let gv = smoothstep(0.45, 0.40, max(abs(gx), abs(gy)));
  let base = mix(vec3<f32>(0.05,0.18,0.28), vec3<f32>(0.08,0.25,0.38), gv);
  // Small wave shimmer
  let t   = cam.up_time.w * 0.0005;
  let sh  = sin(hp.x*0.2 + t*3.1)*sin(hp.y*0.17 + t*2.7)*0.03 + 0.97;
  return base * sh;
}

// ── Main fragment ─────────────────────────────────────────────
@fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
  // Reconstruct ray
  let eye    = cam.eye_fov.xyz;
  let tanFov = cam.eye_fov.w;
  let right  = cam.rgt_asp.xyz;
  let aspect = cam.rgt_asp.w;
  let up     = cam.up_time.xyz;
  let fwd    = cam.fwd_wdir.xyz;

  // NDC: uv already in [0,1]
  let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  let rd   = normalize(
    fwd
    + right * (ndc.x * tanFov * aspect)
    + up    * (ndc.y * tanFov)
  );
  let ro = eye;

  // ── Ocean intersection ───────────────────────────────────────
  var col     = skyCol(rd);
  var hitDist = 1e8;

  if (rd.z < -0.0001) {
    let tOc = -ro.z / rd.z;
    if (tOc > 0.0) {
      hitDist = tOc;
      let hp = ro.xy + rd.xy * tOc;
      let oc = oceanCol(hp);
      // Fresnel reflection of sky
      let cosT  = abs(rd.z);
      let fres  = 0.04 + 0.96 * pow(1.0 - cosT, 5.0);
      let skyR  = skyCol(reflect(rd, vec3<f32>(0.0, 0.0, 1.0)));
      col       = mix(oc, skyR, clamp(fres, 0.0, 0.6));
    }
  }

  // ── Turbine geometry ─────────────────────────────────────────
  let tHit = hitTurbines(ro, rd);
  if (tHit.x < hitDist) {
    hitDist = tHit.x;
    let gid   = tHit.y;
    let hp    = ro + rd * tHit.x;
    // Geometry normal (turbine index packed in tHit.z)
    var n = vec3<f32>(0.0, 0.0, 1.0);
    let hitTb = turbinesBuf[u32(tHit.z)];
    if (gid == 1.0) {   // tower: cylindrical normal about the hit turbine
      n = normalize(vec3<f32>(hp.x - hitTb.x, hp.y - hitTb.y, 0.0));
    } else if (gid == 3.0 || gid == 4.0) {   // disc/blade: disc normal
      let wd2 = cam.fwd_wdir.w + radians(hitTb.yawDeg);
      n = vec3<f32>(-sin(wd2), -cos(wd2), 0.0);
    }
    let sunDir = normalize(vec3<f32>(-0.6, 0.3, 1.0));
    let diff   = max(dot(n, sunDir), 0.0);
    let spec   = pow(max(dot(normalize(sunDir - rd), n), 0.0), 32.0);
    let ao     = mix(0.3, 1.0, clamp(tHit.x * 0.008, 0.0, 1.0));   // simple distance AO
    let tCol   = select(
      select(
        select(vec3<f32>(0.86,0.86,0.88), vec3<f32>(0.20,0.21,0.23), gid==2.0),
        vec3<f32>(0.10,0.11,0.12), gid==3.0),
      vec3<f32>(0.95,0.90,0.80), gid==4.0);
    col = tCol * (0.18 + 0.72*diff + 0.10*spec) * ao;
  }

  // ── Wake volume: 24 horizontal XY-slices ──────────────────────
  let NZ    = f32(domNz());
  let NSLICES = 24;
  let vizMode = cam.turb_pad.y;   // 0=deficit, 1=vorticity, 2=Q-criterion
  // Normalisation: reference velocity for deficit / vorticity scale
  let uScale = max(uRef(), 0.0001);
  // Vorticity normalised by U/D (rotor-diameter scale)
  let vortScale = uScale / 12.0;  // 12 ≈ rotor diameter in lattice cells
  var wakeRGB = vec3<f32>(0.0);
  var wakeTr  = 1.0;

  // Front-to-back compositing: nearest slice first. Looking down (rd.z<0)
  // the nearest slices are the highest z, so iterate in reverse.
  for (var k = 0; k < NSLICES; k = k + 1) {
    let si = select(k, NSLICES - 1 - k, rd.z < 0.0);
    let zS = (f32(si) + 0.5) / f32(NSLICES) * NZ;
    if (abs(rd.z) < 0.0005) { continue; }
    let tS = (zS - ro.z) / rd.z;
    if (tS < 0.01 || tS >= hitDist - 0.01) { continue; }

    let hpos = ro.xy + rd.xy * tS;
    if (hpos.x < 0.0 || hpos.x >= f32(domNx())-0.5 ||
        hpos.y < 0.0 || hpos.y >= f32(domNy())-0.5) { continue; }

    let iz  = u32(clamp(zS, 0.0, NZ - 1.001));
    let m   = sampleXY(hpos, iz);
    let spd = length(m.yzw);
    let def = 1.0 - spd / uScale;

    var sliceCol = vec3<f32>(0.0);
    var alpha    = 0.0;

    if (vizMode < 0.5) {
      // Deficit mode
      if (abs(def) > 0.018) {
        sliceCol = wakeCol(max(def, 0.0));
        alpha = clamp((abs(def) - 0.018) * 6.0, 0.0, 0.9) * 0.35;
      }
    } else if (vizMode < 1.5) {
      // Vorticity mode
      let vort = vorticityZ(hpos, iz) / vortScale;
      if (vort > 0.05) {
        sliceCol = vortCol(vort * 0.5);
        alpha = clamp((vort - 0.05) * 2.0, 0.0, 0.9) * 0.40;
      }
    } else {
      // Q-criterion mode (positive Q = vortex cores)
      let q = qCriterionZ(hpos, iz) / (vortScale * vortScale) * 4.0;
      if (q > 0.01) {
        sliceCol = qCol(clamp(q * 2.0, 0.0, 1.0));
        alpha = clamp((q - 0.01) * 5.0, 0.0, 0.9) * 0.45;
      }
    }
    if (alpha > 0.002) {
      wakeRGB += wakeTr * alpha * sliceCol;
      wakeTr  *= 1.0 - alpha;
    }
    if (wakeTr < 0.05) { break; }
  }

  // ── Wake volume: 3 vertical XZ-slices at turbine y-rows ───────
  // Slices at y ≈ NY/5, NY/2, 4*NY/5
  let NX = f32(domNx()); let NY = f32(domNy());
  var vSliceY = array<f32, 3>(NY*0.22, NY*0.50, NY*0.78);

  for (var vi = 0; vi < 3; vi = vi + 1) {
    let yS = vSliceY[vi];
    if (abs(rd.y) < 0.0005) { continue; }
    let tV = (yS - ro.y) / rd.y;
    if (tV < 0.01 || tV >= hitDist - 0.01 || wakeTr < 0.05) { continue; }

    let vpos = ro + rd * tV;
    if (vpos.x < 0.5 || vpos.x >= NX - 0.5 ||
        vpos.z < 0.5 || vpos.z >= f32(domNz()) - 0.5) { continue; }

    let iy = u32(clamp(yS, 0.0, NY - 1.001));
    let vposXZ = vec2<f32>(vpos.x, vpos.z);
    let m  = sampleXZ(vposXZ, iy);
    let def = 1.0 - length(m.yzw) / max(uRef(), 0.0001);

    // Honour the selected viz mode (was always deficit here)
    var vSliceCol = vec3<f32>(0.0);
    var vAlpha = 0.0;
    if (vizMode < 0.5) {
      if (def > 0.018) {
        vSliceCol = wakeCol(def);
        vAlpha = clamp((def - 0.018) * 6.0, 0.0, 0.9) * 0.25;
      }
    } else if (vizMode < 1.5) {
      let vort = vorticityY(vposXZ, iy) / vortScale;
      if (vort > 0.05) {
        vSliceCol = vortCol(vort * 0.5);
        vAlpha = clamp((vort - 0.05) * 2.0, 0.0, 0.9) * 0.30;
      }
    } else {
      let q = qCriterionXZ(vposXZ, iy) / (vortScale * vortScale) * 4.0;
      if (q > 0.01) {
        vSliceCol = qCol(clamp(q * 2.0, 0.0, 1.0));
        vAlpha = clamp((q - 0.01) * 5.0, 0.0, 0.9) * 0.35;
      }
    }
    if (vAlpha > 0.002) {
      wakeRGB  += wakeTr * vAlpha * vSliceCol;
      wakeTr   *= 1.0 - vAlpha;
    }
  }

  // Composite wake over scene
  col = col * wakeTr + wakeRGB;

  // ── Particle streaklines — ray-to-segment closest approach (tube rendering) ─
  // Each consecutive trail segment is treated as a thin tube; Gaussian glow.
  let tubeR  = 0.9;    // tube radius (lattice cells)
  let tubeR2 = tubeR * tubeR;
  for (var pi = 0u; pi < N_PAR; pi++) {
    // Chronological order: slot(age) = (head - age) mod TRAIL. Rendering in
    // physical slot order drew a spurious segment across the ring wrap.
    let head = headBuf[pi];
    for (var age = 0u; age < TRAIL - 1u; age = age + 1u) {
      let s1 = (head + TRAIL - age) % TRAIL;
      let s2 = (head + TRAIL - age - 1u) % TRAIL;
      let p1 = particleBuf[pi * TRAIL + s1].xyz;
      let p2 = particleBuf[pi * TRAIL + s2].xyz;
      let spd = particleBuf[pi * TRAIL + s1].w;
      if (spd < 0.0005) { continue; }

      // Reject if segment entirely behind ray
      let t1 = dot(p1 - ro, rd);
      let t2 = dot(p2 - ro, rd);
      if (max(t1, t2) < 0.0 || min(t1, t2) > hitDist) { continue; }

      // Closest approach of ray to segment
      let ab   = p2 - p1;
      let ao   = ro - p1;
      let abrd = dot(ab, rd);
      let abab = dot(ab, ab);
      let aord = dot(ao, rd);
      let aoab = dot(ao, ab);
      let denom = abab - abrd * abrd;
      var tc = select((aord - aoab * abrd / max(abab, 0.0001)) / max(1.0 - abrd * abrd / max(abab, 0.0001), 0.0001),
                      0.5,
                      abs(denom) < 0.0001);
      let sc = clamp((aoab + tc * abrd) / max(abab, 0.0001), 0.0, 1.0);
      tc     = dot(p1 + sc * ab - ro, rd);  // ray t at the closest segment point

      if (tc < 0.01 || tc > hitDist) { continue; }
      let closest = ro + rd * tc;
      let onSeg   = p1 + sc * ab;
      let d2      = dot(closest - onSeg, closest - onSeg);
      if (d2 > tubeR2) { continue; }

      let alpha    = exp(-d2 / (0.35 * tubeR2));
      let ageFade  = 1.0 - f32(age) / f32(TRAIL - 1u);   // newest (age 0) brightest
      let a        = alpha * ageFade * 0.6;

      // Color: tip-vortex helix → vivid; inflow grid → blue-cyan
      let isHelix = f32(pi) < 32.0;
      let hCol    = mix(vec3<f32>(0.8,0.2,1.0), vec3<f32>(1.0,0.4,0.1), spd);   // helix: purple→orange
      let gCol    = mix(vec3<f32>(0.1,0.5,1.0), vec3<f32>(0.2,1.0,0.8), spd);   // grid:  blue→cyan
      let pCol    = select(gCol, hCol, isHelix);
      col = mix(col, pCol, a);
    }
  }

  // ── Atmospheric haze (exponential distance fog) ───────────
  // Skip for sky pixels (hitDist still at the 1e8 sentinel).
  if (hitDist < 1e7) {
    let fogDist  = hitDist / max(f32(domNx()) + f32(domNy()), 1.0);
    let fogDens  = 0.6;   // tune: 0=no fog, 1=full fog at far edge
    let fogFrac  = 1.0 - exp(-fogDist * fogDist * fogDens);
    let fogCol   = skyCol(rd) * 0.7 + vec3<f32>(0.55, 0.65, 0.75) * 0.3;
    col = mix(col, fogCol, clamp(fogFrac, 0.0, 0.5));
  }

  // Simple gamma + tone-map
  col = col / (col + 0.8);
  col = pow(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0/2.2));
  return vec4<f32>(col, 1.0);
}
