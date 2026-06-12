// ============================================================
//  particles.wgsl — Lagrangian particle advection
//
//  Advects N_PAR passive tracer particles through the LBM
//  velocity field stored in the macro (rho, ux, uy, uz) buffer.
//  Each particle maintains a ring-buffer trail of TRAIL positions.
//
//  Buffer layout:
//    trailBuf[p * TRAIL + t] = vec4<f32>(x, y, z, speed)
//    headBuf[p]              = u32 ring-buffer head index
//    seedBuf[p]              = vec4<f32>(x0, y0, z0, 0)  (restart seed)
// ============================================================

// Grid params passed from TypeScript
struct PParams {
  nx: f32, ny: f32, nz: f32,
  dt: f32,   // advection sub-step (typically 0.5–1.0 × LBM dt)
  uRef: f32, // reference speed for colour normalisation
  pad0: f32, pad1: f32, pad2: f32,
};

@group(0) @binding(0) var<storage, read>       macroBuf:  array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> trailBuf:  array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> headBuf:   array<u32>;
@group(0) @binding(3) var<storage, read>       seedBuf:   array<vec4<f32>>;
@group(0) @binding(4) var<uniform>             pp:        PParams;

const N_PAR: u32  = 64u;
const TRAIL: u32  = 12u;

fn macroAt(ix: u32, iy: u32, iz: u32) -> vec4<f32> {
  let nx = u32(pp.nx); let ny = u32(pp.ny); let nz = u32(pp.nz);
  let sx = min(ix, nx-1u); let sy = min(iy, ny-1u); let sz = min(iz, nz-1u);
  return macroBuf[sz * ny * nx + sy * nx + sx];
}

// Trilinear interpolation of velocity field
fn sampleVel(pos: vec3<f32>) -> vec3<f32> {
  let p0  = floor(pos);
  let frc = clamp(pos - p0, vec3<f32>(0.0), vec3<f32>(1.0));
  let ix  = u32(clamp(p0.x, 0.0, pp.nx - 1.001));
  let iy  = u32(clamp(p0.y, 0.0, pp.ny - 1.001));
  let iz  = u32(clamp(p0.z, 0.0, pp.nz - 1.001));

  let c000 = macroAt(ix,   iy,   iz  ).yzw;
  let c100 = macroAt(ix+1u,iy,   iz  ).yzw;
  let c010 = macroAt(ix,   iy+1u,iz  ).yzw;
  let c110 = macroAt(ix+1u,iy+1u,iz  ).yzw;
  let c001 = macroAt(ix,   iy,   iz+1u).yzw;
  let c101 = macroAt(ix+1u,iy,   iz+1u).yzw;
  let c011 = macroAt(ix,   iy+1u,iz+1u).yzw;
  let c111 = macroAt(ix+1u,iy+1u,iz+1u).yzw;

  let fx = frc.x; let fy = frc.y; let fz = frc.z;
  return mix(
    mix(mix(c000,c100,fx), mix(c010,c110,fx), fy),
    mix(mix(c001,c101,fx), mix(c011,c111,fx), fy),
    fz);
}

@compute @workgroup_size(8)
fn advect_particles(@builtin(global_invocation_id) gid: vec3<u32>) {
  let p = gid.x;
  if (p >= N_PAR) { return; }

  // Read current position from the most recent trail slot
  let head     = headBuf[p];
  let curSlot  = head % TRAIL;
  let cur      = trailBuf[p * TRAIL + curSlot];
  var pos      = cur.xyz;

  // RK2 advection
  let v1   = sampleVel(pos);
  let mid  = pos + v1 * pp.dt * 0.5;
  let v2   = sampleVel(mid);
  pos     += v2 * pp.dt;

  // Out-of-bounds → reset to seed
  let nx = pp.nx; let ny = pp.ny; let nz = pp.nz;
  let oob = pos.x < 0.5 || pos.x > nx - 1.5
         || pos.y < 0.5 || pos.y > ny - 1.5
         || pos.z < 0.5 || pos.z > nz - 1.5;
  if (oob) {
    pos = seedBuf[p].xyz;
  }

  // Write new position into next ring-buffer slot
  let newHead = (head + 1u) % TRAIL;
  let spd     = length(v2) / max(pp.uRef, 0.0001);
  trailBuf[p * TRAIL + newHead] = vec4<f32>(pos, spd);
  headBuf[p]                    = newHead;
}
