// Diagnostics monitor: per-cell population/moment statistics over a strided
// sample of the newest distribution buffer. Atomics accumulate into one
// 32-byte block read back by the CPU.

struct DiagParams {
  nCells: u32,
  stride: u32,
  qCount: u32,
  pad: u32,
};

struct DiagOut {
  // Fixed-point accumulators (storage atomics are i32/u32 only):
  // sumRhoMilli = Σ rho×1000, sumKEScaled = Σ KE×100000
  sumRhoMilli: atomic<u32>,
  sumKEScaled: atomic<u32>,
  maxU2Bits: atomic<u32>,   // bitcast of max |u|^2 (u2 >= 0: bits are monotonic)
  negPops: atomic<u32>,
  nanCells: atomic<u32>,
  negRho: atomic<u32>,
  minRhoBits: atomic<i32>,  // bitcast of min rho (exact while rho >= 0)
  sampled: atomic<u32>,
};

@group(0) @binding(0) var<storage, read> fIn: array<f32>;
@group(0) @binding(1) var<storage, read_write> diag: DiagOut;
@group(0) @binding(2) var<uniform> params: DiagParams;

// Velocity tables between the markers are swapped per solver (Q=19/27) by
// the TS wrapper — see Diagnostics.ts. Default below is D3Q27.
// __TABLES_BEGIN__
fn cxi(q: u32) -> i32 {
  var t = array<i32,27>(
     0,  1,-1, 0, 0, 0, 0,   // rest + 6 faces
     1,-1, 1,-1, 1,-1, 1,-1, 0, 0, 0, 0,  // 12 edges
     1,-1, 1,-1, 1,-1, 1,-1  // 8 corners
  );
  return t[q];
}
fn cyi(q: u32) -> i32 {
  var t = array<i32,27>(
     0, 0, 0, 1,-1, 0, 0,
     1, 1,-1,-1, 0, 0, 0, 0, 1,-1, 1,-1,
     1, 1,-1,-1, 1, 1,-1,-1
  );
  return t[q];
}
fn czi(q: u32) -> i32 {
  var t = array<i32,27>(
     0, 0, 0, 0, 0, 1,-1,
     0, 0, 0, 0, 1, 1,-1,-1, 1, 1,-1,-1,
     1, 1, 1, 1,-1,-1,-1,-1
  );
  return t[q];
}
fn weight(q: u32) -> f32 {
  if (q == 0u) { return 8.0/27.0; }   // rest
  if (q <= 6u)  { return 2.0/27.0; }  // faces
  if (q <= 18u) { return 1.0/54.0; }  // edges
  return 1.0/216.0;                    // corners
}
// __TABLES_END__

@compute @workgroup_size(256)
fn compute_diag(@builtin(global_invocation_id) gid: vec3<u32>) {
  let cell = gid.x * params.stride;
  if (cell >= params.nCells) { return; }

  var rho = 0.0;
  var uv = vec3<f32>(0.0);
  var neg = 0u;
  var bad = false;
  for (var q = 0u; q < params.qCount; q = q + 1u) {
    let fq = fIn[cell * params.qCount + q];
    if (fq < 0.0) { neg = neg + 1u; }
    if (fq != fq || abs(fq) > 1e30) { bad = true; }
    rho += fq;
    uv += fq * vec3<f32>(f32(cxi(q)), f32(cyi(q)), f32(czi(q)));
  }
  if (bad || rho != rho) {
    atomicAdd(&diag.nanCells, 1u);
    atomicAdd(&diag.sampled, 1u);
    return;
  }
  if (rho < 0.0) { atomicAdd(&diag.negRho, 1u); }
  let u = uv / max(rho, 0.001);
  let u2 = dot(u, u);
  if (u2 != u2 || abs(u.x) > 1e30) {
    atomicAdd(&diag.nanCells, 1u);
    atomicAdd(&diag.sampled, 1u);
    return;
  }
  atomicAdd(&diag.sumRhoMilli, u32(rho * 1000.0 + 0.5));
  atomicAdd(&diag.sumKEScaled, u32(0.5 * u2 * 100000.0 + 0.5));
  atomicAdd(&diag.negPops, neg);
  atomicAdd(&diag.sampled, 1u);
  atomicMax(&diag.maxU2Bits, bitcast<u32>(u2));
  atomicMin(&diag.minRhoBits, bitcast<i32>(rho));
}
