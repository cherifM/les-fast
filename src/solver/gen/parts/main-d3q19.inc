// ── Main compute ──────────────────────────────────────────────
@compute @workgroup_size(8, 8, 4)
fn lbm_collide_stream(@builtin(global_invocation_id) gid: vec3<u32>) {
  let nx = u32(params.nx); let ny = u32(params.ny); let nz = u32(params.nz);
  if (gid.x >= nx || gid.y >= ny || gid.z >= nz) { return; }
  let cell = cellIndex(gid.x, gid.y, gid.z);

  // ── Pull streaming (BCs in streamedPop, common-tail) ─────────
  var f: array<f32, 19>;
  for (var q = 0u; q < Q; q++) {
    f[q] = streamedPop(q, i32(gid.x), i32(gid.y), i32(gid.z));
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
