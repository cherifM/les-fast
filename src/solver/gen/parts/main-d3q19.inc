// ── Main compute ──────────────────────────────────────────────
@compute @workgroup_size(8, 8, 4)
fn lbm_collide_stream(@builtin(global_invocation_id) gid: vec3<u32>) {
  let nx = u32(params.nx); let ny = u32(params.ny); let nz = u32(params.nz);
  if (gid.x >= nx || gid.y >= ny || gid.z >= nz) { return; }
  let cell = cellIndex(gid.x, gid.y, gid.z);

  // ── Pull streaming (BCs in streamedPop, common-tail) ─────────
  var f: array<f32, 19>;
  let wvMain = windVector();   // hoisted: streamedPop must not recompute sin/cos per population
  for (var q = 0u; q < Q; q++) {
    f[q] = streamedPop(q, i32(gid.x), i32(gid.y), i32(gid.z), wvMain);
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
  let Fvec     = actuatorForce(pos, u) + coriolis + extraForces(gid, u);
  let uHalf    = u + Fvec * (0.5 * params.dt / rho);   // half-force velocity

  // Hou non-equilibrium strain: Pi = Σf·cc − ρ(cs²I + uuᵀ) (analytic
  // equilibrium second moment — no per-population feq evaluations)
  var pxx = 0.0; var pyy = 0.0; var pzz = 0.0;
  var pxy = 0.0; var pxz = 0.0; var pyz = 0.0;
  for (var q = 0u; q < Q; q++) {
    let fq = f[q];
    let cv = vec3<f32>(f32(cxi(q)), f32(cyi(q)), f32(czi(q)));
    pxx += fq * cv.x * cv.x;
    pyy += fq * cv.y * cv.y;
    pzz += fq * cv.z * cv.z;
    pxy += fq * cv.x * cv.y;
    pxz += fq * cv.x * cv.z;
    pyz += fq * cv.y * cv.z;
  }
  pxx -= rho * (1.0 / 3.0 + u.x * u.x);
  pyy -= rho * (1.0 / 3.0 + u.y * u.y);
  pzz -= rho * (1.0 / 3.0 + u.z * u.z);
  pxy -= rho * u.x * u.y;
  pxz -= rho * u.x * u.z;
  pyz -= rho * u.y * u.z;
  let pi2 = pxx * pxx + pyy * pyy + pzz * pzz + 2.0 * (pxy * pxy + pxz * pxz + pyz * pyz);
  // ── Smagorinsky SGS (Hou) ────────────────────────────────────
  let tau   = clamp(tauFromPi2(pi2, rho), 0.60, 1.96);
  let omega = 1.0 / tau;

  // ── BGK collision with Guo forcing + extra bulk-mode relaxation ──
  let trPi = pxx + pyy + pzz;
  // bulkOmega = target total bulk relaxation rate ω_b (0 = baseline ω).
  let bulkCoeff = select(0.0, omega - clamp(params.bulkOmega, 0.55, 1.9), params.bulkOmega > 0.01);
  for (var q = 0u; q < Q; q++) {
    let feq = equilibrium(q, rho, uHalf);
    let ciSq = f32(cxi(q)*cxi(q) + cyi(q)*cyi(q) + czi(q)*czi(q));
    fOut[fIdx(cell, q)] = f[q] - omega * (f[q] - feq)
                        + (1.0 - omega * 0.5) * guoSource(q, u, Fvec)
                        + bulkCoeff * 1.5 * weight(q) * (ciSq - 1.0) * trPi;
  }

  fluidMacro[cell] = vec4<f32>(rho, uHalf.x, uHalf.y, uHalf.z);
}
