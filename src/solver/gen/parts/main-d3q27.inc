// ── Main compute ───────────────────────────────────────────────
@compute @workgroup_size(8, 8, 4)
fn lbm_collide_stream(@builtin(global_invocation_id) gid: vec3<u32>) {
  let nx = u32(params.nx); let ny = u32(params.ny); let nz = u32(params.nz);
  if (gid.x >= nx || gid.y >= ny || gid.z >= nz) { return; }
  let cell = cellIndex(gid.x, gid.y, gid.z);

  // ── Pull streaming (BCs in streamedPop, common-tail) ─────────
  var f: array<f32, 27>;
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
  // Coriolis: F = f_cor * (uy, -ux, 0) — Ekman spiral, veers wind right (NH)
  let fCor     = params.coriolisF;
  let coriolis = vec3<f32>(fCor * u.y, -fCor * u.x, 0.0);
  let Fvec     = actuatorForce(pos, u) + coriolis;
  let uHalf    = u + Fvec * (0.5 * params.dt / rho);   // half-force velocity

  // ── Smagorinsky SGS → ω+ ─────────────────────────────────────
  let SM     = computeStrainMag(gid);
  // Clamp τ+ first, then derive ω- from the clamped value so the pair
  // satisfies Λ = (τ+−½)(τ−−½) = 3/16 exactly at every cell.
  let tauP   = clamp(smagorinskyTau(SM), 0.60, 1.96);
  let omegaP = 1.0 / tauP;
  let tauM   = 0.5 + 3.0 / (16.0 * max(tauP - 0.5, 0.02));
  let omegaM = 1.0 / tauM;

  // ── TRT collision with Guo forcing (split into ± modes) ──────
  for (var q = 0u; q < Q; q++) {
    let qi    = oppositeDir(q);
    let feqQ  = equilibrium(q,  rho, uHalf);
    let feqI  = equilibrium(qi, rho, uHalf);
    let fS    = (f[q] + f[qi]) * 0.5;
    let fA    = (f[q] - f[qi]) * 0.5;
    let feS   = (feqQ + feqI) * 0.5;
    let feA   = (feqQ - feqI) * 0.5;
    let g     = guoSource(q, u, Fvec);
    let gi    = guoSource(qi, u, Fvec);
    let gS    = (g + gi) * 0.5;
    let gA    = (g - gi) * 0.5;
    fOut[fIdx(cell, q)] = f[q]
      - omegaP * (fS - feS)
      - omegaM * (fA - feA)
      + (1.0 - omegaP * 0.5) * gS
      + (1.0 - omegaM * 0.5) * gA;
  }

  fluidMacro[cell] = vec4<f32>(rho, uHalf.x, uHalf.y, uHalf.z);
}
