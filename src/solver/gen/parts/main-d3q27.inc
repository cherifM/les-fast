// ── Main compute ───────────────────────────────────────────────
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

  // ── Pull streaming ────────────────────────────────────────────
  var f: array<f32, 27>;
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
