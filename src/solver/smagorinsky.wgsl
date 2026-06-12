// ============================================================
//  Smagorinsky sub-grid-scale model – reference WGSL helpers
//  (embedded in lbmD3Q19.wgsl; standalone for readability)
// ============================================================

// Compute |S̄| = sqrt(2 S_ij S_ij) from full velocity-gradient tensor.
// Caller supplies the 9 components of ∂u_i/∂x_j.
fn strainMagnitude(
  dudx: f32, dudy: f32, dudz: f32,
  dvdx: f32, dvdy: f32, dvdz: f32,
  dwdx: f32, dwdy: f32, dwdz: f32
) -> f32 {
  let s11 = dudx;
  let s22 = dvdy;
  let s33 = dwdz;
  let s12 = 0.5 * (dudy + dvdx);
  let s13 = 0.5 * (dudz + dwdx);
  let s23 = 0.5 * (dvdz + dwdy);

  let twoSijSij =
    2.0 * (s11*s11 + s22*s22 + s33*s33
           + 2.0 * (s12*s12 + s13*s13 + s23*s23));

  return sqrt(max(twoSijSij, 0.0));
}

// ν_t = (Cs · Δ)² · |S̄|
fn smagorinskyViscosity(cs: f32, delta: f32, strain: f32) -> f32 {
  return cs * cs * delta * delta * strain;
}
