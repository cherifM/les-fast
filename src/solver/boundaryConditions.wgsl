// ============================================================
//  Boundary conditions – reference WGSL helpers
//  (embedded in lbmD3Q19.wgsl; standalone for readability)
// ============================================================

// Equilibrium inflow distribution for a given wind + turbulence perturbation.
fn applyInflow(q: u32, rho: f32, wind: vec3<f32>, turbulence: vec3<f32>) -> f32 {
  return equilibrium(q, rho, wind + turbulence);
}

// Convective (Sommerfeld) outlet: f(t+1) = f(t) − Cr·(f(t) − f_upstream(t))
// Cr is the Courant number at the outlet (typically ~Ma).
fn applyConvectiveOutlet(current: f32, upstream: f32, cr: f32) -> f32 {
  return current - cr * (current - upstream);
}

// Periodic index wrap.
fn applyPeriodicIndex(i: i32, n: i32) -> i32 {
  if (i < 0)    { return n - 1; }
  if (i >= n)   { return 0; }
  return i;
}

// Half-way bounce-back for a no-slip wall: the incoming direction
// is reflected to its opposite, ensuring zero velocity at the boundary.
fn bounceBack(q: u32, fInCell: array<f32, 19>) -> f32 {
  return fInCell[oppositeDir(q)];
}
