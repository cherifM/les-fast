// ============================================================
//  Synthetic inflow turbulence – reference WGSL helpers
//  (embedded in lbmD3Q19.wgsl; standalone for readability)
// ============================================================

// Low-cost deterministic hash mapped to [0, 1).
fn hash3(p: vec3<f32>) -> f32 {
  let h = dot(p, vec3<f32>(127.1, 311.7, 74.7));
  return fract(sin(h) * 43758.5453123);
}

// Three-component pseudo-random velocity perturbation.
// ti  : turbulence intensity (e.g. 0.08)
// time: current simulation time (lattice steps)
// Returns velocity fluctuation scaled by ti.
fn syntheticTurbulence(pos: vec3<f32>, time: f32, ti: f32) -> vec3<f32> {
  let n1 = hash3(pos * 0.015 + vec3<f32>(time * 0.11, 0.0,       0.0      )) - 0.5;
  let n2 = hash3(pos * 0.031 + vec3<f32>(0.0,          time * 0.07, 0.0    )) - 0.5;
  let n3 = hash3(pos * 0.047 + vec3<f32>(0.0,          0.0,       time * 0.05)) - 0.5;
  return ti * vec3<f32>(n1, n2, n3);
}
