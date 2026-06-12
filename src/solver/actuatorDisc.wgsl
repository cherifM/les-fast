// ============================================================
//  Actuator-Disc model – reference WGSL helper functions
//  (embedded in lbmD3Q19.wgsl; standalone for readability)
// ============================================================

// Gaussian-smeared thrust force at `pos` from a single turbine.
// Returns body force per unit volume in lattice velocity units.
fn actuatorDiscForce(
  pos:       vec3<f32>,
  turbPos:   vec3<f32>,   // turbine hub position (lattice coords)
  radius:    f32,
  ct:        f32,
  windDir:   vec3<f32>,
  localU:    vec3<f32>
) -> vec3<f32> {
  let rel  = pos - turbPos;
  let down = dot(rel, windDir);

  if (down <= 0.0) { return vec3<f32>(0.0); }

  let radial = rel - down * windDir;
  let r      = length(radial);

  // Sigma grows linearly with downstream distance (empirical)
  let sigma  = radius * (0.55 + 0.015 * down / max(radius, 0.001));
  let kernel = exp(-(r * r) / (2.0 * sigma * sigma));

  let speed  = max(length(localU), 0.001);
  let thrust = -0.5 * ct * kernel * speed * speed;

  return thrust * windDir;
}
