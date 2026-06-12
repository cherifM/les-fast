// ============================================================
//  Slice renderer – WGSL shader
//  Reads the LBM macro buffer and draws a 2-D slice using a
//  fullscreen quad (6 vertices, no vertex buffer).
//
//  Modes:  0 = |u| / U∞        1 = velocity deficit
//          2 = density          3 = Q-criterion
//          4 = vorticity ω_z
//
//  Axes:   0 = XY (top-down)    1 = XZ (streamwise side)
//          2 = YZ (cross-section)
// ============================================================

struct SolverParams {
  nx:                  f32,
  ny:                  f32,
  nz:                  f32,
  dx:                  f32,

  dt:                  f32,
  windSpeed:           f32,
  windDirectionDeg:    f32,
  turbulenceIntensity: f32,

  smagorinskyCs:       f32,
  wakeStrength:        f32,
  turbineCount:        f32,
  time:                f32,

  yawOffset:           f32,
  pad1: f32, pad2: f32, pad3: f32,
};

struct RenderParams {
  sliceFixed: f32,   // index along the fixed axis
  mode:       f32,   // render mode (see above)
  vMin:       f32,   // colormap lower bound
  vMax:       f32,   // colormap upper bound
  sliceAxis:  f32,   // 0=XY  1=XZ  2=YZ
  pad1: f32, pad2: f32, pad3: f32,
};

@group(0) @binding(0) var<storage, read> macro:        array<vec4<f32>>;
@group(0) @binding(1) var<uniform>       solverParams:  SolverParams;
@group(0) @binding(2) var<uniform>       renderParams:  RenderParams;

// ── Colormaps ─────────────────────────────────────────────────

// Cool-warm diverging map: blue → white → red
fn coolwarm(t: f32) -> vec3<f32> {
  let t2 = clamp(t, 0.0, 1.0);
  let r  = smoothstep(0.35, 1.0, t2);
  let b  = 1.0 - smoothstep(0.0, 0.65, t2);
  let g  = 1.0 - 0.9 * abs(t2 * 2.0 - 1.0);
  return vec3<f32>(r, g, b);
}

// Viridis-like sequential map (low=purple, high=yellow)
fn viridisApprox(t: f32) -> vec3<f32> {
  let t2 = clamp(t, 0.0, 1.0);
  let r  = clamp(-0.4 + 2.4  * t2,                        0.0, 1.0);
  let g  = clamp( 0.05 + 1.5 * t2 - 1.0 * t2 * t2,       0.0, 1.0);
  let b  = clamp( 0.8  - 1.8 * t2 + 0.7 * t2 * t2,       0.0, 1.0);
  return vec3<f32>(r, g, b);
}

// ── Helper: velocity at a clamped macro-buffer index ─────────

fn macroU(xi: i32, yi: i32, zi: i32) -> vec3<f32> {
  let nx = i32(solverParams.nx);
  let ny = i32(solverParams.ny);
  let nz = i32(solverParams.nz);
  let x  = u32(clamp(xi, 0, nx - 1));
  let y  = u32(clamp(yi, 0, ny - 1));
  let z  = u32(clamp(zi, 0, nz - 1));
  return macro[z * u32(nx) * u32(ny) + y * u32(nx) + x].yzw;
}

// ── Q-criterion = 0.5 * (||Ω||² - ||S||²) ───────────────────

fn qCriterion(xi: i32, yi: i32, zi: i32) -> f32 {
  let inv2 = 0.5 / solverParams.dx;

  let uxp = macroU(xi+1, yi,   zi  );  let uxm = macroU(xi-1, yi,   zi  );
  let uyp = macroU(xi,   yi+1, zi  );  let uym = macroU(xi,   yi-1, zi  );
  let uzp = macroU(xi,   yi,   zi+1);  let uzm = macroU(xi,   yi,   zi-1);

  let dudx = (uxp.x - uxm.x) * inv2;
  let dudy = (uyp.x - uym.x) * inv2;
  let dudz = (uzp.x - uzm.x) * inv2;
  let dvdx = (uxp.y - uxm.y) * inv2;
  let dvdy = (uyp.y - uym.y) * inv2;
  let dvdz = (uzp.y - uzm.y) * inv2;
  let dwdx = (uxp.z - uxm.z) * inv2;
  let dwdy = (uyp.z - uym.z) * inv2;
  let dwdz = (uzp.z - uzm.z) * inv2;

  // Symmetric S_ij
  let s12 = 0.5*(dudy + dvdx);
  let s13 = 0.5*(dudz + dwdx);
  let s23 = 0.5*(dvdz + dwdy);
  let sS2 = dudx*dudx + dvdy*dvdy + dwdz*dwdz
            + 2.0*(s12*s12 + s13*s13 + s23*s23);

  // Anti-symmetric Ω_ij
  let om12 = 0.5*(dudy - dvdx);
  let om13 = 0.5*(dudz - dwdx);
  let om23 = 0.5*(dvdz - dwdy);
  let sOm2 = 2.0*(om12*om12 + om13*om13 + om23*om23);

  return 0.5 * (sOm2 - sS2);
}

// ── Z-component of vorticity: ω_z = ∂v/∂x − ∂u/∂y ──────────

fn vorticityZ(xi: i32, yi: i32, zi: i32) -> f32 {
  let inv2 = 0.5 / solverParams.dx;
  let dvdx = (macroU(xi+1, yi,   zi).y - macroU(xi-1, yi,   zi).y) * inv2;
  let dudy = (macroU(xi,   yi+1, zi).x - macroU(xi,   yi-1, zi).x) * inv2;
  return dvdx - dudy;
}

// ── Vertex shader ─────────────────────────────────────────────

struct VertexOut {
  @builtin(position) pos: vec4<f32>,
  @location(0)       uv:  vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VertexOut {
  var xs = array<f32, 6>(-1.0, 1.0,-1.0,-1.0, 1.0, 1.0);
  var ys = array<f32, 6>(-1.0,-1.0, 1.0, 1.0,-1.0, 1.0);
  var out: VertexOut;
  out.pos = vec4<f32>(xs[vi], ys[vi], 0.0, 1.0);
  out.uv  = vec2<f32>(xs[vi] * 0.5 + 0.5, ys[vi] * 0.5 + 0.5);
  return out;
}

// ── Fragment shader ───────────────────────────────────────────

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
  let nx  = u32(solverParams.nx);
  let ny  = u32(solverParams.ny);
  let nz  = u32(solverParams.nz);
  let ax  = u32(renderParams.sliceAxis);
  let fix = u32(renderParams.sliceFixed);

  // ── Map UV → (xi, yi, zi) for the chosen slice orientation ──
  var xi: u32; var yi: u32; var zi: u32;

  if (ax == 0u) {
    // XY horizontal slice: x = screen-x, y = screen-y (flipped), z = fixed
    xi = u32(in.uv.x         * f32(nx));
    yi = u32((1.0 - in.uv.y) * f32(ny));
    zi = fix;
  } else if (ax == 1u) {
    // XZ streamwise side slice: x = screen-x, z = screen-y (flipped), y = fixed
    xi = u32(in.uv.x         * f32(nx));
    yi = fix;
    zi = u32((1.0 - in.uv.y) * f32(nz));
  } else {
    // YZ cross-section: y = screen-x, z = screen-y (flipped), x = fixed
    xi = fix;
    yi = u32(in.uv.x         * f32(ny));
    zi = u32((1.0 - in.uv.y) * f32(nz));
  }

  if (xi >= nx || yi >= ny || zi >= nz) {
    return vec4<f32>(0.01, 0.02, 0.06, 1.0);
  }

  let cell  = zi * nx * ny + yi * nx + xi;
  let m     = macro[cell];
  let rho   = m.x;
  let uVec  = m.yzw;
  let speed = length(uVec);
  let uRef  = max(solverParams.windSpeed, 1e-5);
  let mode  = u32(renderParams.mode);

  var raw: f32;

  if (mode == 0u) {
    raw = speed / uRef;
  } else if (mode == 1u) {
    raw = 1.0 - speed / uRef;             // velocity deficit
  } else if (mode == 2u) {
    raw = (rho - 0.95) * 10.0;            // density deviation
  } else if (mode == 3u) {
    // Q-criterion (lattice units – scale by 1/u²_ref for normalisation)
    let uSq = max(uRef * uRef, 1e-8);
    raw = qCriterion(i32(xi), i32(yi), i32(zi)) / uSq;
  } else {
    // Vorticity ω_z (sign-preserving, normalised by u_ref/dx)
    let scale = max(uRef / solverParams.dx, 1e-8);
    raw = vorticityZ(i32(xi), i32(yi), i32(zi)) / scale;
  }

  let vMin = renderParams.vMin;
  let vMax = renderParams.vMax;
  let t    = (raw - vMin) / max(vMax - vMin, 1e-5);

  // Diverging modes: Q-crit / vorticity / deficit → cool-warm
  // Sequential modes: speed / density → viridis
  var col: vec3<f32>;
  if (mode == 1u || mode == 3u || mode == 4u) {
    col = coolwarm(clamp(t, 0.0, 1.0));
  } else {
    col = viridisApprox(clamp(t, 0.0, 1.0));
  }

  return vec4<f32>(col, 1.0);
}


struct SolverParams {
  nx:                  f32,
  ny:                  f32,
  nz:                  f32,
  dx:                  f32,

  dt:                  f32,
  windSpeed:           f32,
  windDirectionDeg:    f32,
  turbulenceIntensity: f32,

  smagorinskyCs:       f32,
  wakeStrength:        f32,
  turbineCount:        f32,
  time:                f32,
};

struct RenderParams {
  sliceZ: f32,    // z-layer index to visualise
  mode:   f32,    // 0 = speed/U∞  |  1 = velocity deficit  |  2 = density
  vMin:   f32,    // colormap lower bound
  vMax:   f32,    // colormap upper bound
};

@group(0) @binding(0) var<storage, read> macro:        array<vec4<f32>>;
@group(0) @binding(1) var<uniform>       solverParams:  SolverParams;
@group(0) @binding(2) var<uniform>       renderParams:  RenderParams;

// ── Colormaps ─────────────────────────────────────────────────

// Cool-warm diverging map: blue → white → red
fn coolwarm(t: f32) -> vec3<f32> {
  let t2 = clamp(t, 0.0, 1.0);
  let r  = smoothstep(0.35, 1.0, t2);
  let b  = 1.0 - smoothstep(0.0, 0.65, t2);
  let g  = 1.0 - 0.9 * abs(t2 * 2.0 - 1.0);
  return vec3<f32>(r, g, b);
}

// Viridis-like sequential map (low=purple, high=yellow)
fn viridisApprox(t: f32) -> vec3<f32> {
  let t2 = clamp(t, 0.0, 1.0);
  let r  = clamp(-0.4 + 2.4 * t2, 0.0, 1.0);
  let g  = clamp( 0.05 + 1.5 * t2 - 1.0 * t2 * t2, 0.0, 1.0);
  let b  = clamp( 0.8  - 1.8 * t2 + 0.7 * t2 * t2, 0.0, 1.0);
  return vec3<f32>(r, g, b);
}

// ── Vertex shader ─────────────────────────────────────────────

struct VertexOut {
  @builtin(position) pos: vec4<f32>,
  @location(0)       uv:  vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VertexOut {
  // Two triangles covering NDC [-1, 1]²
  var xs = array<f32, 6>(-1.0, 1.0,-1.0,-1.0, 1.0, 1.0);
  var ys = array<f32, 6>(-1.0,-1.0, 1.0, 1.0,-1.0, 1.0);
  var out: VertexOut;
  out.pos = vec4<f32>(xs[vi], ys[vi], 0.0, 1.0);
  out.uv  = vec2<f32>(xs[vi] * 0.5 + 0.5, ys[vi] * 0.5 + 0.5);
  return out;
}

// ── Fragment shader ───────────────────────────────────────────

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
  let nx = u32(solverParams.nx);
  let ny = u32(solverParams.ny);
  let nz = u32(solverParams.nz);

  // Map UV → grid indices (flip Y so +Y is up on screen)
  let xi = u32(in.uv.x               * f32(nx));
  let yi = u32((1.0 - in.uv.y)       * f32(ny));
  let zi = u32(renderParams.sliceZ);

  if (xi >= nx || yi >= ny || zi >= nz) {
    return vec4<f32>(0.01, 0.02, 0.06, 1.0);
  }

  let cell  = zi * nx * ny + yi * nx + xi;
  let m     = macro[cell];          // .x=rho  .yzw=u
  let rho   = m.x;
  let uVec  = m.yzw;
  let speed = length(uVec);

  let uRef  = max(solverParams.windSpeed, 1e-5);
  let mode  = u32(renderParams.mode);
  var raw: f32;

  if (mode == 0u) {
    // Normalised speed
    raw = speed / uRef;
  } else if (mode == 1u) {
    // Velocity deficit  ΔU / U∞
    raw = 1.0 - speed / uRef;
  } else {
    // Density deviation from unity
    raw = (rho - 0.95) * 10.0;
  }

  let vMin = renderParams.vMin;
  let vMax = renderParams.vMax;
  let t    = (raw - vMin) / max(vMax - vMin, 1e-5);

  // Deficit: cool-warm (blue = no deficit, red = strong wake)
  var col: vec3<f32>;
  if (mode == 1u) {
    col = coolwarm(clamp(t, 0.0, 1.0));
  } else {
    col = viridisApprox(clamp(t, 0.0, 1.0));
  }

  return vec4<f32>(col, 1.0);
}
