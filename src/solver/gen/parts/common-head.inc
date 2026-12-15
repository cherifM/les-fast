struct Params {
  nx: f32, ny: f32, nz: f32, dx: f32,
  dt: f32, windSpeed: f32, windDirectionDeg: f32, turbulenceIntensity: f32,
  smagorinskyCs: f32, wakeStrength: f32, turbineCount: f32, time: f32,
  yawOffset: f32,
  coriolisF:  f32,   // Coriolis parameter f=2Ω sin(lat) in lattice units (≈0 offshore)
  roughness:  f32,   // roughness length z0 in lattice cells (sea ≈ 0.5 cell ≈ 0.005 m)
  stabilityL: f32,   // Monin-Obukhov length (lattice cells): >0 stable, <0 unstable, 0 neutral
  hubHeight:  f32,   // hub/reference height in cells for the log-law profile
  geoForce:   f32,   // geostrophic pressure-gradient accel. along mean wind (lattice)
  bulkOmega:  f32,   // target bulk-mode relaxation ω_b (0 = baseline ω+; lower = higher bulk viscosity)
  spongeDown: f32,   // downstream sponge gain (default 0.03)
  spongeTop:  f32,   // top damping-layer gain (default 0.02)
};
struct Turbine {
  x: f32, y: f32, z: f32, radius: f32,
  hubHeight: f32, ct: f32, yawDeg: f32, pad0: f32,
};

@group(0) @binding(0) var<storage, read>       fIn:        array<f32>;
@group(0) @binding(1) var<storage, read_write> fOut:       array<f32>;
@group(0) @binding(2) var<storage, read_write> fluidMacro: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read>       turbines:   array<Turbine>;
@group(0) @binding(4) var<uniform>             params:     Params;

