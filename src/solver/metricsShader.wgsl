// metricsShader.wgsl
// Compute disc-averaged velocity, power, and thrust for each turbine.
// One GPU invocation per turbine.

struct Params  { nx:f32,ny:f32,nz:f32,dx:f32, dt:f32,windSpeed:f32,wDir:f32,ti:f32,
                 cs:f32,ws:f32,tc:f32,time:f32, yaw:f32,p1:f32,p2:f32,p3:f32 };
struct Turbine { x:f32,y:f32,z:f32,radius:f32, hubH:f32,ct:f32,yawDeg:f32,pad:f32 };
struct Metrics { uDisc:f32, power:f32, thrust:f32, count:f32 };

@group(0) @binding(0) var<storage,read>       fluidMacro:  array<vec4<f32>>;
@group(0) @binding(1) var<storage,read>       turbines:    array<Turbine>;
@group(0) @binding(2) var<storage,read_write> metricsOut:  array<Metrics>;
@group(0) @binding(3) var<uniform>            params:      Params;

@compute @workgroup_size(1)
fn compute_metrics(@builtin(global_invocation_id) gid: vec3<u32>) {
  let ti = gid.x;
  if (ti >= u32(params.tc)) { return; }
  let t  = turbines[ti];
  let nx = u32(params.nx); let ny = u32(params.ny);
  let iz = u32(clamp(t.hubH, 0.0, params.nz - 1.0));
  let R2 = t.radius * t.radius;

  var sumU  = 0.0;
  var count = 0u;

  // Sample all cells within the rotor disc in the hub-height plane
  let xMin = u32(max(t.x - t.radius - 2.0, 0.0));
  let xMax = u32(min(t.x + t.radius + 2.0, params.nx - 1.0));
  let yMin = u32(max(t.y - t.radius - 2.0, 0.0));
  let yMax = u32(min(t.y + t.radius + 2.0, params.ny - 1.0));

  for (var iy = yMin; iy <= yMax; iy++) {
    for (var ix = xMin; ix <= xMax; ix++) {
      let dx_ = f32(ix) - t.x;
      let dy_ = f32(iy) - t.y;
      if (dx_*dx_ + dy_*dy_ <= R2) {
        let cell = iz * ny * nx + iy * nx + ix;
        let m    = fluidMacro[cell];
        sumU    += length(m.yzw);
        count   += 1u;
      }
    }
  }

  let uD  = select(0.0, sumU / f32(count), count > 0u);
  let A   = 3.14159 * t.radius * t.radius;
  let cp  = t.ct * 0.70;           // approximate: Cp ≈ Ct*(1-a), a≈0.3
  metricsOut[ti] = Metrics(
    uD,
    0.5 * cp * A * uD * uD * uD,   // power  [lattice units³]
    0.5 * t.ct * A * uD * uD,      // thrust [lattice units²]
    f32(count)
  );
}
