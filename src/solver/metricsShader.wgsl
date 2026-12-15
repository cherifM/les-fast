// metricsShader.wgsl
// Compute disc-averaged velocity, power, and thrust for each turbine.
// One GPU invocation per turbine.
//
// Samples cells on the rotor disc plane (perpendicular to the disc normal,
// which follows wind direction + yaw — matching the actuator in the solvers)
// and averages the disc-normal (axial) velocity component.

struct Params  { nx:f32,ny:f32,nz:f32,dx:f32, dt:f32,windSpeed:f32,wDir:f32,ti:f32,
                 cs:f32,ws:f32,tc:f32,time:f32, yaw:f32,p1:f32,p2:f32,p3:f32, hubH:f32, geoF:f32 };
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
  let nx = i32(params.nx); let ny = i32(params.ny); let nz = i32(params.nz);

  // Disc normal: wind vector rotated by (turbine yaw + global yaw offset) —
  // the same convention as discNorm in the actuator force.
  let a    = radians(params.wDir);
  let wdir = vec2<f32>(-sin(a), -cos(a));
  let yawT = radians(t.yawDeg + params.yaw);
  let dn2  = vec2<f32>(
    wdir.x * cos(yawT) - wdir.y * sin(yawT),
    wdir.x * sin(yawT) + wdir.y * cos(yawT));
  let discNorm = vec3<f32>(dn2.x, dn2.y, 0.0);
  let tangent1 = vec3<f32>(-discNorm.y, discNorm.x, 0.0);
  let tangent2 = vec3<f32>(0.0, 0.0, 1.0);

  let centre = vec3<f32>(t.x, t.y, t.hubH);
  let R2 = t.radius * t.radius;
  let iR = i32(ceil(t.radius));

  var sumU  = 0.0;
  var count = 0u;

  // Sample all cells within the rotor disc in the disc plane
  for (var ia = -iR; ia <= iR; ia = ia + 1) {
    for (var ib = -iR; ib <= iR; ib = ib + 1) {
      let fa = f32(ia); let fb = f32(ib);
      if (fa*fa + fb*fb > R2) { continue; }
      let pos = centre + tangent1 * fa + tangent2 * fb;
      let ix = i32(round(pos.x)); let iy = i32(round(pos.y)); let iz = i32(round(pos.z));
      if (ix < 0 || iy < 0 || iz < 0 || ix >= nx || iy >= ny || iz >= nz) { continue; }
      let cell = u32(iz) * u32(ny) * u32(nx) + u32(iy) * u32(nx) + u32(ix);
      let m    = fluidMacro[cell];
      sumU    += dot(m.yzw, discNorm);   // axial component, not total speed
      count   += 1u;
    }
  }

  let uD  = select(0.0, sumU / f32(count), count > 0u);
  let uDp = max(uD, 0.0);
  let A   = 3.14159 * t.radius * t.radius;
  let cp  = t.ct * 0.70;           // approximate: Cp ≈ Ct*(1-a), a≈0.3
  // Thrust consistent with the applied actuator force: solver uses
  // Ct' = Ct/(1-a)^2 against disc velocity (Shapiro), so report that here.
  let aInd = 0.5 * (1.0 - sqrt(max(1.0 - t.ct, 0.0)));
  let ctPrime = t.ct / max((1.0 - aInd) * (1.0 - aInd), 0.01);
  metricsOut[ti] = Metrics(
    uD,
    0.5 * cp * A * uDp * uDp * uDp,   // power  [lattice units³]
    0.5 * ctPrime * A * uDp * uDp,    // thrust [lattice units²] (applied)
    f32(count)
  );
}
