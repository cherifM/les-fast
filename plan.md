
## Plan  

Instead of the current particle-only wake visualisation, the app should become a **WebGPU-ready LBM/LES workbench**:

```text
src/
  solver/
    lbmD3Q19.ts
    lbmD3Q19.wgsl
    smagorinsky.wgsl
    actuatorDisc.wgsl
    boundaryConditions.wgsl
    inflowTurbulence.wgsl
  render/
    volumeRenderer.ts
    turbineRenderer.ts
    wakeIsoSurfaces.ts
  app/
    OffshoreWindFarmLab.tsx
```

The important point: for the browser prototype, I would start with a **live D2Q9 slice** or **quasi-3D stacked slices**, then migrate the same structure to **D3Q19/D3Q27**. This avoids trying to force a full offshore LES into a single HTML/React page while still building the correct solver architecture.

***

## Core time-step loop

```ts
for each time step:
  compute macroscopic rho, u
  apply actuator-disc or actuator-line body force
  compute SGS viscosity
  collide
  stream
  apply boundaries
  inject turbulent inflow
  render velocity deficit / Q-criterion / vorticity / smoke tracers
```

For your wind-farm case, I would make **LBM the primary GPU solver**, not a classical pressure-projection Navier–Stokes solver, because the memory access pattern is more GPU-friendly and avoids a costly global pressure Poisson solve.

***

## `solver/lbmD3Q19.ts`

```ts
export type SolverParams = {
  nx: number;
  ny: number;
  nz: number;
  dx: number;
  dt: number;
  windSpeed: number;
  windDirectionDeg: number;
  turbulenceIntensity: number;
  smagorinskyCs: number;
  wakeStrength: number;
};

export type Turbine = {
  x: number;
  y: number;
  z: number;
  radius: number;
  hubHeight: number;
  ct: number;
  yawDeg: number;
};

export class LbmD3Q19Solver {
  device: GPUDevice;
  params: SolverParams;
  turbines: Turbine[];

  fA!: GPUBuffer;
  fB!: GPUBuffer;
  macro!: GPUBuffer;
  turbineBuffer!: GPUBuffer;
  paramsBuffer!: GPUBuffer;

  collideStreamPipeline!: GPUComputePipeline;
  boundaryPipeline!: GPUComputePipeline;
  inflowPipeline!: GPUComputePipeline;

  bindGroupA!: GPUBindGroup;
  bindGroupB!: GPUBindGroup;

  ping = true;

  constructor(device: GPUDevice, params: SolverParams, turbines: Turbine[]) {
    this.device = device;
    this.params = params;
    this.turbines = turbines;
  }

  async initialise() {
    const nCells = this.params.nx * this.params.ny * this.params.nz;
    const q = 19;

    this.fA = this.device.createBuffer({
      size: nCells * q * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    this.fB = this.device.createBuffer({
      size: nCells * q * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });

    this.macro = this.device.createBuffer({
      size: nCells * 4 * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });

    this.paramsBuffer = this.device.createBuffer({
      size: 256,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.turbineBuffer = this.device.createBuffer({
      size: Math.max(1, this.turbines.length) * 8 * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    this.uploadParams();
    this.uploadTurbines();
  }

  uploadParams() {
    const p = this.params;
    const data = new Float32Array([
      p.nx, p.ny, p.nz, p.dx,
      p.dt, p.windSpeed, p.windDirectionDeg, p.turbulenceIntensity,
      p.smagorinskyCs, p.wakeStrength, this.turbines.length, 0,
    ]);

    this.device.queue.writeBuffer(this.paramsBuffer, 0, data);
  }

  uploadTurbines() {
    const data = new Float32Array(this.turbines.length * 8);

    this.turbines.forEach((t, i) => {
      const o = i * 8;
      data[o + 0] = t.x;
      data[o + 1] = t.y;
      data[o + 2] = t.z;
      data[o + 3] = t.radius;
      data[o + 4] = t.hubHeight;
      data[o + 5] = t.ct;
      data[o + 6] = t.yawDeg;
      data[o + 7] = 0;
    });

    this.device.queue.writeBuffer(this.turbineBuffer, 0, data);
  }

  step(commandEncoder: GPUCommandEncoder) {
    const pass = commandEncoder.beginComputePass();

    pass.setPipeline(this.collideStreamPipeline);
    pass.setBindGroup(0, this.ping ? this.bindGroupA : this.bindGroupB);

    pass.dispatchWorkgroups(
      Math.ceil(this.params.nx / 8),
      Math.ceil(this.params.ny / 8),
      Math.ceil(this.params.nz / 4),
    );

    pass.end();

    this.ping = !this.ping;
  }
}
```

***

## `solver/lbmD3Q19.wgsl`

```wgsl
struct Params {
  nx: f32,
  ny: f32,
  nz: f32,
  dx: f32,

  dt: f32,
  windSpeed: f32,
  windDirectionDeg: f32,
  turbulenceIntensity: f32,

  smagorinskyCs: f32,
  wakeStrength: f32,
  turbineCount: f32,
  pad0: f32,
};

struct Turbine {
  x: f32,
  y: f32,
  z: f32,
  radius: f32,
  hubHeight: f32,
  ct: f32,
  yawDeg: f32,
  pad0: f32,
};

@group(0) @binding(0) var<storage, read> fIn: array<f32>;
@group(0) @binding(1) var<storage, read_write> fOut: array<f32>;
@group(0) @binding(2) var<storage, read_write> macro: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> turbines: array<Turbine>;
@group(0) @binding(4) var<uniform> params: Params;

const Q: u32 = 19u;

fn cellIndex(x: u32, y: u32, z: u32) -> u32 {
  return z * u32(params.nx) * u32(params.ny) + y * u32(params.nx) + x;
}

fn fIndex(cell: u32, q: u32) -> u32 {
  return cell * Q + q;
}

fn c(q: u32) -> vec3<i32> {
  let dirs = array<vec3<i32>, 19>(
    vec3<i32>( 0, 0, 0),
    vec3<i32>( 1, 0, 0), vec3<i32>(-1, 0, 0),
    vec3<i32>( 0, 1, 0), vec3<i32>( 0,-1, 0),
    vec3<i32>( 0, 0, 1), vec3<i32>( 0, 0,-1),
    vec3<i32>( 1, 1, 0), vec3<i32>(-1,-1, 0),
    vec3<i32>( 1,-1, 0), vec3<i32>(-1, 1, 0),
    vec3<i32>( 1, 0, 1), vec3<i32>(-1, 0,-1),
    vec3<i32>( 1, 0,-1), vec3<i32>(-1, 0, 1),
    vec3<i32>( 0, 1, 1), vec3<i32>( 0,-1,-1),
    vec3<i32>( 0, 1,-1), vec3<i32>( 0,-1, 1)
  );

  return dirs[q];
}

fn weight(q: u32) -> f32 {
  if (q == 0u) {
    return 1.0 / 3.0;
  }

  if (q <= 6u) {
    return 1.0 / 18.0;
  }

  return 1.0 / 36.0;
}

fn equilibrium(q: u32, rho: f32, u: vec3<f32>) -> f32 {
  let cq = vec3<f32>(c(q));
  let cu = dot(cq, u);
  let uu = dot(u, u);

  return weight(q) * rho * (
    1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * uu
  );
}

fn windVector() -> vec3<f32> {
  let a = radians(params.windDirectionDeg);
  return normalize(vec3<f32>(sin(a), cos(a), 0.0));
}

fn actuatorForce(pos: vec3<f32>, u: vec3<f32>) -> vec3<f32> {
  let wdir = windVector();
  var force = vec3<f32>(0.0);

  for (var i = 0u; i < u32(params.turbineCount); i = i + 1u) {
    let t = turbines[i];
    let centre = vec3<f32>(t.x, t.y, t.hubHeight);

    let rel = pos - centre;
    let down = dot(rel, wdir);

    if (down <= 0.0) {
      continue;
    }

    let radialVec = rel - down * wdir;
    let r = length(radialVec);

    let sigma = t.radius * (0.55 + 0.015 * down / max(t.radius, 0.001));
    let kernel = exp(-(r * r) / (2.0 * sigma * sigma));

    let speed = length(u);
    let thrust = -0.5 * t.ct * params.wakeStrength * kernel * speed * speed;

    force += thrust * wdir;
  }

  return force;
}

fn smagorinskyTau(baseTau: f32, strainMagnitude: f32) -> f32 {
  let cs = params.smagorinskyCs;
  let delta = params.dx;
  let nuSgs = cs * cs * delta * delta * strainMagnitude;
  return baseTau + 3.0 * nuSgs;
}

@compute @workgroup_size(8, 8, 4)
fn lbm_collide_stream(@builtin(global_invocation_id) gid: vec3<u32>) {
  let nx = u32(params.nx);
  let ny = u32(params.ny);
  let nz = u32(params.nz);

  if (gid.x >= nx || gid.y >= ny || gid.z >= nz) {
    return;
  }

  let cell = cellIndex(gid.x, gid.y, gid.z);

  var rho = 0.0;
  var u = vec3<f32>(0.0);

  for (var q = 0u; q < Q; q = q + 1u) {
    let fq = fIn[fIndex(cell, q)];
    rho += fq;
    u += fq * vec3<f32>(c(q));
  }

  rho = max(rho, 0.001);
  u = u / rho;

  let pos = vec3<f32>(
    f32(gid.x) * params.dx,
    f32(gid.y) * params.dx,
    f32(gid.z) * params.dx
  );

  let bodyForce = actuatorForce(pos, u);
  u += params.dt * bodyForce / rho;

  // Placeholder strain. Production version should use neighbour velocity gradients.
  let strainMagnitude = length(bodyForce) * 0.1;

  let baseTau = 0.56;
  let tauEff = smagorinskyTau(baseTau, strainMagnitude);
  let omega = clamp(1.0 / tauEff, 0.55, 1.95);

  for (var q = 0u; q < Q; q = q + 1u) {
    let feq = equilibrium(q, rho, u);
    let post = fIn[fIndex(cell, q)] - omega * (fIn[fIndex(cell, q)] - feq);

    let cq = c(q);
    let xn = i32(gid.x) + cq.x;
    let yn = i32(gid.y) + cq.y;
    let zn = i32(gid.z) + cq.z;

    if (
      xn >= 0 &&
      yn >= 0 &&
      zn >= 0 &&
      xn < i32(nx) &&
      yn < i32(ny) &&
      zn < i32(nz)
    ) {
      let nextCell = cellIndex(u32(xn), u32(yn), u32(zn));
      fOut[fIndex(nextCell, q)] = post;
    }
  }

  macro[cell] = vec4<f32>(rho, u.x, u.y, u.z);
}
```

***

## `solver/actuatorDisc.wgsl`

```wgsl
fn actuatorDiscForce(
  pos: vec3<f32>,
  turbinePos: vec3<f32>,
  radius: f32,
  ct: f32,
  windDir: vec3<f32>,
  localU: vec3<f32>
) -> vec3<f32> {
  let rel = pos - turbinePos;
  let down = dot(rel, windDir);

  if (down <= 0.0) {
    return vec3<f32>(0.0);
  }

  let radial = rel - down * windDir;
  let r = length(radial);

  let sigma = radius * (0.55 + 0.015 * down / max(radius, 0.001));
  let kernel = exp(-(r * r) / (2.0 * sigma * sigma));

  let speed = max(length(localU), 0.001);
  let thrust = -0.5 * ct * kernel * speed * speed;

  return thrust * windDir;
}
```

***

## `solver/smagorinsky.wgsl`

```wgsl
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
    2.0 * (
      s11 * s11 +
      s22 * s22 +
      s33 * s33 +
      2.0 * (s12 * s12 + s13 * s13 + s23 * s23)
    );

  return sqrt(max(twoSijSij, 0.0));
}

fn smagorinskyViscosity(cs: f32, delta: f32, strain: f32) -> f32 {
  return cs * cs * delta * delta * strain;
}
```

***

## `solver/boundaryConditions.wgsl`

```wgsl
fn applyInflow(
  gid: vec3<u32>,
  q: u32,
  rho: f32,
  wind: vec3<f32>,
  turbulence: vec3<f32>
) -> f32 {
  let u = wind + turbulence;
  return equilibrium(q, rho, u);
}

fn applyConvectiveOutlet(
  current: f32,
  upstream: f32,
  cfl: f32
) -> f32 {
  return current - cfl * (current - upstream);
}

fn applyPeriodicIndex(i: i32, n: i32) -> i32 {
  if (i < 0) {
    return n - 1;
  }

  if (i >= n) {
    return 0;
  }

  return i;
}
```

***

## `solver/inflowTurbulence.wgsl`

```wgsl
fn hash3(p: vec3<f32>) -> f32 {
  let h = dot(p, vec3<f32>(127.1, 311.7, 74.7));
  return fract(sin(h) * 43758.5453123);
}

fn syntheticTurbulence(
  pos: vec3<f32>,
  time: f32,
  ti: f32
) -> vec3<f32> {
  let n1 = hash3(pos * 0.015 + vec3<f32>(time * 0.11, 0.0, 0.0));
  let n2 = hash3(pos * 0.031 + vec3<f32>(0.0, time * 0.07, 0.0));
  let n3 = hash3(pos * 0.047 + vec3<f32>(0.0, 0.0, time * 0.05));

  return ti * vec3<f32>(
    n1 - 0.5,
    n2 - 0.5,
    n3 - 0.5
  );
}
```

***

## `render/volumeRenderer.ts`

```ts
export class VolumeRenderer {
  device: GPUDevice;
  context: GPUCanvasContext;

  constructor(device: GPUDevice, context: GPUCanvasContext) {
    this.device = device;
    this.context = context;
  }

  render(commandEncoder: GPUCommandEncoder, macroBuffer: GPUBuffer) {
    // Production:
    // 1. sample macroBuffer
    // 2. compute velocity deficit / vorticity / Q criterion
    // 3. render volume slices or ray-marched density
    // 4. composite smoke tracers and turbine geometry
  }
}
```

***

## `render/turbineRenderer.ts`

```ts
export class TurbineRenderer {
  drawTurbines(
    commandEncoder: GPUCommandEncoder,
    turbines: {
      x: number;
      y: number;
      z: number;
      radius: number;
      yawDeg: number;
    }[],
    time: number,
  ) {
    // Production:
    // render tower, nacelle, rotor disc and rotating blades.
    // For actuator-line visualisation, draw blade paths and tip-vortex emitters.
  }
}
```

***

## `render/wakeIsoSurfaces.ts`

```ts
export class WakeIsoSurfaceRenderer {
  renderQCriterion(commandEncoder: GPUCommandEncoder, macroBuffer: GPUBuffer) {
    // Production:
    // 1. compute velocity gradients
    // 2. compute Q = 0.5 * (||Omega||² - ||S||²)
    // 3. threshold into iso-surface particles / marching cubes / volume texture
  }

  renderVelocityDeficit(commandEncoder: GPUCommandEncoder, macroBuffer: GPUBuffer) {
    // Production:
    // render 1 - U / U_inflow as semi-transparent wake volume.
  }
}
```

***

## `app/OffshoreWindFarmLab.tsx`

```tsx
import React, { useEffect, useRef, useState } from "react";
import { LbmD3Q19Solver } from "../solver/lbmD3Q19";
import { VolumeRenderer } from "../render/volumeRenderer";

export default function OffshoreWindFarmLab() {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const solverRef = useRef<LbmD3Q19Solver | null>(null);
  const rendererRef = useRef<VolumeRenderer | null>(null);

  const [running, setRunning] = useState(true);
  const [windDirectionDeg, setWindDirectionDeg] = useState(245);
  const [windSpeed, setWindSpeed] = useState(10);
  const [ti, setTi] = useState(0.08);
  const [cs, setCs] = useState(0.17);

  useEffect(() => {
    let frame = 0;
    let device: GPUDevice;
    let context: GPUCanvasContext;

    async function init() {
      if (!navigator.gpu || !canvasRef.current) {
        console.warn("WebGPU is not available in this browser.");
        return;
      }

      const adapter = await navigator.gpu.requestAdapter();
      if (!adapter) return;

      device = await adapter.requestDevice();
      context = canvasRef.current.getContext("webgpu") as GPUCanvasContext;

      const format = navigator.gpu.getPreferredCanvasFormat();

      context.configure({
        device,
        format,
        alphaMode: "opaque",
      });

      const solver = new LbmD3Q19Solver(
        device,
        {
          nx: 128,
          ny: 96,
          nz: 48,
          dx: 1,
          dt: 1,
          windSpeed,
          windDirectionDeg,
          turbulenceIntensity: ti,
          smagorinskyCs: cs,
          wakeStrength: 0.72,
        },
        [
          { x: 40, y: 30, z: 0, radius: 6, hubHeight: 24, ct: 0.78, yawDeg: 0 },
          { x: 70, y: 38, z: 0, radius: 6, hubHeight: 24, ct: 0.78, yawDeg: 0 },
          { x: 100, y: 46, z: 0, radius: 6, hubHeight: 24, ct: 0.78, yawDeg: 0 },
        ],
      );

      await solver.initialise();

      solverRef.current = solver;
      rendererRef.current = new VolumeRenderer(device, context);

      requestAnimationFrame(loop);
    }

    function loop() {
      frame++;

      if (running && solverRef.current && rendererRef.current) {
        const encoder = device.createCommandEncoder();

        solverRef.current.step(encoder);
        rendererRef.current.render(encoder, solverRef.current.macro);

        device.queue.submit([encoder.finish()]);
      }

      requestAnimationFrame(loop);
    }

    init();
  }, []);

  return (
    <div className="w-full h-screen bg-slate-950 text-white">
      <canvas ref={canvasRef} className="w-full h-full" />

      <div className="absolute left-4 top-4 rounded-2xl bg-black/50 p-4 backdrop-blur">
        <h1 className="text-xl font-semibold">Offshore WebGPU LES Lab</h1>
        <p className="text-sm text-slate-300">
          D3Q19 LBM + SGS + actuator-disc wind-farm solver scaffold
        </p>

        <button onClick={() => setRunning(!running)}>
          {running ? "Pause" : "Run"}
        </button>
      </div>
    </div>
  );
}
```

***

## My practical recommendation

please mmediate upgrade is:

1. keep the current turbine/offshore UI,
2. replace the pure particle wake with a **small live LBM compute slice**,
3. add a **WGSL kernel preview panel**,
4. use that as the bridge towards a real `src/solver` file split.

If you want, I can retry updating the open page in the next message with the full interactive version.


