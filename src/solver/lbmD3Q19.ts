import shaderCode from './lbmD3Q19.wgsl?raw';

// ── Physical → lattice conversion ────────────────────────────
// Target lattice Mach number: Ma_lat ≈ 0.10  (stable, low compressibility)
// u_lat = windSpeedMs × PHYS_TO_LAT
export const PHYS_TO_LAT = 0.01; // 10 m/s → 0.10 lat. vel.

export type SolverParams = {
  nx:                  number;
  ny:                  number;
  nz:                  number;
  dx:                  number;
  dt:                  number;
  windSpeed:           number;   // lattice velocity (use PHYS_TO_LAT)
  windDirectionDeg:    number;
  turbulenceIntensity: number;
  smagorinskyCs:       number;
  wakeStrength:        number;
  yawOffset:           number;
  // Physics add-ons (all optional, default to neutral conditions)
  coriolisF?:          number;   // 2Ω sin(lat) in lattice units (default 0)
  roughness?:          number;   // roughness length z0 in lattice cells (default 0.5)
  stabilityL?:         number;   // Monin-Obukhov length in cells; >0 stable (default 0=neutral)
};

export type Turbine = {
  x:         number;   // lattice index
  y:         number;
  z:         number;   // base z (typically 0)
  radius:    number;   // rotor radius in lattice cells
  hubHeight: number;   // hub-height lattice index
  ct:        number;   // thrust coefficient (0.5–0.9)
  yawDeg:    number;
};

// D3Q19 directions (must match the WGSL shader tables exactly)
const CX = [ 0, 1,-1, 0, 0, 0, 0, 1,-1, 1,-1, 1,-1, 1,-1, 0, 0, 0, 0];
const CY = [ 0, 0, 0, 1,-1, 0, 0, 1,-1,-1, 1, 0, 0, 0, 0, 1,-1, 1,-1];
const CZ = [ 0, 0, 0, 0, 0, 1,-1, 0, 0, 0, 0, 1,-1,-1, 1, 1,-1,-1, 1];
const W  = [
  1/3,
  1/18, 1/18, 1/18, 1/18, 1/18, 1/18,
  1/36, 1/36, 1/36, 1/36, 1/36, 1/36,
  1/36, 1/36, 1/36, 1/36, 1/36, 1/36,
];

export class LbmD3Q19Solver {
  readonly device:   GPUDevice;
  params:            SolverParams;
  readonly turbines: Turbine[];

  // GPU buffers
  fA!:           GPUBuffer;   // distribution function, ping
  fB!:           GPUBuffer;   // distribution function, pong
  macro!:        GPUBuffer;   // (rho, ux, uy, uz) per cell
  paramsBuffer!: GPUBuffer;
  turbineBuffer!:GPUBuffer;

  // Pipeline & bind groups
  private pipeline!:  GPUComputePipeline;
  private bgA!:       GPUBindGroup;   // fA→in, fB→out
  private bgB!:       GPUBindGroup;   // fB→in, fA→out

  ping = true;
  time = 0;

  // Uniform ring: each sub-step writes its own slot so time-dependent forcing
  // advances per step even when steps are batched into one submit.
  // SLOT = minUniformBufferOffsetAlignment (256); RING ≥ max stepsPerFrame (32).
  private static readonly SLOT = 256;
  private static readonly RING = 32;
  private slot = 0;

  constructor(device: GPUDevice, params: SolverParams, turbines: Turbine[]) {
    this.device   = device;
    this.params   = params;
    this.turbines = turbines;
  }

  async initialise() {
    const { nx, ny, nz } = this.params;
    const nCells = nx * ny * nz;
    const Q = 19;

    const storageRW =
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;

    this.fA = this.device.createBuffer({
      label: 'fA',
      size:  nCells * Q * 4,
      usage: storageRW,
    });

    this.fB = this.device.createBuffer({
      label: 'fB',
      size:  nCells * Q * 4,
      usage: storageRW,
    });

    this.macro = this.device.createBuffer({
      label: 'macro',
      size:  nCells * 4 * 4,   // vec4<f32> per cell
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });

    this.paramsBuffer = this.device.createBuffer({
      label: 'solverParams',
      size:  LbmD3Q19Solver.SLOT * LbmD3Q19Solver.RING,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.turbineBuffer = this.device.createBuffer({
      label: 'turbines',
      size:  Math.max(1, this.turbines.length) * 8 * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    this.uploadParams();
    this.uploadTurbines();
    this._initDistributions();
    this._buildPipeline();
  }

  // ── Compute pipeline & bind groups ───────────────────────────

  private _buildPipeline() {
    const shaderModule = this.device.createShaderModule({
      label: 'lbm-shader',
      code:  shaderCode,
    });

    const bgl = this.device.createBindGroupLayout({
      label: 'lbm-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE,
          buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE,
          buffer: { type: 'storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE,
          buffer: { type: 'storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE,
          buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE,
          buffer: { type: 'uniform', hasDynamicOffset: true } },
      ],
    });

    this.pipeline = this.device.createComputePipeline({
      label:  'collide-stream',
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [bgl] }),
      compute: { module: shaderModule, entryPoint: 'lbm_collide_stream' },
    });

    const mkBG = (label: string, fin: GPUBuffer, fout: GPUBuffer) =>
      this.device.createBindGroup({
        label,
        layout: bgl,
        entries: [
          { binding: 0, resource: { buffer: fin            } },
          { binding: 1, resource: { buffer: fout           } },
          { binding: 2, resource: { buffer: this.macro     } },
          { binding: 3, resource: { buffer: this.turbineBuffer } },
          { binding: 4, resource: { buffer: this.paramsBuffer, offset: 0, size: LbmD3Q19Solver.SLOT } },
        ],
      });

    this.bgA = mkBG('bgA (fA→in)', this.fA, this.fB);
    this.bgB = mkBG('bgB (fB→in)', this.fB, this.fA);
  }

  // ── CPU-side equilibrium initialisation ──────────────────────

  private _initDistributions() {
    const { nx, ny, nz, dx, windSpeed, windDirectionDeg } = this.params;
    const Q      = 19;
    const nCells = nx * ny * nz;
    const rad    = windDirectionDeg * Math.PI / 180;
    const data   = new Float32Array(nCells * Q);

    const ti = this.params.turbulenceIntensity;

    for (let iz = 0; iz < nz; iz++) {
      // Power-law vertical profile (α = 0.14)
      const z      = Math.max(iz * dx, 0.5);
      const hubH   = 24 * dx;
      const uScale = windSpeed * Math.pow(z / hubH, 0.14);
      const uxBase = -uScale * Math.sin(rad);
      const uyBase = -uScale * Math.cos(rad);

      // Wall damping for initial perturbations
      const damp = Math.min(iz / 6.0, 1.0);

      for (let iy = 0; iy < ny; iy++) {
        for (let ix = 0; ix < nx; ix++) {
          // Multi-scale sinusoidal seed perturbation (divergence-free approx)
          // Provides the initial vorticity structures for LES to develop
          const k1 = 0.098; const k2 = 0.196; const k3 = 0.524;
          const dux = ti * uScale * damp * (
            Math.sin(k1*iy + k1*iz + 1.1)  * 0.50 +
            Math.sin(k2*iy + k2*iz + 2.3)  * 0.25 +
            Math.sin(k3*iz + k3*iy + 3.7)  * 0.12
          );
          const duy = ti * uScale * damp * (
            Math.sin(k1*iz + k1*iy + 4.2)  * 0.50 +
            Math.sin(k2*iz + k2*iy + 1.5)  * 0.25 +
            Math.sin(k3*iy + k3*iz + 5.1)  * 0.12
          );
          const duz = ti * uScale * 0.3 * damp * (
            Math.sin(k1*iy + 0.7)          * 0.50 +
            Math.sin(k2*iy + k2*iz + 2.9)  * 0.25
          );

          const ux = uxBase + dux;
          const uy = uyBase + duy;
          const uz = duz;
          const uu = ux*ux + uy*uy + uz*uz;

          const cell = iz * ny * nx + iy * nx + ix;
          for (let q = 0; q < Q; q++) {
            const cu = CX[q]*ux + CY[q]*uy + CZ[q]*uz;
            data[cell * Q + q] = W[q] * 1.0 * (1 + 3*cu + 4.5*cu*cu - 1.5*uu);
          }
        }
      }
    }

    this.device.queue.writeBuffer(this.fA, 0, data);
    this.device.queue.writeBuffer(this.fB, 0, data);
  }

  // ── Parameter uploads ─────────────────────────────────────────

  uploadParams(offset = 0) {
    const p    = this.params;
    const data = new Float32Array(16);
    data[ 0] = p.nx;
    data[ 1] = p.ny;
    data[ 2] = p.nz;
    data[ 3] = p.dx;
    data[ 4] = p.dt;
    data[ 5] = p.windSpeed;
    data[ 6] = p.windDirectionDeg;
    data[ 7] = p.turbulenceIntensity;
    data[ 8] = p.smagorinskyCs;
    data[ 9] = p.wakeStrength;
    data[10] = this.turbines.length;
    data[11] = this.time;
    data[12] = p.yawOffset;
    data[13] = p.coriolisF  ?? 0;
    data[14] = p.roughness  ?? 0.5;
    data[15] = p.stabilityL ?? 0;
    this.device.queue.writeBuffer(this.paramsBuffer, 0, data);
  }

  uploadTurbines() {
    if (this.turbines.length === 0) return;
    const data = new Float32Array(this.turbines.length * 8);
    this.turbines.forEach((t, i) => {
      const o = i * 8;
      data[o+0] = t.x;    data[o+1] = t.y;    data[o+2] = t.z;
      data[o+3] = t.radius;
      data[o+4] = t.hubHeight;
      data[o+5] = t.ct;   data[o+6] = t.yawDeg; data[o+7] = 0;
    });
    this.device.queue.writeBuffer(this.turbineBuffer, 0, data);
  }

  updateParams(partial: Partial<SolverParams>) {
    Object.assign(this.params, partial);
    this.uploadParams();
  }

  // ── One simulation step ───────────────────────────────────────

  step(commandEncoder: GPUCommandEncoder) {
    this.time += 1;
    this.uploadParams(); // refresh time (+ any live param changes)

    const { nx, ny, nz } = this.params;
    const pass = commandEncoder.beginComputePass({ label: 'lbm-step' });
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.ping ? this.bgA : this.bgB);
    pass.dispatchWorkgroups(
      Math.ceil(nx / 8),
      Math.ceil(ny / 8),
      Math.ceil(nz / 4),
    );
    pass.end();

    this.ping = !this.ping;
  }
}
