import shaderCode from './lbmD3Q27.wgsl?raw';
export {
  PHYS_TO_LAT,
  inflowProfileScale,
  type SolverParams,
  type Turbine,
  type StepTimestamps,
} from './lbmD3Q19';
import {
  inflowProfileScale,
  effectiveRoughness,
  farmWakeDeficit,
  MAX_TURBINES,
  type StepTimestamps,
} from './lbmD3Q19';

export { CX as D3Q27_CX, CY as D3Q27_CY, CZ as D3Q27_CZ };
// D3Q27 velocity tables — must match lbmD3Q27.wgsl exactly
const Q = 27;
const CX = [
  0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1,
];
const CY = [
  0, 0, 0, 1, -1, 0, 0, 1, 1, -1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1, -1,
];
const CZ = [
  0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, 1, -1, -1, 1, 1, -1, -1, 1, 1, 1, 1, -1, -1, -1, -1,
];
const W27 = [
  8 / 27,
  2 / 27,
  2 / 27,
  2 / 27,
  2 / 27,
  2 / 27,
  2 / 27, // 6 faces
  1 / 54,
  1 / 54,
  1 / 54,
  1 / 54,
  1 / 54,
  1 / 54,
  1 / 54,
  1 / 54,
  1 / 54,
  1 / 54,
  1 / 54,
  1 / 54, // 12 edges
  1 / 216,
  1 / 216,
  1 / 216,
  1 / 216,
  1 / 216,
  1 / 216,
  1 / 216,
  1 / 216, // 8 corners
];

import type { SolverParams, Turbine } from './lbmD3Q19';

export class LbmD3Q27Solver {
  readonly device: GPUDevice;
  params: SolverParams;
  readonly turbines: Turbine[];

  fA!: GPUBuffer;
  fB!: GPUBuffer;
  macro!: GPUBuffer;
  paramsBuffer!: GPUBuffer;
  turbineBuffer!: GPUBuffer;

  private pipeline!: GPUComputePipeline;
  private bgA!: GPUBindGroup;
  private bgB!: GPUBindGroup;

  ping = true;
  time = 0;

  // Uniform ring: each sub-step in a frame writes its own slot so the
  // time-dependent forcing (rotor azimuth, inflow turbulence) advances per
  // step even when many steps are batched into one command submit.
  // SLOT = minUniformBufferOffsetAlignment (256); RING ≥ max stepsPerFrame (32).
  private static readonly SLOT = 256;
  private static readonly RING = 32;
  private slot = 0;

  constructor(device: GPUDevice, params: SolverParams, turbines: Turbine[]) {
    if (params.dx !== 1 || params.dt !== 1) {
      throw new Error(`LbmD3Q27Solver requires dx=dt=1 (got dx=${params.dx}, dt=${params.dt})`);
    }
    if (params.nx < 2 || params.ny < 2 || params.nz < 2) {
      throw new Error(
        `LbmD3Q27Solver requires nx,ny,nz >= 2 (got ${params.nx}×${params.ny}×${params.nz})`,
      );
    }
    this.device = device;
    this.params = params;
    this.turbines = turbines;
  }

  /** Free all GPU buffers owned by this solver. Safe to call more than once. */
  destroy() {
    for (const b of [this.fA, this.fB, this.macro, this.paramsBuffer, this.turbineBuffer]) {
      try {
        b?.destroy();
      } catch {
        /* already destroyed */
      }
    }
  }

  async initialise() {
    const { nx, ny, nz } = this.params;
    const nCells = nx * ny * nz;
    const needBytes = nCells * Q * 4;
    if (
      needBytes > this.device.limits.maxStorageBufferBindingSize ||
      needBytes > this.device.limits.maxBufferSize
    ) {
      throw new Error(
        `Domain ${nx}×${ny}×${nz} needs ${Math.round(needBytes / 1e6)} MB per distribution buffer, ` +
          `exceeding this GPU's limit of ${Math.round(this.device.limits.maxStorageBufferBindingSize / 1e6)} MB. ` +
          'Choose a smaller domain or the D3Q19 solver.',
      );
    }
    const storageRW = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;

    this.fA = this.device.createBuffer({ label: 'fA-27', size: nCells * Q * 4, usage: storageRW });
    this.fB = this.device.createBuffer({ label: 'fB-27', size: nCells * Q * 4, usage: storageRW });
    this.macro = this.device.createBuffer({
      label: 'macro-27',
      size: nCells * 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    this.paramsBuffer = this.device.createBuffer({
      label: 'solverParams-27',
      size: LbmD3Q27Solver.SLOT * LbmD3Q27Solver.RING,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.turbineBuffer = this.device.createBuffer({
      label: 'turbines-27',
      size: Math.max(MAX_TURBINES, this.turbines.length) * 32,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    this.uploadParams();
    this.uploadTurbines();
    this._initDistributions();

    const mod = this.device.createShaderModule({ label: 'lbm27-shader', code: shaderCode });
    const info = await mod.getCompilationInfo();
    const errors = info.messages.filter((m) => m.type === 'error');
    if (errors.length)
      throw new Error(`D3Q27 shader error: ${errors[0].message} (line ${errors[0].lineNum})`);

    const bgl = this.device.createBindGroupLayout({
      label: 'lbm27-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        {
          binding: 4,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: 'uniform', hasDynamicOffset: true },
        },
      ],
    });
    this.pipeline = this.device.createComputePipeline({
      label: 'collide-stream-27',
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [bgl] }),
      compute: { module: mod, entryPoint: 'lbm_collide_stream' },
    });
    const mkBG = (label: string, fin: GPUBuffer, fout: GPUBuffer) =>
      this.device.createBindGroup({
        label,
        layout: bgl,
        entries: [
          { binding: 0, resource: { buffer: fin } },
          { binding: 1, resource: { buffer: fout } },
          { binding: 2, resource: { buffer: this.macro } },
          { binding: 3, resource: { buffer: this.turbineBuffer } },
          {
            binding: 4,
            resource: { buffer: this.paramsBuffer, offset: 0, size: LbmD3Q27Solver.SLOT },
          },
        ],
      });
    this.bgA = mkBG('bgA-27', this.fA, this.fB);
    this.bgB = mkBG('bgB-27', this.fB, this.fA);
  }

  private _initDistributions() {
    const { nx, ny, nz, dx, windSpeed, windDirectionDeg, turbulenceIntensity: ti } = this.params;
    const rad = (windDirectionDeg * Math.PI) / 180;
    const data = new Float32Array(nx * ny * nz * Q);

    const hubCells = this.params.hubHeight ?? nz * 0.5;
    const z0 = effectiveRoughness(this.params);
    const L = this.params.stabilityL ?? 0;
    for (let iz = 0; iz < nz; iz++) {
      // Same log-law + stability profile the WGSL inflow imposes (no spin-up shock)
      const uScale = windSpeed * inflowProfileScale(iz * dx, hubCells, z0, L);
      const uxBase = -uScale * Math.sin(rad);
      const uyBase = -uScale * Math.cos(rad);
      const damp = Math.min(iz / 6.0, 1.0);

      for (let iy = 0; iy < ny; iy++) {
        for (let ix = 0; ix < nx; ix++) {
          const k1 = 0.098,
            k2 = 0.196,
            k3 = 0.524;
          const dux =
            ti *
            uScale *
            damp *
            (Math.sin(k1 * iy + k1 * iz + 1.1) * 0.5 +
              Math.sin(k2 * iy + k2 * iz + 2.3) * 0.25 +
              Math.sin(k3 * iz + k3 * iy + 3.7) * 0.12);
          const duy =
            ti *
            uScale *
            damp *
            (Math.sin(k1 * iz + k1 * iy + 4.2) * 0.5 +
              Math.sin(k2 * iz + k2 * iy + 1.5) * 0.25 +
              Math.sin(k3 * iy + k3 * iz + 5.1) * 0.12);
          const duz =
            ti *
            uScale *
            0.3 *
            damp *
            (Math.sin(k1 * iy + 0.7) * 0.5 + Math.sin(k2 * iy + k2 * iz + 2.9) * 0.25);

          let ux = uxBase + dux,
            uy = uyBase + duy;
          const uz = duz;
          // Smart init: pre-developed Gaussian wakes (see lbmD3Q19.ts).
          if (this.turbines.length > 0) {
            const def = farmWakeDeficit(ix, iy, iz, this.turbines, windDirectionDeg);
            if (def > 0) {
              const axial = ux * -Math.sin(rad) + uy * -Math.cos(rad);
              ux -= def * axial * -Math.sin(rad);
              uy -= def * axial * -Math.cos(rad);
            }
          }
          const uu = ux * ux + uy * uy + uz * uz;
          const cell = (iz * ny * nx + iy * nx + ix) * Q;
          for (let q = 0; q < Q; q++) {
            const cu = CX[q] * ux + CY[q] * uy + CZ[q] * uz;
            data[cell + q] = W27[q] * (1 + 3 * cu + 4.5 * cu * cu - 1.5 * uu);
          }
        }
      }
    }
    this.device.queue.writeBuffer(this.fA, 0, data);
    this.device.queue.writeBuffer(this.fB, 0, data);
  }

  uploadParams(offset = 0) {
    const p = this.params;
    const d = new Float32Array(21);
    d[0] = p.nx;
    d[1] = p.ny;
    d[2] = p.nz;
    d[3] = p.dx;
    d[4] = p.dt;
    d[5] = p.windSpeed;
    d[6] = p.windDirectionDeg;
    d[7] = p.turbulenceIntensity;
    d[8] = p.smagorinskyCs;
    d[9] = p.wakeStrength;
    d[10] = this.turbines.length;
    d[11] = this.time;
    d[12] = p.yawOffset;
    d[13] = p.coriolisF ?? 0;
    d[14] = effectiveRoughness(p);
    d[15] = p.stabilityL ?? 0;
    d[16] = p.hubHeight ?? p.nz * 0.5;
    d[17] = p.geoForce ?? 0;
    d[18] = p.bulkOmega ?? 0.7;
    d[19] = p.spongeDown ?? 0.03;
    d[20] = p.spongeTop ?? 0.02;
    // Slot 0 is the canonical copy read by external consumers (metrics);
    // per-step writes target rotating slots via the `offset` argument.
    this.device.queue.writeBuffer(this.paramsBuffer, offset, d);
  }

  uploadTurbines() {
    if (!this.turbines.length) return;
    const d = new Float32Array(this.turbines.length * 8);
    this.turbines.forEach((t, i) => {
      const o = i * 8;
      d[o] = t.x;
      d[o + 1] = t.y;
      d[o + 2] = t.z;
      d[o + 3] = t.radius;
      d[o + 4] = t.hubHeight;
      d[o + 5] = t.ct;
      d[o + 6] = t.yawDeg;
    });
    this.device.queue.writeBuffer(this.turbineBuffer, 0, d);
  }

  updateParams(partial: Partial<SolverParams>) {
    Object.assign(this.params, partial);
    this.uploadParams();
  }

  /** Update one turbine's yaw (deg) in the GPU turbine buffer + TS mirror. */
  updateTurbineYaw(index: number, yawDeg: number) {
    const t = this.turbines[index];
    if (!t) return;
    t.yawDeg = yawDeg;
    this.device.queue.writeBuffer(this.turbineBuffer, index * 32 + 24, new Float32Array([yawDeg]));
  }

  step(commandEncoder: GPUCommandEncoder, ts?: StepTimestamps) {
    this.time += 1;
    const off = this.slot * LbmD3Q27Solver.SLOT;
    this.uploadParams(off); // write this step's time to its own ring slot
    const { nx, ny, nz } = this.params;
    const pass = commandEncoder.beginComputePass({
      label: 'lbm27-step',
      ...(ts
        ? {
            timestampWrites: {
              querySet: ts.querySet,
              ...(ts.beginIndex !== undefined ? { beginningOfPassWriteIndex: ts.beginIndex } : {}),
              ...(ts.endIndex !== undefined ? { endOfPassWriteIndex: ts.endIndex } : {}),
            },
          }
        : {}),
    });
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.ping ? this.bgA : this.bgB, [off]);
    pass.dispatchWorkgroups(Math.ceil(nx / 8), Math.ceil(ny / 8), Math.ceil(nz / 4));
    pass.end();
    this.ping = !this.ping;
    this.slot = (this.slot + 1) % LbmD3Q27Solver.RING;
  }
}
