import shaderCode from './particles.wgsl?raw';
import type { Turbine } from '../solver/lbmD3Q19';

export const N_PAR = 64;
export const TRAIL = 12;

// Seed strategy: half from tip-vortex helix positions, half from uniform inflow grid
const N_HELIX = 32; // particles seeded at rotor tips (helical vortex origin)
const N_GRID = N_PAR - N_HELIX;

export class ParticleSystem {
  private device: GPUDevice;
  private pipeline!: GPUComputePipeline;
  private bindGroup!: GPUBindGroup;
  private ppBuffer!: GPUBuffer;

  trailBuffer!: GPUBuffer; // read by scene3D fragment shader
  headBuffer!: GPUBuffer; // ring-buffer head per particle (read by scene3D)
  private seedBuffer!: GPUBuffer;

  private macroBuffer: GPUBuffer;
  private turbines: Turbine[];
  private nx: number;
  private ny: number;
  private nz: number;
  private uRef: number;
  private windDirDeg: number;
  private seedData: Float32Array | null = null;

  constructor(
    device: GPUDevice,
    macroBuffer: GPUBuffer,
    nx: number,
    ny: number,
    nz: number,
    uRef: number,
    turbines: Turbine[] = [],
    windDirDeg: number = 270,
  ) {
    this.device = device;
    this.macroBuffer = macroBuffer;
    this.nx = nx;
    this.ny = ny;
    this.nz = nz;
    this.uRef = uRef;
    this.turbines = turbines;
    this.windDirDeg = windDirDeg;
  }

  /** Free GPU buffers owned by this system. Safe to call more than once. */
  destroy() {
    for (const b of [this.trailBuffer, this.headBuffer, this.seedBuffer, this.ppBuffer]) {
      try {
        b?.destroy();
      } catch {
        /* already destroyed */
      }
    }
  }

  /** Update wind speed/direction; reseeds particles when direction changes. */
  setWind(uRefLat: number, windDirDeg: number) {
    this.uRef = uRefLat;
    if (Math.abs(windDirDeg - this.windDirDeg) > 1 && this.seedBuffer) {
      this.windDirDeg = windDirDeg;
      this._writeSeeds();
    } else {
      this.windDirDeg = windDirDeg;
    }
  }

  async initialise() {
    const { device } = this;

    this.trailBuffer = device.createBuffer({
      label: 'particle-trail',
      size: N_PAR * TRAIL * 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.headBuffer = device.createBuffer({
      label: 'particle-head',
      size: N_PAR * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.seedBuffer = device.createBuffer({
      label: 'particle-seed',
      size: N_PAR * 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.ppBuffer = device.createBuffer({
      label: 'particle-params',
      size: 32,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this._writeSeeds();
    this._initTrail();
    this._uploadParams();

    const mod = device.createShaderModule({ label: 'particles-shader', code: shaderCode });
    const info = await mod.getCompilationInfo();
    const errs = info.messages.filter((m) => m.type === 'error');
    if (errs.length)
      throw new Error(`particles.wgsl error: ${errs[0].message} (line ${errs[0].lineNum})`);

    const bgl = device.createBindGroupLayout({
      label: 'particles-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
      ],
    });

    this.pipeline = device.createComputePipeline({
      label: 'particles-pipeline',
      layout: device.createPipelineLayout({ bindGroupLayouts: [bgl] }),
      compute: { module: mod, entryPoint: 'advect_particles' },
    });

    this.bindGroup = device.createBindGroup({
      label: 'particles-bg',
      layout: bgl,
      entries: [
        { binding: 0, resource: { buffer: this.macroBuffer } },
        { binding: 1, resource: { buffer: this.trailBuffer } },
        { binding: 2, resource: { buffer: this.headBuffer } },
        { binding: 3, resource: { buffer: this.seedBuffer } },
        { binding: 4, resource: { buffer: this.ppBuffer } },
      ],
    });
  }

  /**
   * Advect particles by `dtSteps` accumulated solver steps (sub-stepped in
   * the shader), so streaklines stay locked to the simulated flow time
   * regardless of frame rate / adaptive steps-per-frame.
   */
  dispatch(
    enc: GPUCommandEncoder,
    dtSteps = 1,
    uRefLat?: number,
    tsEnd?: { querySet: GPUQuerySet; endIndex: number },
  ) {
    if (uRefLat !== undefined) this.uRef = uRefLat;
    this._uploadParams(dtSteps);
    const pass = enc.beginComputePass({
      label: 'advect-particles',
      ...(tsEnd
        ? { timestampWrites: { querySet: tsEnd.querySet, endOfPassWriteIndex: tsEnd.endIndex } }
        : {}),
    });
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.bindGroup);
    pass.dispatchWorkgroups(Math.ceil(N_PAR / 8));
    pass.end();
  }

  // ── Private helpers ──────────────────────────────────────────

  /** Wind flow vector (unit, +x = eastward flow for 270° FROM direction). */
  private _windVec(): [number, number] {
    const a = (this.windDirDeg * Math.PI) / 180;
    return [-Math.sin(a), -Math.cos(a)];
  }

  /** Inflow-grid seed for particle i: on the upstream plane ⊥ wind vector. */
  private _gridSeed(i: number): [number, number, number] {
    const [wx, wy] = this._windVec();
    const gy = i % 8;
    const gz = Math.floor(i / 8);
    const laneZ = 3 + ((gz + 0.5) / 4) * (this.nz - 6);
    // Walk from domain centre backwards along -wind to just inside the
    // upstream face (2-cell margin), then offset along the lateral vector.
    const tx = Math.abs(wx) > 1e-4 ? (this.nx / 2 - 2) / Math.abs(wx) : Infinity;
    const ty = Math.abs(wy) > 1e-4 ? (this.ny / 2 - 2) / Math.abs(wy) : Infinity;
    const tBack = Math.min(tx, ty) * 0.98;
    const ux = this.nx / 2 - wx * tBack;
    const uy = this.ny / 2 - wy * tBack;
    const lx = -wy,
      ly = wx; // lateral unit vector
    const halfLat = (Math.abs(lx) * this.nx + Math.abs(ly) * this.ny) / 2;
    const off = ((gy + 0.5) / 8 - 0.5) * 2 * halfLat * 0.9;
    const x = Math.max(2, Math.min(this.nx - 3, ux + lx * off));
    const y = Math.max(2, Math.min(this.ny - 3, uy + ly * off));
    return [x, y, laneZ];
  }

  private _writeSeeds() {
    const data = new Float32Array(N_PAR * 4);
    const [wx, wy] = this._windVec();
    const nTurb = this.turbines.length;
    let p = 0;

    if (nTurb > 0) {
      // Half: helical tip-vortex seeds at rotor tips, slightly downwind of
      // the disc along the actual wind vector. Extra rounds use rotated
      // angles so filled slots are not exact duplicates.
      while (p < N_HELIX) {
        const ti = p % nTurb;
        const round = Math.floor(p / nTurb);
        const b = round % 3;
        const t = this.turbines[ti];
        const angle = (b / 3) * 2 * Math.PI + Math.floor(round / 3) * 0.9;
        // Radial direction in the disc plane (tangent1 ∝ (-wy, wx) for yaw 0)
        const rx = -wy,
          ry = wx;
        data[p * 4 + 0] = t.x + t.radius * Math.cos(angle) * rx + wx * 1.5;
        data[p * 4 + 1] = t.y + t.radius * Math.cos(angle) * ry + wy * 1.5;
        data[p * 4 + 2] = t.hubHeight + t.radius * Math.sin(angle);
        data[p * 4 + 3] = 0;
        p++;
      }
    } else {
      // No turbines: every particle gets an inflow-grid seed
      while (p < N_HELIX) {
        const [sx, sy, sz] = this._gridSeed(p);
        data[p * 4 + 0] = sx;
        data[p * 4 + 1] = sy;
        data[p * 4 + 2] = sz;
        data[p * 4 + 3] = 0;
        p++;
      }
    }

    for (let gi = 0; gi < N_GRID; gi++, p++) {
      const [sx, sy, sz] = this._gridSeed(gi);
      data[p * 4 + 0] = sx;
      data[p * 4 + 1] = sy;
      data[p * 4 + 2] = sz;
      data[p * 4 + 3] = 0;
    }

    this.seedData = data;
    this.device.queue.writeBuffer(this.seedBuffer, 0, data);
  }

  private _initTrail() {
    // Seeds were just written by _writeSeeds(); initialise every trail slot
    // at its particle's seed (speed 0 → renderer skips until particles move).
    const seeds = this.seedData ?? new Float32Array(N_PAR * 4);
    const trailData = new Float32Array(N_PAR * TRAIL * 4);
    for (let pi = 0; pi < N_PAR; pi++) {
      const sx = seeds[pi * 4 + 0],
        sy = seeds[pi * 4 + 1],
        sz = seeds[pi * 4 + 2];
      for (let t = 0; t < TRAIL; t++) {
        const s = (pi * TRAIL + t) * 4;
        trailData[s + 0] = sx;
        trailData[s + 1] = sy;
        trailData[s + 2] = sz;
        trailData[s + 3] = 0;
      }
    }
    this.device.queue.writeBuffer(this.trailBuffer, 0, trailData);
    this.device.queue.writeBuffer(this.headBuffer, 0, new Uint32Array(N_PAR));
  }

  private _ppArray = new Float32Array(8);
  private _uploadParams(dtSteps = 0.5) {
    const d = this._ppArray;
    d[0] = this.nx;
    d[1] = this.ny;
    d[2] = this.nz;
    d[3] = Math.max(dtSteps, 0.01); // accumulated solver steps since last dispatch
    d[4] = this.uRef;
    d[5] = d[6] = d[7] = 0;
    this.device.queue.writeBuffer(this.ppBuffer, 0, d);
  }
}
