import shaderCode from './particles.wgsl?raw';
import type { Turbine } from '../solver/lbmD3Q19';

export const N_PAR  = 64;
export const TRAIL  = 12;

// Seed strategy: half from tip-vortex helix positions, half from uniform inflow grid
const N_HELIX = 32;   // particles seeded at rotor tips (helical vortex origin)
const N_GRID  = N_PAR - N_HELIX;

export class ParticleSystem {
  private device:      GPUDevice;
  private pipeline!:   GPUComputePipeline;
  private bindGroup!:  GPUBindGroup;
  private ppBuffer!:   GPUBuffer;

  trailBuffer!: GPUBuffer;   // read by scene3D fragment shader
  private headBuffer!:  GPUBuffer;
  private seedBuffer!:  GPUBuffer;

  private macroBuffer: GPUBuffer;
  private turbines:    Turbine[];
  private nx: number; private ny: number; private nz: number;
  private uRef: number;

  constructor(
    device:      GPUDevice,
    macroBuffer: GPUBuffer,
    nx: number, ny: number, nz: number,
    uRef:        number,
    turbines:    Turbine[] = [],
  ) {
    this.device      = device;
    this.macroBuffer = macroBuffer;
    this.nx = nx; this.ny = ny; this.nz = nz;
    this.uRef        = uRef;
    this.turbines    = turbines;
  }

  async initialise() {
    const { device, nx, ny, nz } = this;

    this.trailBuffer = device.createBuffer({
      label: 'particle-trail',
      size:  N_PAR * TRAIL * 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.headBuffer = device.createBuffer({
      label: 'particle-head',
      size:  N_PAR * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.seedBuffer = device.createBuffer({
      label: 'particle-seed',
      size:  N_PAR * 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.ppBuffer = device.createBuffer({
      label: 'particle-params',
      size:  32,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this._writeSeeds();
    this._initTrail();
    this._uploadParams();

    const mod  = device.createShaderModule({ label: 'particles-shader', code: shaderCode });
    const info = await mod.getCompilationInfo();
    const errs = info.messages.filter(m => m.type === 'error');
    if (errs.length) throw new Error(`particles.wgsl error: ${errs[0].message} (line ${errs[0].lineNum})`);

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
      label:  'particles-pipeline',
      layout: device.createPipelineLayout({ bindGroupLayouts: [bgl] }),
      compute: { module: mod, entryPoint: 'advect_particles' },
    });

    this.bindGroup = device.createBindGroup({
      label:  'particles-bg',
      layout: bgl,
      entries: [
        { binding: 0, resource: { buffer: this.macroBuffer } },
        { binding: 1, resource: { buffer: this.trailBuffer } },
        { binding: 2, resource: { buffer: this.headBuffer  } },
        { binding: 3, resource: { buffer: this.seedBuffer  } },
        { binding: 4, resource: { buffer: this.ppBuffer    } },
      ],
    });
  }

  dispatch(enc: GPUCommandEncoder) {
    this._uploadParams();
    const pass = enc.beginComputePass({ label: 'advect-particles' });
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.bindGroup);
    pass.dispatchWorkgroups(Math.ceil(N_PAR / 8));
    pass.end();
  }

  // ── Private helpers ──────────────────────────────────────────

  private _writeSeeds() {
    const data = new Float32Array(N_PAR * 4);

    // Half: helical tip-vortex seeds at rotor tips (just behind the disc)
    const nBlades = 3;
    const nTurb   = this.turbines.length;
    let p = 0;
    if (nTurb > 0) {
      for (let b = 0; b < nBlades && p < N_HELIX; b++) {
        for (let ti = 0; ti < nTurb && p < N_HELIX; ti++, p++) {
          const t     = this.turbines[ti];
          const angle = (b / nBlades) * 2 * Math.PI;
          // Seed at blade tip, slightly downwind (+1 cell)
          data[p*4+0] = t.x + 1.5;
          data[p*4+1] = t.y + t.radius * Math.cos(angle);
          data[p*4+2] = t.hubHeight + t.radius * Math.sin(angle);
          data[p*4+3] = 0;
        }
      }
    }

    // Fill remaining from tip-helix with more angles
    while (p < N_HELIX) {
      const src = data.slice((p % Math.max(nBlades * nTurb, 1)) * 4,
                             (p % Math.max(nBlades * nTurb, 1) + 1) * 4);
      data[p*4+0] = src[0]; data[p*4+1] = src[1]; data[p*4+2] = src[2];
      p++;
    }

    // Rest: 8×4 grid in YZ inflow plane at x=4
    for (let gi = 0; gi < N_GRID; gi++, p++) {
      const gy = gi % 8; const gz = Math.floor(gi / 8);
      data[p*4+0] = 4;
      data[p*4+1] = (gy + 0.5) / 8 * this.ny;
      data[p*4+2] = 3 + (gz + 0.5) / (N_GRID / 8) * (this.nz - 6);
      data[p*4+3] = 0;
    }

    this.device.queue.writeBuffer(this.seedBuffer, 0, data);
  }

  private _initTrail() {
    const seed = new Float32Array(N_PAR * 4);
    this._writeSeeds();  // re-read written seeds for initialisation
    // Read the seeds back via a new buffer (can't map staging in initialise flow)
    // Instead, just init all trail to a reasonable position
    const trailData = new Float32Array(N_PAR * TRAIL * 4);
    const gridY = 8; const gridZ = 8;
    for (let pi = 0; pi < N_PAR; pi++) {
      let sx: number, sy: number, sz: number;
      if (pi < N_HELIX && this.turbines.length > 0) {
        const ti    = pi % this.turbines.length;
        const b     = Math.floor(pi / this.turbines.length) % 3;
        const angle = (b / 3) * 2 * Math.PI;
        const t     = this.turbines[ti];
        sx = t.x + 1.5;
        sy = t.y + t.radius * Math.cos(angle);
        sz = t.hubHeight + t.radius * Math.sin(angle);
      } else {
        const gi = pi - N_HELIX;
        const gy = gi % gridY; const gz = Math.floor(gi / gridY);
        sx = 4; sy = (gy + 0.5) / gridY * this.ny;
        sz = 3 + (gz + 0.5) / (N_GRID / gridY) * (this.nz - 6);
      }
      for (let t = 0; t < TRAIL; t++) {
        const s = (pi * TRAIL + t) * 4;
        trailData[s+0] = sx; trailData[s+1] = sy; trailData[s+2] = sz; trailData[s+3] = 0;
      }
    }
    this.device.queue.writeBuffer(this.trailBuffer, 0, trailData);
    this.device.queue.writeBuffer(this.headBuffer,  0, new Uint32Array(N_PAR));
  }

  private _uploadParams() {
    const d = new Float32Array(8);
    d[0] = this.nx; d[1] = this.ny; d[2] = this.nz;
    d[3] = 0.5;     // advection dt
    d[4] = this.uRef;
    this.device.queue.writeBuffer(this.ppBuffer, 0, d);
  }
}
