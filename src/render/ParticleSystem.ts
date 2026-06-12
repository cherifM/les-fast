import shaderCode from './particles.wgsl?raw';

export const N_PAR  = 64;
export const TRAIL  = 12;

export class ParticleSystem {
  private device:      GPUDevice;
  private pipeline!:   GPUComputePipeline;
  private bindGroup!:  GPUBindGroup;
  private ppBuffer!:   GPUBuffer;

  trailBuffer!: GPUBuffer;   // read by scene3D fragment shader
  private headBuffer!:  GPUBuffer;
  private seedBuffer!:  GPUBuffer;

  private macroBuffer: GPUBuffer;
  private nx: number; private ny: number; private nz: number;
  private uRef: number;

  constructor(
    device:      GPUDevice,
    macroBuffer: GPUBuffer,
    nx: number, ny: number, nz: number,
    uRef:        number,   // reference speed (lattice units)
  ) {
    this.device      = device;
    this.macroBuffer = macroBuffer;
    this.nx = nx; this.ny = ny; this.nz = nz;
    this.uRef        = uRef;
  }

  async initialise() {
    const { device, nx, ny, nz } = this;

    // ── Particle trail buffer ──────────────────────────────────
    this.trailBuffer = device.createBuffer({
      label: 'particle-trail',
      size:  N_PAR * TRAIL * 16,   // vec4<f32> per slot
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    // ── Ring-buffer head indices ───────────────────────────────
    this.headBuffer = device.createBuffer({
      label: 'particle-head',
      size:  N_PAR * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    // ── Seed positions: 8×8 grid in the YZ inflow plane ───────
    this.seedBuffer = device.createBuffer({
      label: 'particle-seed',
      size:  N_PAR * 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    // ── Params uniform ─────────────────────────────────────────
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
        { binding: 0, resource: { buffer: this.macroBuffer  } },
        { binding: 1, resource: { buffer: this.trailBuffer  } },
        { binding: 2, resource: { buffer: this.headBuffer   } },
        { binding: 3, resource: { buffer: this.seedBuffer   } },
        { binding: 4, resource: { buffer: this.ppBuffer     } },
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

  // ── Private helpers ────────────────────────────────────────────

  private _writeSeeds() {
    const data = new Float32Array(N_PAR * 4);
    // 8×8 grid in YZ plane at x=4 (just past inflow)
    const gridY = 8; const gridZ = 8;
    for (let gz = 0; gz < gridZ; gz++) {
      for (let gy = 0; gy < gridY; gy++) {
        const p  = gz * gridY + gy;
        const y  = (gy + 0.5) / gridY * this.ny;
        const z  = 3 + (gz + 0.5) / gridZ * (this.nz - 6);
        data[p*4+0] = 4;
        data[p*4+1] = y;
        data[p*4+2] = z;
        data[p*4+3] = 0;
      }
    }
    this.device.queue.writeBuffer(this.seedBuffer, 0, data);
  }

  private _initTrail() {
    // Initialise all trail slots to seed positions so particles don't start at origin
    const seeds = new Float32Array(N_PAR * 4);
    const trailData = new Float32Array(N_PAR * TRAIL * 4);
    const gridY = 8; const gridZ = 8;
    for (let gz = 0; gz < gridZ; gz++) {
      for (let gy = 0; gy < gridY; gy++) {
        const p = gz * gridY + gy;
        const y = (gy + 0.5) / gridY * this.ny;
        const z = 3 + (gz + 0.5) / gridZ * (this.nz - 6);
        for (let t = 0; t < TRAIL; t++) {
          const s = (p * TRAIL + t) * 4;
          trailData[s+0] = 4;
          trailData[s+1] = y;
          trailData[s+2] = z;
          trailData[s+3] = 0;
        }
        seeds[p*4] = 0;
      }
    }
    this.device.queue.writeBuffer(this.trailBuffer, 0, trailData);
    this.device.queue.writeBuffer(this.headBuffer, 0, new Uint32Array(N_PAR));
  }

  private _uploadParams() {
    const d = new Float32Array(8);
    d[0] = this.nx;
    d[1] = this.ny;
    d[2] = this.nz;
    d[3] = 0.5;         // advection dt (sub-step)
    d[4] = this.uRef;
    this.device.queue.writeBuffer(this.ppBuffer, 0, d);
  }
}
