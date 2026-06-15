import scene3DCode from './scene3D.wgsl?raw';
import { OrbitCamera } from './camera';

export class Renderer3D {
  readonly camera: OrbitCamera;

  private device:      GPUDevice;
  private ctx:         GPUCanvasContext;
  private pipeline!:   GPURenderPipeline;
  private bindGroup!:  GPUBindGroup;
  private bgl!:        GPUBindGroupLayout;
  private camBuffer!:  GPUBuffer;
  private camArray =   new ArrayBuffer(96);

  private macroBuffer:   GPUBuffer;
  private turbineBuf:    GPUBuffer;
  private particleBuf?:  GPUBuffer;   // optional; injected after ParticleSystem.initialise()
  private nx: number; private ny: number; private nz: number;
  private turbCount:     number;
  // Tiny 1-slot dummy for when particles are not yet ready
  private dummyParticle!: GPUBuffer;

  constructor(
    device:      GPUDevice,
    ctx:         GPUCanvasContext,
    macroBuffer: GPUBuffer,
    turbineBuf:  GPUBuffer,
    nx: number, ny: number, nz: number,
    turbCount:   number,
  ) {
    this.device      = device;
    this.ctx         = ctx;
    this.macroBuffer = macroBuffer;
    this.turbineBuf  = turbineBuf;
    this.nx = nx; this.ny = ny; this.nz = nz;
    this.turbCount   = turbCount;

    this.camera = new OrbitCamera(
      [nx / 2, ny / 2, nz * 0.45],
      Math.PI * 1.1,
      0.4,
      Math.max(nx, ny) * 1.9,
    );
  }

  /** Call after ParticleSystem.initialise() to wire particle trails into the renderer */
  setParticleBuffer(buf: GPUBuffer) {
    this.particleBuf = buf;
    this._rebuildBindGroup();
  }

  async initialise(): Promise<void> {
    const { device } = this;
    const format = navigator.gpu.getPreferredCanvasFormat();

    this.camBuffer = device.createBuffer({
      label: 'camera3D',
      size:  96,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    // 64-byte dummy particle buffer (scene3D needs binding 3 even before particles init)
    this.dummyParticle = device.createBuffer({
      label: 'dummy-particles',
      size:  64,
      usage: GPUBufferUsage.STORAGE,
    });

    const mod  = device.createShaderModule({ label: 'scene3D', code: scene3DCode });
    const info = await mod.getCompilationInfo();
    if (info.messages.some(m => m.type === 'error')) {
      const errs = info.messages
        .filter(m => m.type === 'error')
        .map(m => `  line ${m.lineNum}: ${m.message}`)
        .join('\n');
      throw new Error(`scene3D.wgsl compilation errors:\n${errs}`);
    }
    if (info.messages.some(m => m.type === 'warning')) {
      info.messages
        .filter(m => m.type === 'warning')
        .forEach(m => console.warn(`scene3D.wgsl line ${m.lineNum}: ${m.message}`));
    }

    this.bgl = device.createBindGroupLayout({
      label: 'r3d-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform'          } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
      ],
    });

    this.pipeline = device.createRenderPipeline({
      label:  'r3d-pipeline',
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.bgl] }),
      vertex:    { module: mod, entryPoint: 'vs_main' },
      fragment:  { module: mod, entryPoint: 'fs_main', targets: [{ format }] },
      primitive: { topology: 'triangle-list' },
    });

    this._rebuildBindGroup();
  }

  private _rebuildBindGroup() {
    if (!this.bgl) return;   // called before initialise() — will be called again after
    this.bindGroup = this.device.createBindGroup({
      label:  'r3d-bg',
      layout: this.bgl,
      entries: [
        { binding: 0, resource: { buffer: this.camBuffer   } },
        { binding: 1, resource: { buffer: this.macroBuffer } },
        { binding: 2, resource: { buffer: this.turbineBuf  } },
        { binding: 3, resource: { buffer: this.particleBuf ?? this.dummyParticle } },
      ],
    });
  }

  render(
    enc:          GPUCommandEncoder,
    time:         number,
    windDirDeg:   number,
    windSpeedLat: number,
    vizMode:      number = 0,
  ) {
    const canvas = this.ctx.canvas as HTMLCanvasElement;
    const w = canvas.width  || 1;
    const h = canvas.height || 1;

    this.camera.writeBuffer(
      this.camArray, w / h, time, windDirDeg, windSpeedLat,
      this.nx, this.ny, this.nz, this.turbCount, vizMode,
    );
    this.device.queue.writeBuffer(this.camBuffer, 0, this.camArray);

    // Guard against canvas being resized/invalidated between frames
    let texture: GPUTexture;
    try {
      texture = this.ctx.getCurrentTexture();
    } catch {
      return;   // skip this frame — context will be valid next frame
    }

    const pass = enc.beginRenderPass({
      colorAttachments: [{
        view:       texture.createView(),
        loadOp:     'clear', storeOp: 'store',
        clearValue: { r: 0.05, g: 0.10, b: 0.20, a: 1 },
      }],
    });
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.bindGroup);
    pass.draw(3);
    pass.end();
  }
}
