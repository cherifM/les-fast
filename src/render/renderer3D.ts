import scene3DCode from './scene3D.wgsl?raw';
import { OrbitCamera } from './camera';

export class Renderer3D {
  readonly camera: OrbitCamera;

  private device: GPUDevice;
  private ctx: GPUCanvasContext;
  private pipeline!: GPURenderPipeline;
  private bindGroup!: GPUBindGroup;
  private bgl!: GPUBindGroupLayout;
  private camBuffer!: GPUBuffer;
  private camArray = new ArrayBuffer(96);

  private macroBuffer: GPUBuffer;
  private turbineBuf: GPUBuffer;
  private particleBuf?: GPUBuffer; // optional; injected after ParticleSystem.initialise()
  private headBuf?: GPUBuffer;
  private nx: number;
  private ny: number;
  private nz: number;
  private turbCount: number;
  // Full-size dummies so the fragment shader's indexed range is always in bounds
  private dummyParticle!: GPUBuffer;
  private dummyHead!: GPUBuffer;
  // Last render params, reused by captureSnapshot()
  private lastParams = { time: 0, windDirDeg: 270, windSpeedLat: 0.1, vizMode: 0 };

  constructor(
    device: GPUDevice,
    ctx: GPUCanvasContext,
    macroBuffer: GPUBuffer,
    turbineBuf: GPUBuffer,
    nx: number,
    ny: number,
    nz: number,
    turbCount: number,
  ) {
    this.device = device;
    this.ctx = ctx;
    this.macroBuffer = macroBuffer;
    this.turbineBuf = turbineBuf;
    this.nx = nx;
    this.ny = ny;
    this.nz = nz;
    this.turbCount = turbCount;

    this.camera = new OrbitCamera(
      [nx / 2, ny / 2, nz * 0.45],
      Math.PI * 1.1,
      0.4,
      Math.max(nx, ny) * 1.9,
    );
  }

  /** Call after ParticleSystem.initialise() to wire particle trails into the renderer */
  setParticleBuffer(buf: GPUBuffer, headBuf?: GPUBuffer) {
    this.particleBuf = buf;
    this.headBuf = headBuf;
    this._rebuildBindGroup();
  }

  /** Free buffers owned by this renderer (macro/turbine/particle buffers are borrowed). */
  destroy() {
    for (const b of [this.camBuffer, this.dummyParticle, this.dummyHead]) {
      try {
        b?.destroy();
      } catch {
        /* already destroyed */
      }
    }
  }

  async initialise(): Promise<void> {
    const { device } = this;
    const format = navigator.gpu.getPreferredCanvasFormat();

    this.camBuffer = device.createBuffer({
      label: 'camera3D',
      size: 96,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    // Full-size zero-filled dummies: scene3D indexes 64×12 trail vec4s and
    // 64 head u32s even before particles are attached (64 B was out of bounds).
    this.dummyParticle = device.createBuffer({
      label: 'dummy-particles',
      size: 64 * 12 * 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.dummyHead = device.createBuffer({
      label: 'dummy-heads',
      size: 64 * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    const mod = device.createShaderModule({ label: 'scene3D', code: scene3DCode });
    const info = await mod.getCompilationInfo();
    if (info.messages.some((m) => m.type === 'error')) {
      const errs = info.messages
        .filter((m) => m.type === 'error')
        .map((m) => `  line ${m.lineNum}: ${m.message}`)
        .join('\n');
      throw new Error(`scene3D.wgsl compilation errors:\n${errs}`);
    }
    if (info.messages.some((m) => m.type === 'warning')) {
      info.messages
        .filter((m) => m.type === 'warning')
        .forEach((m) => console.warn(`scene3D.wgsl line ${m.lineNum}: ${m.message}`));
    }

    this.bgl = device.createBindGroupLayout({
      label: 'r3d-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
      ],
    });

    this.pipeline = device.createRenderPipeline({
      label: 'r3d-pipeline',
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.bgl] }),
      vertex: { module: mod, entryPoint: 'vs_main' },
      fragment: { module: mod, entryPoint: 'fs_main', targets: [{ format }] },
      primitive: { topology: 'triangle-list' },
    });

    this._rebuildBindGroup();
  }

  private _rebuildBindGroup() {
    if (!this.bgl) return; // called before initialise() — will be called again after
    this.bindGroup = this.device.createBindGroup({
      label: 'r3d-bg',
      layout: this.bgl,
      entries: [
        { binding: 0, resource: { buffer: this.camBuffer } },
        { binding: 1, resource: { buffer: this.macroBuffer } },
        { binding: 2, resource: { buffer: this.turbineBuf } },
        { binding: 3, resource: { buffer: this.particleBuf ?? this.dummyParticle } },
        { binding: 4, resource: { buffer: this.headBuf ?? this.dummyHead } },
      ],
    });
  }

  private _uploadCamera(w: number, h: number) {
    const p = this.lastParams;
    this.camera.writeBuffer(
      this.camArray,
      w / h,
      p.time,
      p.windDirDeg,
      p.windSpeedLat,
      this.nx,
      this.ny,
      this.nz,
      this.turbCount,
      p.vizMode,
    );
    this.device.queue.writeBuffer(this.camBuffer, 0, this.camArray);
  }

  /**
   * Render the current scene to an offscreen texture and read it back as a
   * PNG data URL. (canvas.toDataURL() on a WebGPU canvas is unreliable: the
   * drawing buffer is cleared after compositing.)
   */
  async captureSnapshot(): Promise<string> {
    const canvas = this.ctx.canvas as HTMLCanvasElement;
    const w = canvas.width || 1,
      h = canvas.height || 1;
    const { device } = this;
    const format = navigator.gpu.getPreferredCanvasFormat();

    const tex = device.createTexture({
      label: 'snapshot',
      size: [w, h],
      format,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    try {
      this._uploadCamera(w, h);
      const enc = device.createCommandEncoder({ label: 'snapshot-enc' });
      const pass = enc.beginRenderPass({
        colorAttachments: [
          {
            view: tex.createView(),
            loadOp: 'clear',
            storeOp: 'store',
            clearValue: { r: 0.05, g: 0.1, b: 0.2, a: 1 },
          },
        ],
      });
      pass.setPipeline(this.pipeline);
      pass.setBindGroup(0, this.bindGroup);
      pass.draw(3);
      pass.end();

      const bytesPerRow = Math.ceil((w * 4) / 256) * 256;
      const staging = device.createBuffer({
        label: 'snapshot-staging',
        size: bytesPerRow * h,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });
      enc.copyTextureToBuffer({ texture: tex }, { buffer: staging, bytesPerRow, rowsPerImage: h }, [
        w,
        h,
      ]);
      device.queue.submit([enc.finish()]);

      await staging.mapAsync(GPUMapMode.READ);
      const src = new Uint8Array(staging.getMappedRange());
      const out = document.createElement('canvas');
      out.width = w;
      out.height = h;
      const octx = out.getContext('2d')!;
      const img = octx.createImageData(w, h);
      for (let y = 0; y < h; y++) {
        img.data.set(src.subarray(y * bytesPerRow, y * bytesPerRow + w * 4), y * w * 4);
      }
      staging.unmap();
      staging.destroy();
      octx.putImageData(img, 0, 0);
      return out.toDataURL('image/png');
    } finally {
      tex.destroy();
    }
  }

  render(
    enc: GPUCommandEncoder,
    time: number,
    windDirDeg: number,
    windSpeedLat: number,
    vizMode: number = 0,
    tsEnd?: { querySet: GPUQuerySet; endIndex: number },
  ) {
    const canvas = this.ctx.canvas as HTMLCanvasElement;
    const w = canvas.width || 1;
    const h = canvas.height || 1;

    this.lastParams = { time, windDirDeg, windSpeedLat, vizMode };
    this._uploadCamera(w, h);

    // Guard against canvas being resized/invalidated between frames
    let texture: GPUTexture;
    try {
      texture = this.ctx.getCurrentTexture();
    } catch {
      return; // skip this frame — context will be valid next frame
    }

    const pass = enc.beginRenderPass({
      ...(tsEnd
        ? { timestampWrites: { querySet: tsEnd.querySet, endOfPassWriteIndex: tsEnd.endIndex } }
        : {}),
      colorAttachments: [
        {
          view: texture.createView(),
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: 0.05, g: 0.1, b: 0.2, a: 1 },
        },
      ],
    });
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.bindGroup);
    pass.draw(3);
    pass.end();
  }
}
