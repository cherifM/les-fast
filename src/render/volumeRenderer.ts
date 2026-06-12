import sliceShaderCode from './sliceRenderer.wgsl?raw';

export type RenderMode = 0 | 1 | 2 | 3 | 4;
//  0 = |u|/U∞   1 = velocity deficit   2 = density
//  3 = Q-criterion                     4 = vorticity ω_z

export type SliceAxis = 0 | 1 | 2;
//  0 = XY (top-down)   1 = XZ (streamwise side)   2 = YZ (cross-section)

export type RenderParams = {
  sliceFixed: number;    // index of the fixed axis (was sliceZ)
  mode:       RenderMode;
  vMin:       number;
  vMax:       number;
  sliceAxis:  SliceAxis;
};

export class VolumeRenderer {
  private readonly device:  GPUDevice;
  private readonly context: GPUCanvasContext;
  private readonly format:  GPUTextureFormat;

  private pipeline!:          GPURenderPipeline;
  private bindGroup!:         GPUBindGroup;
  private renderParamsBuf!:   GPUBuffer;

  renderParams: RenderParams = {
    sliceFixed: 24,   // hub-height slice
    mode:       1,    // velocity deficit
    vMin:       0.0,
    vMax:       0.5,
    sliceAxis:  0,    // XY top-down view
  };

  constructor(device: GPUDevice, context: GPUCanvasContext) {
    this.device  = device;
    this.context = context;
    this.format  = navigator.gpu.getPreferredCanvasFormat();
  }

  async initialise(macroBuffer: GPUBuffer, solverParamsBuffer: GPUBuffer) {
    this.renderParamsBuf = this.device.createBuffer({
      label: 'renderParams',
      size:  32,   // 8 × f32 (sliceFixed, mode, vMin, vMax, sliceAxis, pad×3)
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.uploadRenderParams();

    const shader = this.device.createShaderModule({
      label: 'slice-shader',
      code:  sliceShaderCode,
    });

    const bgl = this.device.createBindGroupLayout({
      label: 'slice-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT,
          buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT,
          buffer: { type: 'uniform' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT,
          buffer: { type: 'uniform' } },
      ],
    });

    this.pipeline = this.device.createRenderPipeline({
      label:  'slice-pipeline',
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [bgl] }),
      vertex: {
        module:     shader,
        entryPoint: 'vs_main',
      },
      fragment: {
        module:     shader,
        entryPoint: 'fs_main',
        targets:    [{ format: this.format }],
      },
      primitive: { topology: 'triangle-list' },
    });

    this.bindGroup = this.device.createBindGroup({
      label:  'slice-bg',
      layout: bgl,
      entries: [
        { binding: 0, resource: { buffer: macroBuffer       } },
        { binding: 1, resource: { buffer: solverParamsBuffer} },
        { binding: 2, resource: { buffer: this.renderParamsBuf } },
      ],
    });
  }

  uploadRenderParams() {
    const rp   = this.renderParams;
    const data = new Float32Array([
      rp.sliceFixed, rp.mode, rp.vMin, rp.vMax,
      rp.sliceAxis,  0,       0,       0,
    ]);
    this.device.queue.writeBuffer(this.renderParamsBuf, 0, data);
  }

  updateRenderParams(partial: Partial<RenderParams>) {
    Object.assign(this.renderParams, partial);
    this.uploadRenderParams();
  }

  render(commandEncoder: GPUCommandEncoder) {
    const texture = this.context.getCurrentTexture();
    const pass    = commandEncoder.beginRenderPass({
      label: 'slice-pass',
      colorAttachments: [{
        view:       texture.createView(),
        clearValue: { r: 0.01, g: 0.02, b: 0.06, a: 1.0 },
        loadOp:     'clear',
        storeOp:    'store',
      }],
    });

    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.bindGroup);
    pass.draw(6);   // fullscreen quad: 2 triangles × 3 vertices
    pass.end();
  }
}
