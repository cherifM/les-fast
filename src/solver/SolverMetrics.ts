import shaderCode from './metricsShader.wgsl?raw';
import type { Turbine } from './lbmD3Q19';

export interface TurbineMetrics {
  uDisc:  number;   // disc-averaged velocity [lattice units]
  power:  number;   // normalised power [lat³]
  thrust: number;   // normalised thrust [lat²]
}

/**
 * GPU-side disc-averaged metrics for each turbine.
 * Shared by D3Q19 and D3Q27 solvers — provide macro + paramsBuffer + turbineBuffer.
 */
export class SolverMetrics {
  private device:       GPUDevice;
  private turbines:     Turbine[];
  private pipeline!:    GPUComputePipeline;
  private bg!:          GPUBindGroup;
  private metricsGPU!:  GPUBuffer;   // write target (storage)
  private staging!:     GPUBuffer;   // CPU readback
  private pendingRead = false;

  constructor(device: GPUDevice, turbines: Turbine[]) {
    this.device   = device;
    this.turbines = turbines;
  }

  async initialise(
    macroBuffer:   GPUBuffer,
    turbineBuffer: GPUBuffer,
    paramsBuffer:  GPUBuffer,
  ) {
    const N = Math.max(1, this.turbines.length);
    const stride = 16; // sizeof(Metrics) = 4 × f32

    this.metricsGPU = this.device.createBuffer({
      label: 'metricsGPU', size: N * stride,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    this.staging = this.device.createBuffer({
      label: 'metricsStagging', size: N * stride,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });

    const mod = this.device.createShaderModule({ label: 'metrics-shader', code: shaderCode });
    const bgl = this.device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
      ],
    });
    this.pipeline = this.device.createComputePipeline({
      label: 'metrics-pipeline',
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [bgl] }),
      compute: { module: mod, entryPoint: 'compute_metrics' },
    });
    this.bg = this.device.createBindGroup({
      layout: bgl,
      entries: [
        { binding: 0, resource: { buffer: macroBuffer } },
        { binding: 1, resource: { buffer: turbineBuffer } },
        { binding: 2, resource: { buffer: this.metricsGPU } },
        { binding: 3, resource: { buffer: paramsBuffer } },
      ],
    });
  }

  /** Dispatch metrics compute pass (call inside an existing encoder). */
  dispatch(enc: GPUCommandEncoder) {
    const pass = enc.beginComputePass({ label: 'metrics-pass' });
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.bg);
    pass.dispatchWorkgroups(this.turbines.length);
    pass.end();
    // Copy result to staging for async CPU readback
    enc.copyBufferToBuffer(this.metricsGPU, 0, this.staging, 0, this.turbines.length * 16);
  }

  /** Async readback of last dispatched metrics. Returns null if read already in-flight. */
  async read(): Promise<TurbineMetrics[] | null> {
    if (this.pendingRead) return null;
    this.pendingRead = true;
    try {
      await this.staging.mapAsync(GPUMapMode.READ);
      const raw   = new Float32Array(this.staging.getMappedRange());
      const result: TurbineMetrics[] = [];
      for (let i = 0; i < this.turbines.length; i++) {
        result.push({ uDisc: raw[i*4], power: raw[i*4+1], thrust: raw[i*4+2] });
      }
      this.staging.unmap();
      return result;
    } finally {
      this.pendingRead = false;
    }
  }
}
