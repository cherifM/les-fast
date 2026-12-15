import shaderCode from './metricsShader.wgsl?raw';
import { MAX_TURBINES, type Turbine } from './lbmD3Q19';

export interface TurbineMetrics {
  uDisc: number; // disc-averaged velocity [lattice units]
  power: number; // normalised power [lat³]
  thrust: number; // normalised thrust [lat²]
}

/**
 * GPU-side disc-averaged metrics for each turbine.
 * Shared by D3Q19 and D3Q27 solvers — provide macro + paramsBuffer + turbineBuffer.
 */
export class SolverMetrics {
  private device: GPUDevice;
  private turbines: Turbine[];
  private pipeline!: GPUComputePipeline;
  private bg!: GPUBindGroup;
  private metricsGPU!: GPUBuffer; // write target (storage)
  // Double-buffered CPU readback: a dispatch() copy must never target a staging
  // buffer that read() still has mapped, or the whole command buffer becomes
  // invalid and the frame's render is dropped (visible as flicker, esp. on Windows).
  private staging: GPUBuffer[] = [];
  private inFlight: boolean[] = [false, false];
  private latestSlot = -1; // slot holding the most recent copy

  constructor(device: GPUDevice, turbines: Turbine[]) {
    this.device = device;
    this.turbines = turbines;
  }

  async initialise(macroBuffer: GPUBuffer, turbineBuffer: GPUBuffer, paramsBuffer: GPUBuffer) {
    const N = Math.max(MAX_TURBINES, this.turbines.length); // capacity for runtime add/remove
    const stride = 16; // sizeof(Metrics) = 4 × f32

    this.metricsGPU = this.device.createBuffer({
      label: 'metricsGPU',
      size: N * stride,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    this.staging = [0, 1].map((i) =>
      this.device.createBuffer({
        label: `metricsStaging${i}`,
        size: N * stride,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      }),
    );

    const mod = this.device.createShaderModule({ label: 'metrics-shader', code: shaderCode });
    const info = await mod.getCompilationInfo();
    const errs = info.messages.filter((m) => m.type === 'error');
    if (errs.length)
      throw new Error(`metricsShader error: ${errs[0].message} (line ${errs[0].lineNum})`);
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
        // Explicit 72-byte slot-0 view (18 × f32 Params) — never bind the whole ring
        { binding: 3, resource: { buffer: paramsBuffer, offset: 0, size: 72 } },
      ],
    });
  }

  /** Free GPU buffers owned by this metrics object (borrowed solver buffers excluded). */
  destroy() {
    try {
      this.metricsGPU?.destroy();
    } catch {
      /* already destroyed */
    }
    for (const b of this.staging) {
      try {
        b?.destroy();
      } catch {
        /* already destroyed */
      }
    }
  }

  /** Dispatch metrics compute pass (call inside an existing encoder). */
  dispatch(enc: GPUCommandEncoder) {
    if (this.turbines.length === 0) return; // zero-workgroup dispatch is a validation error
    // Write into the staging slot that is NOT the most recently read one; if it is
    // still mapped by an in-flight read(), skip this sample rather than corrupt the
    // command buffer (which would drop the frame's render and flicker the screen).
    const slot = this.latestSlot === 0 ? 1 : 0;
    if (this.inFlight[slot]) return;

    const pass = enc.beginComputePass({ label: 'metrics-pass' });
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.bg);
    pass.dispatchWorkgroups(this.turbines.length);
    pass.end();
    // Copy result to staging for async CPU readback
    enc.copyBufferToBuffer(this.metricsGPU, 0, this.staging[slot], 0, this.turbines.length * 16);
    this.latestSlot = slot;
  }

  /** Async readback of last dispatched metrics. Returns null if nothing fresh to read. */
  async read(): Promise<TurbineMetrics[] | null> {
    const slot = this.latestSlot;
    if (slot < 0 || this.inFlight[slot]) return null;
    this.inFlight[slot] = true;
    const buf = this.staging[slot];
    let mapped = false;
    try {
      await buf.mapAsync(GPUMapMode.READ);
      mapped = true;
      const raw = new Float32Array(buf.getMappedRange());
      const result: TurbineMetrics[] = [];
      for (let i = 0; i < this.turbines.length; i++) {
        result.push({ uDisc: raw[i * 4], power: raw[i * 4 + 1], thrust: raw[i * 4 + 2] });
      }
      return result;
    } catch {
      return null; // device lost / map failure: skip this sample, never wedge the slot
    } finally {
      if (mapped) {
        try {
          buf.unmap();
        } catch {
          /* already unmapped */
        }
      }
      this.inFlight[slot] = false;
    }
  }
}
