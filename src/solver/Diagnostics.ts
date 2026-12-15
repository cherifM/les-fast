import diagShaderCode from './diagShader.wgsl?raw';
import { D3Q19_CX, D3Q19_CY, D3Q19_CZ } from './lbmD3Q19';
import { D3Q27_CX, D3Q27_CY, D3Q27_CZ } from './lbmD3Q27';

export interface DiagSample {
  /** max |u| / c_s over sampled cells */
  mach: number;
  /** mean density (initial condition rho=1) */
  meanRho: number;
  /** (meanRho - 1) * 100, % */
  massDriftPct: number;
  /** mean kinetic energy per unit mass-ish (0.5|u|^2 averaged) */
  keMean: number;
  nanCells: number;
  /** fraction of sampled populations that are negative */
  negPopFrac: number;
  negRhoCells: number;
  sampled: number;
  /** velocity magnitude at the hub probe cell (lattice units) */
  hubSpeed: number;
}

function tablesCode(cx: number[], cy: number[], cz: number[]): string {
  const arr = (name: string, vals: number[]) =>
    `fn ${name}(q: u32) -> i32 { var t = array<i32,${vals.length}>(${vals.join(',')}); return t[q]; }`;
  return [arr('cxi', cx), arr('cyi', cy), arr('czi', cz)].join('\n');
}

const TARGET_SAMPLES = 200_000;

/**
 * Periodic GPU diagnostics over a strided sample of the newest distribution
 * buffer (Mach, mass drift, KE, NaN/negative counts) + hub-probe velocity
 * from the macro buffer. Dispatch into the frame encoder after solver steps;
 * call read() after submit (same rule as SolverMetrics).
 */
export class DiagnosticsMonitor {
  private device: GPUDevice;
  private pipeline: GPUComputePipeline;
  private bgA: GPUBindGroup; // fA as fIn
  private bgB: GPUBindGroup; // fB as fIn
  private diagBuf: GPUBuffer;
  private staging: GPUBuffer;
  private hubStaging: GPUBuffer;
  private paramsBuf: GPUBuffer;
  private macroBuffer: GPUBuffer;
  private hubOffsetBytes: number;
  private nCells: number;
  private qCount: number;
  private stride: number;
  private busy = false;

  constructor(
    device: GPUDevice,
    fA: GPUBuffer,
    fB: GPUBuffer,
    macroBuffer: GPUBuffer,
    nx: number,
    ny: number,
    nz: number,
    qCount: 19 | 27,
  ) {
    this.device = device;
    this.macroBuffer = macroBuffer;
    this.nCells = nx * ny * nz;
    this.qCount = qCount;
    this.stride = Math.max(1, Math.floor(this.nCells / TARGET_SAMPLES));
    // Probe in the freestream near the south edge at hub height (outside
    // the turbine rows) — used by the PI hub-speed controller.
    const hubCell = Math.round(nz * 0.5) * ny * nx + Math.min(4, ny - 1) * nx + Math.floor(nx / 2);
    this.hubOffsetBytes = hubCell * 16;

    const tables =
      qCount === 27
        ? tablesCode(D3Q27_CX, D3Q27_CY, D3Q27_CZ)
        : tablesCode(D3Q19_CX, D3Q19_CY, D3Q19_CZ);
    const code = diagShaderCode.replace(
      /\/\/ __TABLES_BEGIN__[\s\S]*?\/\/ __TABLES_END__/,
      `// __TABLES_BEGIN__\n${tables}\n// __TABLES_END__`,
    );
    const mod = device.createShaderModule({ label: 'diag-shader', code });

    const bgl = device.createBindGroupLayout({
      label: 'diag-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
      ],
    });
    this.pipeline = device.createComputePipeline({
      label: 'diag-pipeline',
      layout: device.createPipelineLayout({ bindGroupLayouts: [bgl] }),
      compute: { module: mod, entryPoint: 'compute_diag' },
    });

    this.diagBuf = device.createBuffer({
      label: 'diag-out',
      size: 32,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    this.staging = device.createBuffer({
      label: 'diag-staging',
      size: 32,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    this.hubStaging = device.createBuffer({
      label: 'diag-hub-staging',
      size: 16,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    this.paramsBuf = device.createBuffer({
      label: 'diag-params',
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    const mkBG = (f: GPUBuffer) =>
      device.createBindGroup({
        label: 'diag-bg',
        layout: bgl,
        entries: [
          { binding: 0, resource: { buffer: f } },
          { binding: 1, resource: { buffer: this.diagBuf } },
          { binding: 2, resource: { buffer: this.paramsBuf } },
        ],
      });
    this.bgA = mkBG(fA);
    this.bgB = mkBG(fB);
  }

  /** Record diagnostics into the frame encoder (call after solver.step). */
  dispatch(enc: GPUCommandEncoder, newestIsA: boolean) {
    this.device.queue.writeBuffer(this.diagBuf, 0, new ArrayBuffer(32));
    const p = new Uint32Array([this.nCells, this.stride, this.qCount, 0]);
    this.device.queue.writeBuffer(this.paramsBuf, 0, p);
    const sampled = Math.ceil(this.nCells / this.stride);
    const pass = enc.beginComputePass({ label: 'diag' });
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, newestIsA ? this.bgA : this.bgB);
    pass.dispatchWorkgroups(Math.ceil(sampled / 256));
    pass.end();
    enc.copyBufferToBuffer(this.diagBuf, 0, this.staging, 0, 32);
    enc.copyBufferToBuffer(this.macroBuffer, this.hubOffsetBytes, this.hubStaging, 0, 16);
  }

  /** Async readback. Returns null while a previous read is in flight. */
  async read(): Promise<DiagSample | null> {
    if (this.busy) return null;
    this.busy = true;
    try {
      await Promise.all([
        this.staging.mapAsync(GPUMapMode.READ),
        this.hubStaging.mapAsync(GPUMapMode.READ),
      ]);
      const buf = new ArrayBuffer(32);
      new Uint8Array(buf).set(new Uint8Array(this.staging.getMappedRange()));
      this.staging.unmap();
      const hub = new Float32Array(this.hubStaging.getMappedRange().slice(0));
      this.hubStaging.unmap();

      const dv = new DataView(buf);
      const u32 = (o: number) => dv.getUint32(o, true);
      const sampled = u32(28);
      if (sampled === 0) return null;
      const meanRho = u32(0) / 1000 / sampled;
      const maxU2 = dv.getFloat32(8, true);
      const hubSpeed = Math.hypot(hub[1] ?? 0, hub[2] ?? 0, hub[3] ?? 0);
      return {
        mach: Math.sqrt(Math.max(maxU2, 0)) / Math.sqrt(1 / 3),
        meanRho,
        massDriftPct: (meanRho - 1) * 100,
        keMean: u32(4) / 100000 / sampled,
        nanCells: u32(16),
        negPopFrac: u32(12) / (sampled * this.qCount),
        negRhoCells: u32(20),
        sampled,
        hubSpeed,
      };
    } catch {
      return null;
    } finally {
      this.busy = false;
    }
  }

  destroy() {
    for (const b of [this.diagBuf, this.staging, this.hubStaging, this.paramsBuf]) {
      try {
        b?.destroy();
      } catch {
        /* already destroyed */
      }
    }
  }
}
