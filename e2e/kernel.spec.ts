import { test, expect } from '@playwright/test';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';

// Kernel-level check (ideas.md §1A): run the real D3Q19 WGSL kernel on a
// small box and compare macro fields against a float64 CPU reference of the
// same BGK collide+stream step, in the interior (margin > steps from all
// boundaries, where BCs cannot have influenced the solution). Pure BGK
// config: turbulence off, SGS off (constant tau), no turbines, no forcing.

const CX = [0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0];
const CY = [0, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 0, 0, 1, -1, 1, -1];
const CZ = [0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, -1, -1, 1, 1, -1, -1, 1];
const W = [1 / 3, ...Array(6).fill(1 / 18), ...Array(12).fill(1 / 36)];
const Q = 19;
const OMEGA = 1 / 0.6; // tau0 = 0.60, Cs = 0

test('D3Q19 GPU kernel matches float64 CPU reference (interior)', async ({ page }) => {
  const shader = readFileSync(resolve('src/solver/lbmD3Q19.wgsl'), 'utf8');
  const NX = 40,
    NY = 32,
    NZ = 24,
    STEPS = 8,
    MARGIN = 10;

  // --- float64 reference initial field + stepped reference ---
  const idx = (x: number, y: number, z: number, q: number) => ((z * NY + y) * NX + x) * Q + q;
  const velocity = (x: number, y: number, z: number): [number, number, number] => [
    0.06 + 0.02 * Math.sin((2 * Math.PI * x) / NX) * Math.cos((2 * Math.PI * y) / NY),
    0.03 * Math.sin((2 * Math.PI * y) / NY) * Math.cos((2 * Math.PI * z) / NZ),
    0.02 * Math.cos((2 * Math.PI * x) / NX) * Math.sin((2 * Math.PI * z) / NZ),
  ];
  const feq = (q: number, rho: number, u: number[]): number => {
    const cu = CX[q] * u[0] + CY[q] * u[1] + CZ[q] * u[2];
    const uu = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
    return W[q] * rho * (1 + 3 * cu + 4.5 * cu * cu - 1.5 * uu);
  };
  let f64 = new Float64Array(NX * NY * NZ * Q);
  for (let z = 0; z < NZ; z++)
    for (let y = 0; y < NY; y++)
      for (let x = 0; x < NX; x++) {
        const u = velocity(x, y, z);
        for (let q = 0; q < Q; q++) f64[idx(x, y, z, q)] = feq(q, 1, u);
      }
  const wrap = (v: number, n: number) => ((v % n) + n) % n;
  for (let step = 0; step < STEPS; step++) {
    const next = new Float64Array(f64.length);
    for (let z = 0; z < NZ; z++)
      for (let y = 0; y < NY; y++)
        for (let x = 0; x < NX; x++) {
          // pull-stream (periodic reference; interior unaffected by GPU BCs)
          const f: number[] = new Array(Q);
          let rho = 0;
          const u = [0, 0, 0];
          for (let q = 0; q < Q; q++) {
            f[q] = f64[idx(wrap(x - CX[q], NX), wrap(y - CY[q], NY), wrap(z - CZ[q], NZ), q)];
            rho += f[q];
            u[0] += f[q] * CX[q];
            u[1] += f[q] * CY[q];
            u[2] += f[q] * CZ[q];
          }
          u[0] /= rho;
          u[1] /= rho;
          u[2] /= rho;
          for (let q = 0; q < Q; q++) {
            next[idx(x, y, z, q)] = f[q] - OMEGA * (f[q] - feq(q, rho, u));
          }
        }
    f64 = next;
  }
  // Reference macro (rho, u) for interior comparison
  const refMacro = new Float64Array(NX * NY * NZ * 4);
  for (let z = 0; z < NZ; z++)
    for (let y = 0; y < NY; y++)
      for (let x = 0; x < NX; x++) {
        let rho = 0;
        const u = [0, 0, 0];
        for (let q = 0; q < Q; q++) {
          const fq = f64[idx(x, y, z, q)];
          rho += fq;
          u[0] += fq * CX[q];
          u[1] += fq * CY[q];
          u[2] += fq * CZ[q];
        }
        const c = (z * NY + y) * NX + x;
        refMacro[c * 4] = rho;
        refMacro[c * 4 + 1] = u[0] / rho;
        refMacro[c * 4 + 2] = u[1] / rho;
        refMacro[c * 4 + 3] = u[2] / rho;
      }
  // --- GPU run (initial field rebuilt identically below) ---
  const initF64 = (() => {
    const arr = new Float64Array(NX * NY * NZ * Q);
    for (let z = 0; z < NZ; z++)
      for (let y = 0; y < NY; y++)
        for (let x = 0; x < NX; x++) {
          const u = velocity(x, y, z);
          for (let q = 0; q < Q; q++) arr[idx(x, y, z, q)] = feq(q, 1, u);
        }
    return arr;
  })();

  await page.goto('/'); // secure-context origin (navigator.gpu); app __les unused here
  const gpuMacro = await page.evaluate(
    async ({ shaderCode, initArr, NX, NY, NZ, STEPS }) => {
      const adapter = await navigator.gpu!.requestAdapter();
      if (!adapter) return { error: 'no adapter' };
      const device = await adapter.requestDevice();
      const Q = 19;
      const nCells = NX * NY * NZ;
      const RW = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
      const fA = device.createBuffer({ size: nCells * Q * 4, usage: RW });
      const fB = device.createBuffer({ size: nCells * Q * 4, usage: RW });
      const macro = device.createBuffer({
        size: nCells * 16,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      });
      const paramsBuf = device.createBuffer({
        size: 256 * 32,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      const turbBuf = device.createBuffer({
        size: 32,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      const d = new Float32Array(18);
      d[0] = NX;
      d[1] = NY;
      d[2] = NZ;
      d[3] = 1;
      d[4] = 1;
      d[5] = 0;
      d[6] = 270;
      d[7] = 0;
      d[8] = 0;
      d[9] = 0;
      d[10] = 0;
      d[14] = 0.5;
      d[16] = NZ / 2;
      const init32 = new Float32Array(initArr);
      device.queue.writeBuffer(fA, 0, init32);
      device.queue.writeBuffer(fB, 0, init32);
      device.queue.writeBuffer(paramsBuf, 0, d);

      const mod = device.createShaderModule({ code: shaderCode });
      const info = await mod.getCompilationInfo();
      const errs = info.messages.filter((m) => m.type === 'error');
      if (errs.length) return { error: 'shader: ' + errs[0].message };
      const bgl = device.createBindGroupLayout({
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
      const pipe = device.createComputePipeline({
        layout: device.createPipelineLayout({ bindGroupLayouts: [bgl] }),
        compute: { module: mod, entryPoint: 'lbm_collide_stream' },
      });
      const mkBG = (fin: GPUBuffer, fout: GPUBuffer) =>
        device.createBindGroup({
          layout: bgl,
          entries: [
            { binding: 0, resource: { buffer: fin } },
            { binding: 1, resource: { buffer: fout } },
            { binding: 2, resource: { buffer: macro } },
            { binding: 3, resource: { buffer: turbBuf } },
            { binding: 4, resource: { buffer: paramsBuf, offset: 0, size: 256 } },
          ],
        });
      const bgA = mkBG(fA, fB);
      const bgB = mkBG(fB, fA);
      let ping = true;
      for (let step = 0; step < STEPS; step++) {
        const dd = new Float32Array(d);
        dd[11] = step + 1;
        device.queue.writeBuffer(paramsBuf, step * 256, dd);
        const enc = device.createCommandEncoder();
        const pass = enc.beginComputePass();
        pass.setPipeline(pipe);
        pass.setBindGroup(0, ping ? bgA : bgB, [step * 256]);
        pass.dispatchWorkgroups(Math.ceil(NX / 8), Math.ceil(NY / 8), Math.ceil(NZ / 4));
        pass.end();
        device.queue.submit([enc.finish()]);
        ping = !ping;
      }
      await device.queue.onSubmittedWorkDone();
      const staging = device.createBuffer({
        size: nCells * 16,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });
      const enc = device.createCommandEncoder();
      enc.copyBufferToBuffer(macro, 0, staging, 0, nCells * 16);
      device.queue.submit([enc.finish()]);
      await staging.mapAsync(GPUMapMode.READ);
      const out = Array.from(new Float32Array(staging.getMappedRange().slice(0)));
      staging.unmap();
      return { macro: out };
    },
    {
      shaderCode: shader,
      initArr: Array.from(initF64),
      NX,
      NY,
      NZ,
      STEPS,
    },
  );

  expect(gpuMacro.error).toBeUndefined();
  const gpu = (gpuMacro as { macro: number[] }).macro;

  let maxDiff = 0;
  let worst = '';
  let compared = 0;
  for (let z = MARGIN; z < NZ - MARGIN; z++)
    for (let y = MARGIN; y < NY - MARGIN; y++)
      for (let x = MARGIN; x < NX - MARGIN; x++) {
        compared++;
        const c = (z * NY + y) * NX + x;
        for (let k = 0; k < 4; k++) {
          const diff = Math.abs(gpu[c * 4 + k] - refMacro[c * 4 + k]);
          if (diff > maxDiff) {
            maxDiff = diff;
            worst = `cell(${x},${y},${z}) comp${k} gpu=${gpu[c * 4 + k]} ref=${refMacro[c * 4 + k]}`;
          }
        }
      }
  // f32 GPU vs f64 CPU after 8 steps: expect ~1e-6..1e-5; 2e-4 catches real bugs
  console.log(`KERNEL maxDiff=${maxDiff.toExponential(3)} (${worst}) compared=${compared} cells`);
  test.info().annotations.push({ type: 'kernel-maxdiff', description: String(maxDiff) });
  expect(compared).toBeGreaterThan(100); // guard against a vacuous comparison loop
  expect(maxDiff, worst).toBeLessThan(2e-4);
});
