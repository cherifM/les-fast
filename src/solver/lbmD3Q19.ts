import shaderCode from './lbmD3Q19.wgsl?raw';

// ── Physical → lattice conversion ────────────────────────────
// Target lattice Mach number: Ma_lat ≈ 0.10  (stable, low compressibility)
// u_lat = windSpeedMs × PHYS_TO_LAT
export const PHYS_TO_LAT = 0.01; // 10 m/s → 0.10 lat. vel.

/** Turbine buffer capacity: buffers are preallocated for this many turbines
 *  so turbines can be added/removed at runtime (3D direct manipulation)
 *  without recreating GPU buffers/bind groups. */
export const MAX_TURBINES = 64;

export type SolverParams = {
  nx: number;
  ny: number;
  nz: number;
  dx: number;
  dt: number;
  windSpeed: number; // lattice velocity (use PHYS_TO_LAT)
  windDirectionDeg: number;
  turbulenceIntensity: number;
  smagorinskyCs: number;
  wakeStrength: number;
  yawOffset: number;
  // Physics add-ons (all optional, default to neutral conditions)
  coriolisF?: number; // 2Ω sin(lat) in lattice units (default 0)
  roughness?: number; // roughness length z0 in lattice cells (default 0.5)
  stabilityL?: number; // Monin-Obukhov length in cells; >0 stable (default 0=neutral)
  hubHeight?: number; // reference (hub) height in cells for the log-law profile (default nz*0.5)
  geoForce?: number; // geostrophic pressure-gradient accel. along mean wind (default 0)
  bulkOmega?: number; // target bulk-mode relaxation rate ω_b; <ω⁺ raises bulk viscosity (default 0.7)
  spongeDown?: number; // downstream sponge gain (default 0.03)
  spongeTop?: number; // top damping-layer gain (default 0.02)
};

// ── Shared ABL inflow profile (log-law + Monin-Obukhov ψm) ────
// Must mirror inflowSpeed()/psiM() in both WGSL shaders.
export function psiM(zeta: number): number {
  if (zeta > 0) return -5 * zeta; // stable (Businger-Dyer, φm=1+5ζ)
  const x = Math.pow(1 - 16 * zeta, 0.25); // unstable
  return 2 * Math.log((1 + x) / 2) + Math.log((1 + x * x) / 2) - 2 * Math.atan(x) + Math.PI / 2;
}
/**
 * Charnock roughness z0 (cells) for α = −roughness (negative sentinel):
 * fixed-point solve of z0 = α·u*²/(g·Δx) with u* from the neutral log law
 * at hub height. Δx = 10 m/cell (rotor-scale convention), g = 9.81 m/s².
 */
export function charnockZ0(alpha: number, windSpeedLat: number, hubCells: number): number {
  const Uphys = Math.max(windSpeedLat, 1e-6) / PHYS_TO_LAT; // m/s at hub
  let z0 = 0.5;
  for (let i = 0; i < 80; i++) {
    const ustar = (0.4 * Uphys) / Math.max(Math.log(Math.max(hubCells, 1.01) / z0), 0.05);
    const next = (alpha * ustar * ustar) / (9.81 * 10);
    const clamped = Math.min(Math.max(next, 1e-6), Math.max(hubCells * 0.5, 1e-6));
    if (Math.abs(clamped - z0) < 1e-12) {
      z0 = clamped;
      break;
    }
    z0 = clamped;
  }
  return z0;
}

/** Effective roughness (cells): negative params.roughness = Charnock α. */
export function effectiveRoughness(p: SolverParams): number {
  const r = p.roughness ?? 0.5;
  if (r >= 0) return r;
  return charnockZ0(-r, Math.max(p.windSpeed, 1e-6), p.hubHeight ?? p.nz * 0.5);
}

/** Wind-speed scale at height z (cells) relative to the hub-height reference. */
export function inflowProfileScale(
  zCells: number,
  hubCells: number,
  roughness: number,
  stabilityL: number,
): number {
  const z0 = Math.max(roughness, 0.1);
  const z = Math.max(zCells, z0 * 1.01);
  const zRef = Math.max(hubCells, z0 * 1.01);
  const L = Math.abs(stabilityL) < 0.5 ? 0 : stabilityL;
  const psi = (zz: number) => (L === 0 ? 0 : psiM(zz / L));
  const num = Math.log(z / z0) - psi(z);
  const den = Math.max(Math.log(zRef / z0) - psi(zRef), 0.001);
  return num / den;
}

/**
 * Bastankhah–Porté-Agel Gaussian wake deficit (centreline-weighted), used to
 * initialise the velocity field with developed wakes instead of uniform ABL
 * flow — removes most of the wake spin-up transient. Mirrors
 * `gaussianDeficit` in WakeComparisonPanel (same formula, solver-local copy
 * so initialisation does not depend on a React component module).
 */
export function gaussianWakeDeficit(
  x: number,
  y: number,
  z: number,
  r0: number,
  ct: number,
  k = 0.04,
): number {
  if (x <= 0) return 0;
  const s = Math.sqrt(Math.max(1 - ct, 0.01));
  const eps = 0.25 * Math.sqrt((1 + s) / (2 * s));
  const sigma = k * x + eps * r0;
  const C = 1 - Math.sqrt(Math.max(1 - ct / (8 * (sigma / r0) ** 2), 0));
  return C * Math.exp(-(y * y + z * z) / (2 * sigma * sigma));
}

/** Farm wake deficit at a point: sqrt of summed squared single-turbine
 *  deficits (capped at 0.95), flow along windDirDeg (FROM convention). */
export function farmWakeDeficit(
  px: number,
  py: number,
  pz: number,
  turbines: readonly Turbine[],
  windDirDeg: number,
  k = 0.04,
): number {
  const a = (windDirDeg * Math.PI) / 180;
  const fx = -Math.sin(a),
    fy = -Math.cos(a);
  let sumSq = 0;
  for (const t of turbines) {
    const dx = px - t.x,
      dy = py - t.y;
    const axial = dx * fx + dy * fy;
    if (axial <= 0) continue;
    const lat = -dx * fy + dy * fx;
    const d = gaussianWakeDeficit(axial, lat, pz - t.hubHeight, t.radius, t.ct, k);
    sumSq += d * d;
  }
  return Math.min(Math.sqrt(sumSq), 0.95);
}

/** Optional GPU timestamp placement for one solver step (perf HUD). */
export interface StepTimestamps {
  querySet: GPUQuerySet;
  beginIndex?: number;
  endIndex?: number;
}

export type Turbine = {
  x: number; // lattice index
  y: number;
  z: number; // base z (typically 0)
  radius: number; // rotor radius in lattice cells
  hubHeight: number; // hub-height lattice index
  ct: number; // thrust coefficient (0.5–0.9)
  yawDeg: number;
};

export { CX as D3Q19_CX, CY as D3Q19_CY, CZ as D3Q19_CZ };
// D3Q19 directions (must match the WGSL shader tables exactly)
const CX = [0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0];
const CY = [0, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 0, 0, 1, -1, 1, -1];
const CZ = [0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, -1, -1, 1, 1, -1, -1, 1];
const W = [
  1 / 3,
  1 / 18,
  1 / 18,
  1 / 18,
  1 / 18,
  1 / 18,
  1 / 18,
  1 / 36,
  1 / 36,
  1 / 36,
  1 / 36,
  1 / 36,
  1 / 36,
  1 / 36,
  1 / 36,
  1 / 36,
  1 / 36,
  1 / 36,
  1 / 36,
];

export class LbmD3Q19Solver {
  readonly device: GPUDevice;
  params: SolverParams;
  readonly turbines: Turbine[];

  // GPU buffers
  fA!: GPUBuffer; // distribution function, ping
  fB!: GPUBuffer; // distribution function, pong
  macro!: GPUBuffer; // (rho, ux, uy, uz) per cell
  paramsBuffer!: GPUBuffer;
  turbineBuffer!: GPUBuffer;

  // Pipeline & bind groups
  private pipeline!: GPUComputePipeline;
  private bgA!: GPUBindGroup; // fA→in, fB→out
  private bgB!: GPUBindGroup; // fB→in, fA→out

  ping = true;
  time = 0;

  // Uniform ring: each sub-step writes its own slot so time-dependent forcing
  // advances per step even when steps are batched into one submit.
  // SLOT = minUniformBufferOffsetAlignment (256); RING ≥ max stepsPerFrame (32).
  private static readonly SLOT = 256;
  private static readonly RING = 32;
  private slot = 0;

  constructor(device: GPUDevice, params: SolverParams, turbines: Turbine[]) {
    // WGSL assumes lattice units (dx=dt=1); fail loudly instead of silently
    // producing wrong forces if that ever changes.
    if (params.dx !== 1 || params.dt !== 1) {
      throw new Error(`LbmD3Q19Solver requires dx=dt=1 (got dx=${params.dx}, dt=${params.dt})`);
    }
    if (params.nx < 2 || params.ny < 2 || params.nz < 2) {
      throw new Error(
        `LbmD3Q19Solver requires nx,ny,nz >= 2 (got ${params.nx}×${params.ny}×${params.nz})`,
      );
    }
    this.device = device;
    this.params = params;
    this.turbines = turbines;
  }

  /** Free all GPU buffers owned by this solver. Safe to call more than once. */
  destroy() {
    for (const b of [this.fA, this.fB, this.macro, this.paramsBuffer, this.turbineBuffer]) {
      try {
        b?.destroy();
      } catch {
        /* already destroyed */
      }
    }
  }

  async initialise() {
    const { nx, ny, nz } = this.params;
    const nCells = nx * ny * nz;
    const Q = 19;
    // Fail clearly (instead of a Dawn OOM) when the domain exceeds device limits
    const needBytes = nCells * Q * 4;
    if (
      needBytes > this.device.limits.maxStorageBufferBindingSize ||
      needBytes > this.device.limits.maxBufferSize
    ) {
      throw new Error(
        `Domain ${nx}×${ny}×${nz} needs ${Math.round(needBytes / 1e6)} MB per distribution buffer, ` +
          `exceeding this GPU's limit of ${Math.round(this.device.limits.maxStorageBufferBindingSize / 1e6)} MB. ` +
          'Choose a smaller domain or the D3Q19 solver.',
      );
    }

    const storageRW = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;

    this.fA = this.device.createBuffer({
      label: 'fA',
      size: nCells * Q * 4,
      usage: storageRW,
    });

    this.fB = this.device.createBuffer({
      label: 'fB',
      size: nCells * Q * 4,
      usage: storageRW,
    });

    this.macro = this.device.createBuffer({
      label: 'macro',
      size: nCells * 4 * 4, // vec4<f32> per cell
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });

    this.paramsBuffer = this.device.createBuffer({
      label: 'solverParams',
      size: LbmD3Q19Solver.SLOT * LbmD3Q19Solver.RING,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.turbineBuffer = this.device.createBuffer({
      label: 'turbines',
      size: Math.max(MAX_TURBINES, this.turbines.length) * 8 * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    this.uploadParams();
    this.uploadTurbines();
    this._initDistributions();
    await this._buildPipeline();
  }

  // ── Compute pipeline & bind groups ───────────────────────────

  private async _buildPipeline() {
    const shaderModule = this.device.createShaderModule({
      label: 'lbm-shader',
      code: shaderCode,
    });
    const info = await shaderModule.getCompilationInfo();
    const errors = info.messages.filter((m) => m.type === 'error');
    if (errors.length)
      throw new Error(`D3Q19 shader error: ${errors[0].message} (line ${errors[0].lineNum})`);

    const bgl = this.device.createBindGroupLayout({
      label: 'lbm-bgl',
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

    this.pipeline = this.device.createComputePipeline({
      label: 'collide-stream',
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [bgl] }),
      compute: { module: shaderModule, entryPoint: 'lbm_collide_stream' },
    });

    const mkBG = (label: string, fin: GPUBuffer, fout: GPUBuffer) =>
      this.device.createBindGroup({
        label,
        layout: bgl,
        entries: [
          { binding: 0, resource: { buffer: fin } },
          { binding: 1, resource: { buffer: fout } },
          { binding: 2, resource: { buffer: this.macro } },
          { binding: 3, resource: { buffer: this.turbineBuffer } },
          {
            binding: 4,
            resource: { buffer: this.paramsBuffer, offset: 0, size: LbmD3Q19Solver.SLOT },
          },
        ],
      });

    this.bgA = mkBG('bgA (fA→in)', this.fA, this.fB);
    this.bgB = mkBG('bgB (fB→in)', this.fB, this.fA);
  }

  // ── CPU-side equilibrium initialisation ──────────────────────

  private _initDistributions() {
    const { nx, ny, nz, dx, windSpeed, windDirectionDeg } = this.params;
    const Q = 19;
    const nCells = nx * ny * nz;
    const rad = (windDirectionDeg * Math.PI) / 180;
    const data = new Float32Array(nCells * Q);

    const ti = this.params.turbulenceIntensity;
    const hubCells = this.params.hubHeight ?? nz * 0.5;
    const z0 = effectiveRoughness(this.params);
    const L = this.params.stabilityL ?? 0;

    for (let iz = 0; iz < nz; iz++) {
      // Same log-law + stability profile the WGSL inflow imposes (no spin-up shock)
      const uScale = windSpeed * inflowProfileScale(iz * dx, hubCells, z0, L);
      const uxBase = -uScale * Math.sin(rad);
      const uyBase = -uScale * Math.cos(rad);

      // Wall damping for initial perturbations
      const damp = Math.min(iz / 6.0, 1.0);

      for (let iy = 0; iy < ny; iy++) {
        for (let ix = 0; ix < nx; ix++) {
          // Multi-scale sinusoidal seed perturbation (divergence-free approx)
          // Provides the initial vorticity structures for LES to develop
          const k1 = 0.098;
          const k2 = 0.196;
          const k3 = 0.524;
          const dux =
            ti *
            uScale *
            damp *
            (Math.sin(k1 * iy + k1 * iz + 1.1) * 0.5 +
              Math.sin(k2 * iy + k2 * iz + 2.3) * 0.25 +
              Math.sin(k3 * iz + k3 * iy + 3.7) * 0.12);
          const duy =
            ti *
            uScale *
            damp *
            (Math.sin(k1 * iz + k1 * iy + 4.2) * 0.5 +
              Math.sin(k2 * iz + k2 * iy + 1.5) * 0.25 +
              Math.sin(k3 * iy + k3 * iz + 5.1) * 0.12);
          const duz =
            ti *
            uScale *
            0.3 *
            damp *
            (Math.sin(k1 * iy + 0.7) * 0.5 + Math.sin(k2 * iy + k2 * iz + 2.9) * 0.25);

          let ux = uxBase + dux;
          let uy = uyBase + duy;
          const uz = duz;
          // Smart init: pre-developed Gaussian wakes (branch exp/smart-init-wake;
          // harness-measured settle 600→100 steps at TI=0, steady power unchanged).
          // Reduce only the streamwise component, scaled by the farm deficit.
          if (this.turbines.length > 0) {
            const def = farmWakeDeficit(ix, iy, iz, this.turbines, windDirectionDeg);
            if (def > 0) {
              const axial = ux * -Math.sin(rad) + uy * -Math.cos(rad);
              ux -= def * axial * -Math.sin(rad);
              uy -= def * axial * -Math.cos(rad);
            }
          }
          const uu = ux * ux + uy * uy + uz * uz;

          const cell = iz * ny * nx + iy * nx + ix;
          for (let q = 0; q < Q; q++) {
            const cu = CX[q] * ux + CY[q] * uy + CZ[q] * uz;
            data[cell * Q + q] = W[q] * 1.0 * (1 + 3 * cu + 4.5 * cu * cu - 1.5 * uu);
          }
        }
      }
    }

    this.device.queue.writeBuffer(this.fA, 0, data);
    this.device.queue.writeBuffer(this.fB, 0, data);
  }

  // ── Parameter uploads ─────────────────────────────────────────

  uploadParams(offset = 0) {
    const p = this.params;
    const data = new Float32Array(21);
    data[0] = p.nx;
    data[1] = p.ny;
    data[2] = p.nz;
    data[3] = p.dx;
    data[4] = p.dt;
    data[5] = p.windSpeed;
    data[6] = p.windDirectionDeg;
    data[7] = p.turbulenceIntensity;
    data[8] = p.smagorinskyCs;
    data[9] = p.wakeStrength;
    data[10] = this.turbines.length;
    data[11] = this.time;
    data[12] = p.yawOffset;
    data[13] = p.coriolisF ?? 0;
    data[14] = effectiveRoughness(p);
    data[15] = p.stabilityL ?? 0;
    data[16] = p.hubHeight ?? p.nz * 0.5;
    data[17] = p.geoForce ?? 0;
    data[18] = p.bulkOmega ?? 0.7;
    data[19] = p.spongeDown ?? 0.03;
    data[20] = p.spongeTop ?? 0.02;
    // Slot 0 is the canonical copy read by external consumers (metrics);
    // per-step writes target rotating slots via the `offset` argument.
    this.device.queue.writeBuffer(this.paramsBuffer, offset, data);
  }

  uploadTurbines() {
    if (this.turbines.length === 0) return;
    const data = new Float32Array(this.turbines.length * 8);
    this.turbines.forEach((t, i) => {
      const o = i * 8;
      data[o + 0] = t.x;
      data[o + 1] = t.y;
      data[o + 2] = t.z;
      data[o + 3] = t.radius;
      data[o + 4] = t.hubHeight;
      data[o + 5] = t.ct;
      data[o + 6] = t.yawDeg;
      data[o + 7] = 0;
    });
    this.device.queue.writeBuffer(this.turbineBuffer, 0, data);
  }

  updateParams(partial: Partial<SolverParams>) {
    Object.assign(this.params, partial);
    this.uploadParams();
  }

  /** Update one turbine's yaw (deg) in the GPU turbine buffer + TS mirror. */
  updateTurbineYaw(index: number, yawDeg: number) {
    const t = this.turbines[index];
    if (!t) return;
    t.yawDeg = yawDeg;
    // Turbine stride 32 B; yawDeg is field 6 (offset 24)
    this.device.queue.writeBuffer(this.turbineBuffer, index * 32 + 24, new Float32Array([yawDeg]));
  }

  // ── One simulation step ───────────────────────────────────────

  step(commandEncoder: GPUCommandEncoder, ts?: StepTimestamps) {
    this.time += 1;
    const off = this.slot * LbmD3Q19Solver.SLOT;
    this.uploadParams(off); // write this step's time to its own ring slot

    const { nx, ny, nz } = this.params;
    const pass = commandEncoder.beginComputePass({
      label: 'lbm-step',
      ...(ts
        ? {
            timestampWrites: {
              querySet: ts.querySet,
              ...(ts.beginIndex !== undefined ? { beginningOfPassWriteIndex: ts.beginIndex } : {}),
              ...(ts.endIndex !== undefined ? { endOfPassWriteIndex: ts.endIndex } : {}),
            },
          }
        : {}),
    });
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.ping ? this.bgA : this.bgB, [off]);
    pass.dispatchWorkgroups(Math.ceil(nx / 8), Math.ceil(ny / 8), Math.ceil(nz / 4));
    pass.end();

    this.ping = !this.ping;
    this.slot = (this.slot + 1) % LbmD3Q19Solver.RING;
  }
}
