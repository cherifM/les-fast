// Wake iso-surface extraction: marching tetrahedra over the velocity-deficit
// field derived from the solver macro buffer, plus a small GPU readback
// helper. Pure meshing core is unit-tested; GPU part is a thin wrapper.

export interface IsoMesh {
  positions: Float32Array<ArrayBuffer>;
  normals: Float32Array<ArrayBuffer>;
  colors: Float32Array<ArrayBuffer>;
  triangleCount: number;
}

type V3 = [number, number, number];

// Cube corners (x,y,z offsets), 6 tetrahedra around the 0–6 main diagonal
// (consistent decomposition → crack-free surface).
const CORNERS: V3[] = [
  [0, 0, 0],
  [1, 0, 0],
  [1, 1, 0],
  [0, 1, 0],
  [0, 0, 1],
  [1, 0, 1],
  [1, 1, 1],
  [0, 1, 1],
];
const TETS: [number, number, number, number][] = [
  [0, 1, 2, 6],
  [0, 2, 3, 6],
  [0, 3, 7, 6],
  [0, 7, 4, 6],
  [0, 4, 5, 6],
  [0, 5, 1, 6],
];

/** Deficit colour ramp (matches the slice wakeCol direction: blue→red). */
function deficitColor(t: number, out: Float32Array, o: number) {
  const c = Math.min(1, Math.max(0, t));
  out[o] = 0.1 + 0.9 * c;
  out[o + 1] = 0.45 * (1 - Math.abs(c - 0.5) * 1.6);
  out[o + 2] = 1.0 - 0.85 * c;
}

/**
 * Marching tetrahedra over `field` (length nx*ny*nz, row-major z*y*x).
 * Cells are visited with the given stride (positions are in lattice units).
 * Triangles are emitted with field-gradient normals and deficit colours.
 */
export function buildIsoMesh(
  field: Float32Array,
  nx: number,
  ny: number,
  nz: number,
  isoLevel: number,
  stride = 1,
  maxTriangles = 80_000,
): IsoMesh {
  const positions: number[] = [];
  const normals: number[] = [];
  const colors: number[] = [];
  const s = Math.max(1, Math.round(stride));
  const at = (x: number, y: number, z: number) => field[(z * ny + y) * nx + x];

  const gradAt = (x: number, y: number, z: number): V3 => {
    const xm = Math.max(x - s, 0),
      xp = Math.min(x + s, nx - 1);
    const ym = Math.max(y - s, 0),
      yp = Math.min(y + s, ny - 1);
    const zm = Math.max(z - s, 0),
      zp = Math.min(z + s, nz - 1);
    return [
      (at(xp, y, z) - at(xm, y, z)) / Math.max(xp - xm, 1),
      (at(x, yp, z) - at(x, ym, z)) / Math.max(yp - ym, 1),
      (at(x, y, zp) - at(x, y, zm)) / Math.max(zp - zm, 1),
    ];
  };

  let triCount = 0;
  const pushTri = (pts: V3[], grads: V3[], avgF: number) => {
    if (triCount >= maxTriangles) return;
    // Face normal from winding; flip so it points along -gradient (outward
    // from the high-deficit region).
    const [a, b, c] = pts;
    const u: V3 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    const v: V3 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let fn: V3 = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    const gAvg: V3 = [
      (grads[0][0] + grads[1][0] + grads[2][0]) / 3,
      (grads[0][1] + grads[1][1] + grads[2][1]) / 3,
      (grads[0][2] + grads[1][2] + grads[2][2]) / 3,
    ];
    if (fn[0] * gAvg[0] + fn[1] * gAvg[1] + fn[2] * gAvg[2] > 0) {
      fn = [-fn[0], -fn[1], -fn[2]];
      pts = [a, c, b];
      grads = [grads[0], grads[2], grads[1]];
    }
    const tCol =
      isoLevel < 1 ? Math.min(1, Math.max(0, (avgF - isoLevel) / Math.max(1 - isoLevel, 1e-6))) : 0;
    for (let i = 0; i < 3; i++) {
      positions.push(pts[i][0], pts[i][1], pts[i][2]);
      const g = grads[i];
      const gl = Math.hypot(g[0], g[1], g[2]);
      if (gl > 1e-12) normals.push(g[0] / gl, g[1] / gl, g[2] / gl);
      else normals.push(fn[0], fn[1], fn[2]);
      const tmp = [0, 0, 0];
      deficitColor(tCol, tmp as unknown as Float32Array, 0);
      colors.push(tmp[0], tmp[1], tmp[2]);
    }
    triCount++;
  };

  for (let z = 0; z + s < nz && triCount < maxTriangles; z += s) {
    for (let y = 0; y + s < ny && triCount < maxTriangles; y += s) {
      for (let x = 0; x + s < nx && triCount < maxTriangles; x += s) {
        // Corner values/positions/gradients for this cell
        const cf: number[] = new Array(8);
        const cp: V3[] = new Array(8);
        const cg: V3[] = new Array(8);
        let anyIn = false,
          anyOut = false;
        for (let ci = 0; ci < 8; ci++) {
          const [ox, oy, oz] = CORNERS[ci];
          const px = x + ox * s,
            py = y + oy * s,
            pz = z + oz * s;
          cp[ci] = [px, py, pz];
          cf[ci] = at(px, py, pz);
          cg[ci] = gradAt(px, py, pz);
          if (cf[ci] > isoLevel) anyIn = true;
          else anyOut = true;
        }
        if (!anyIn || !anyOut) continue;

        for (const tet of TETS) {
          if (triCount >= maxTriangles) break;
          const inside = tet.filter((i) => cf[i] > isoLevel);
          const outside = tet.filter((i) => cf[i] <= isoLevel);
          if (inside.length === 0 || outside.length === 4) continue;
          const interp = (i: number, j: number): V3 => {
            const fi = cf[i],
              fj = cf[j];
            const t = Math.abs(fj - fi) > 1e-12 ? (isoLevel - fi) / (fj - fi) : 0.5;
            const pi = cp[i],
              pj = cp[j];
            return [
              pi[0] + (pj[0] - pi[0]) * t,
              pi[1] + (pj[1] - pi[1]) * t,
              pi[2] + (pj[2] - pi[2]) * t,
            ];
          };
          const interpG = (i: number, j: number): V3 => {
            const fi = cf[i],
              fj = cf[j];
            const t = Math.abs(fj - fi) > 1e-12 ? (isoLevel - fi) / (fj - fi) : 0.5;
            const gi = cg[i],
              gj = cg[j];
            return [
              gi[0] + (gj[0] - gi[0]) * t,
              gi[1] + (gj[1] - gi[1]) * t,
              gi[2] + (gj[2] - gi[2]) * t,
            ];
          };
          const avgF = (cf[tet[0]] + cf[tet[1]] + cf[tet[2]] + cf[tet[3]]) / 4;

          if (inside.length === 1) {
            const a = inside[0];
            const pts = outside.map((o) => interp(a, o));
            const gs = outside.map((o) => interpG(a, o));
            pushTri(pts, gs, avgF);
          } else if (inside.length === 3) {
            const a = outside[0];
            const pts = inside.map((o) => interp(o, a));
            const gs = inside.map((o) => interpG(o, a));
            pushTri(pts, gs, avgF);
          } else if (inside.length === 2) {
            const [a, b] = inside;
            const [c, d] = outside;
            const pac = interp(a, c),
              pad = interp(a, d),
              pbd = interp(b, d),
              pbc = interp(b, c);
            const gac = interpG(a, c),
              gad = interpG(a, d),
              gbd = interpG(b, d),
              gbc = interpG(b, c);
            pushTri([pac, pad, pbd], [gac, gad, gbd], avgF);
            pushTri([pac, pbd, pbc], [gac, gbd, gbc], avgF);
          }
        }
      }
    }
  }

  return {
    positions: new Float32Array(positions),
    normals: new Float32Array(normals),
    colors: new Float32Array(colors),
    triangleCount: triCount,
  };
}

/**
 * GPU helper: copies the macro buffer to a staging buffer, computes the
 * deficit field (1 − |u|/uRef), and extracts the iso mesh on CPU.
 */
export class IsoSurfaceExtractor {
  private device: GPUDevice;
  private macroBuffer: GPUBuffer;
  private nx: number;
  private ny: number;
  private nz: number;
  private staging: GPUBuffer;
  private busy = false;

  constructor(device: GPUDevice, macroBuffer: GPUBuffer, nx: number, ny: number, nz: number) {
    this.device = device;
    this.macroBuffer = macroBuffer;
    this.nx = nx;
    this.ny = ny;
    this.nz = nz;
    this.staging = device.createBuffer({
      label: 'iso-staging',
      size: nx * ny * nz * 16,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
  }

  destroy() {
    try {
      this.staging?.destroy();
    } catch {
      /* already destroyed */
    }
  }

  /**
   * @param refSpeedsByZ optional per-height undisturbed speeds (log profile).
   *   Deficit is measured against the local profile speed so the shear layer
   *   itself is not inside the iso-surface — only wake deficits are.
   */
  async extract(
    uRefLat: number,
    isoLevel: number,
    stride = 1,
    refSpeedsByZ?: Float32Array,
  ): Promise<IsoMesh | null> {
    if (this.busy) return null;
    this.busy = true;
    try {
      const bytes = this.nx * this.ny * this.nz * 16;
      const enc = this.device.createCommandEncoder({ label: 'iso-copy' });
      enc.copyBufferToBuffer(this.macroBuffer, 0, this.staging, 0, bytes);
      this.device.queue.submit([enc.finish()]);
      await this.staging.mapAsync(GPUMapMode.READ);
      const macro = new Float32Array(this.staging.getMappedRange().slice(0));
      this.staging.unmap();
      const n = this.nx * this.ny * this.nz;
      const field = new Float32Array(n);
      const plane = this.nx * this.ny;
      const invHub = 1 / Math.max(uRefLat, 1e-6);
      for (let i = 0; i < n; i++) {
        const ux = macro[i * 4 + 1],
          uy = macro[i * 4 + 2],
          uz = macro[i * 4 + 3];
        const iz = Math.floor(i / plane);
        if (iz < 10) {
          // Sub-rotor near-ground layer: the coarse-grid wall profile sits
          // below the log-law reference there, which would otherwise form a
          // domain-wide sheet. Rotor discs start at hubHeight−R ≥ 12 cells
          // on all presets, so wake cores are unaffected.
          field[i] = 0;
          continue;
        }
        const ref = refSpeedsByZ ? Math.max(refSpeedsByZ[iz] ?? 0, 0.3 * uRefLat, 1e-6) : uRefLat;
        const inv = refSpeedsByZ ? 1 / ref : invHub;
        field[i] = 1 - Math.sqrt(ux * ux + uy * uy + uz * uz) * inv;
      }
      return buildIsoMesh(field, this.nx, this.ny, this.nz, isoLevel, stride);
    } catch {
      return null;
    } finally {
      this.busy = false;
    }
  }
}
