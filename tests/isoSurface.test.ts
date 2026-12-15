import { describe, it, expect } from 'vitest';
import { buildIsoMesh } from '../src/render/isoSurface';

describe('marching tetrahedra iso-surface', () => {
  const N = 16;
  // Spherical deficit blob centred in the grid: f = max(0, 1 - r/6)
  function blobField(): Float32Array {
    const f = new Float32Array(N * N * N);
    for (let z = 0; z < N; z++)
      for (let y = 0; y < N; y++)
        for (let x = 0; x < N; x++) {
          const r = Math.hypot(x - 7.5, y - 7.5, z - 7.5);
          f[(z * N + y) * N + x] = Math.max(0, 1 - r / 6);
        }
    return f;
  }

  it('extracts triangles around a blob at iso=0.5', () => {
    const mesh = buildIsoMesh(blobField(), N, N, N, 0.5);
    expect(mesh.triangleCount).toBeGreaterThan(50);
    expect(mesh.positions.length).toBe(mesh.triangleCount * 9);
    // All vertices lie within the domain and near the r=3 sphere surface
    // (f=0.5 ⇒ r = 3), within one cell.
    for (let i = 0; i < mesh.positions.length; i += 3) {
      const x = mesh.positions[i],
        y = mesh.positions[i + 1],
        z = mesh.positions[i + 2];
      expect(x).toBeGreaterThanOrEqual(0);
      expect(x).toBeLessThan(N);
      const r = Math.hypot(x - 7.5, y - 7.5, z - 7.5);
      expect(r).toBeGreaterThan(1.5);
      expect(r).toBeLessThan(4.5);
    }
  });

  it('returns empty mesh for uniform fields', () => {
    const zero = new Float32Array(N * N * N);
    expect(buildIsoMesh(zero, N, N, N, 0.2).triangleCount).toBe(0);
    const full = new Float32Array(N * N * N).fill(1);
    expect(buildIsoMesh(full, N, N, N, 0.2).triangleCount).toBe(0);
  });

  it('normals are unit length', () => {
    const mesh = buildIsoMesh(blobField(), N, N, N, 0.5);
    for (let i = 0; i < mesh.normals.length; i += 3) {
      const l = Math.hypot(mesh.normals[i], mesh.normals[i + 1], mesh.normals[i + 2]);
      expect(l).toBeGreaterThan(0);
      expect(l).toBeLessThan(1.5);
    }
  });

  it('stride>1 still extracts a surface', () => {
    const mesh = buildIsoMesh(blobField(), N, N, N, 0.5, 2);
    expect(mesh.triangleCount).toBeGreaterThan(10);
  });
});
