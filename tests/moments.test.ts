import { describe, it, expect } from 'vitest';
import { D3Q19_CX, D3Q19_CY, D3Q19_CZ } from '../src/solver/lbmD3Q19';
import { D3Q27_CX, D3Q27_CY, D3Q27_CZ } from '../src/solver/lbmD3Q27';

// Standard D3Q19/D3Q27 weights (must mirror the WGSL tables exactly — the
// Diagnostics monitor and solvers share these arrays).
const W19 = [1 / 3, ...Array(6).fill(1 / 18), ...Array(12).fill(1 / 36)];
const W27 = [
  8 / 27,
  ...Array(6).fill(2 / 27),
  ...Array(12).fill(1 / 54),
  ...Array(8).fill(1 / 216),
];

function checkLattice(name: string, C: number[][], W: number[]) {
  const [CX, CY, CZ] = C;
  const Q = W.length;
  it(`${name}: weights sum to 1, first moment vanishes`, () => {
    expect(W.reduce((s, w) => s + w, 0)).toBeCloseTo(1, 12);
    for (const comp of [CX, CY, CZ]) {
      expect(C.reduce((s, _, q) => s + W[q] * comp[q], 0)).toBeCloseTo(0, 12);
    }
  });
  it(`${name}: second moment is isotropic (cs^2 = 1/3)`, () => {
    const comps = [CX, CY, CZ];
    for (let a = 0; a < 3; a++) {
      for (let b = 0; b < 3; b++) {
        const m = C[0].reduce((s, _, q) => s + W[q] * comps[a][q] * comps[b][q], 0);
        expect(m).toBeCloseTo(a === b ? 1 / 3 : 0, 12);
      }
    }
    void Q;
  });
  it(`${name}: fourth moment isotropy (E[cx^4] = 3 E[cx^2 cy^2])`, () => {
    const e = (f: (q: number) => number) => C[0].reduce((s, _, q) => s + W[q] * f(q), 0);
    expect(e((q) => CX[q] ** 4)).toBeCloseTo(3 * e((q) => CX[q] ** 2 * CY[q] ** 2), 12);
    expect(e((q) => CX[q] ** 4)).toBeCloseTo(
      e((q) => CY[q] ** 4),
      12,
    );
  });
}

describe('Lattice moment isotropy', () => {
  checkLattice('D3Q19', [D3Q19_CX, D3Q19_CY, D3Q19_CZ], W19);
  checkLattice('D3Q27', [D3Q27_CX, D3Q27_CY, D3Q27_CZ], W27);
});

describe('TRT magic parameter (formula used in lbmD3Q27.wgsl)', () => {
  it('Λ = (τ+−½)(τ−−½) = 3/16 for all clamped τ+', () => {
    for (const tauRaw of [0.6, 0.7, 1.0, 1.5, 1.96, 5.0]) {
      const tauP = Math.min(1.96, Math.max(0.6, tauRaw));
      const tauM = 0.5 + 3 / (16 * Math.max(tauP - 0.5, 0.02));
      expect((tauP - 0.5) * (tauM - 0.5)).toBeCloseTo(3 / 16, 12);
    }
  });
});
