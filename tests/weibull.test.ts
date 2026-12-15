import { describe, it, expect } from 'vitest';
import { fitWeibull, weibullPDF } from '../src/utils/weibull';

/** Deterministic Weibull quantiles (no RNG): v_i = c·(−ln(1−q_i))^(1/k) */
function quantileSample(k: number, c: number, n: number): number[] {
  return Array.from({ length: n }, (_, i) => {
    const q = (i + 0.5) / n;
    return c * Math.pow(-Math.log(1 - q), 1 / k);
  });
}

describe('Weibull MLE fit', () => {
  it('recovers k and c from synthetic samples', () => {
    const fit = fitWeibull(quantileSample(2.3, 9, 400));
    expect(fit).not.toBeNull();
    expect(fit!.k).toBeGreaterThan(2.1);
    expect(fit!.k).toBeLessThan(2.5);
    expect(fit!.c).toBeGreaterThan(8.5);
    expect(fit!.c).toBeLessThan(9.5);
  });

  it('recovers Rayleigh (k≈2) data', () => {
    const fit = fitWeibull(quantileSample(2, 10, 400));
    expect(fit!.k).toBeGreaterThan(1.85);
    expect(fit!.k).toBeLessThan(2.15);
  });

  it('returns null for degenerate inputs', () => {
    expect(fitWeibull([])).toBeNull();
    expect(fitWeibull([5, 6, 7])).toBeNull();            // too few
    expect(fitWeibull(Array(50).fill(8))).toBeNull();    // zero variance
  });

  it('PDF integrates to ~1', () => {
    const fit = fitWeibull(quantileSample(2.3, 9, 800))!;
    let sum = 0;
    const dv = 0.01;
    for (let v = 0; v < 80; v += dv) sum += weibullPDF(v, fit.k, fit.c) * dv;
    expect(sum).toBeGreaterThan(0.98);
    expect(sum).toBeLessThan(1.02);
    expect(weibullPDF(-1, fit.k, fit.c)).toBe(0);
  });
});
