import { describe, it, expect } from 'vitest';
import {
  monteCarloAep,
  computeFarmAep,
  scaleProbs,
  percentile,
  mulberry32,
} from '../src/utils/monteCarloAep';
import { weibullPDF } from '../src/utils/weibull';

const PROBS = Array.from({ length: 26 }, (_, v) => weibullPDF(v, 2.2, 9.5));

describe('Monte Carlo AEP', () => {
  it('percentile interpolates correctly', () => {
    const s = [0, 10, 20, 30, 40];
    expect(percentile(s, 0)).toBe(0);
    expect(percentile(s, 0.5)).toBe(20);
    expect(percentile(s, 1)).toBe(40);
    expect(percentile(s, 0.9)).toBeCloseTo(36, 10);
    expect(percentile([], 0.5)).toBe(0);
  });

  it('scaleProbs(1) is the identity (normalised); scale 2 shifts mass up', () => {
    const meanBin = (p: number[]) => {
      const tot = p.reduce((s, x) => s + x, 0);
      return p.reduce((s, x, i) => s + x * i, 0) / tot;
    };
    const id = scaleProbs(PROBS, 1);
    expect(id.reduce((s, x) => s + x, 0)).toBeCloseTo(1, 10);
    expect(meanBin(id)).toBeCloseTo(meanBin(PROBS), 6);
    expect(meanBin(scaleProbs(PROBS, 2))).toBeGreaterThan(meanBin(PROBS) * 1.5);
    expect(meanBin(scaleProbs(PROBS, 0.5))).toBeLessThan(meanBin(PROBS));
  });

  it('zero uncertainty collapses to the deterministic AEP', () => {
    const base = computeFarmAep(PROBS, 40e6, 12);
    const mc = monteCarloAep({
      probs: PROBS,
      farmPRated: 40e6,
      vRated: 12,
      samples: 200,
      seed: 7,
      speedSigma: 0,
      wakeSigma: 0,
    });
    expect(mc.p10).toBeCloseTo(base, 0);
    expect(mc.p50).toBeCloseTo(base, 0);
    expect(mc.p90).toBeCloseTo(base, 0);
  });

  it('with default sigmas: deterministic per seed, P10 < P50 < P90, sensible spread', () => {
    const opts = { probs: PROBS, farmPRated: 40e6, vRated: 12, samples: 1000, seed: 42 };
    const a = monteCarloAep(opts);
    const b = monteCarloAep(opts);
    expect(a).toEqual(b); // seeded PRNG → reproducible
    expect(a.p10).toBeLessThan(a.p50);
    expect(a.p50).toBeLessThan(a.p90);
    // Combined σ ≈ 6.5% on speed → AEP (∝ ~v³ below rated) spread is wider;
    // P90/P10 should be a healthy but not absurd ratio.
    const ratio = a.p90 / a.p10;
    expect(ratio).toBeGreaterThan(1.3);
    expect(ratio).toBeLessThan(3.5);
    // Histogram covers all samples
    expect(a.histCounts.reduce((s, c) => s + c, 0)).toBe(1000);
    expect(a.histEdges.length).toBe(a.histCounts.length + 1);
    // Median stays near the deterministic estimate
    const base = computeFarmAep(PROBS, 40e6, 12);
    expect(a.p50 / base).toBeGreaterThan(0.85);
    expect(a.p50 / base).toBeLessThan(1.15);
  });

  it('mulberry32 is deterministic and bounded in [0,1)', () => {
    const r1 = mulberry32(123);
    const r2 = mulberry32(123);
    for (let i = 0; i < 100; i++) {
      const x = r1(),
        y = r2();
      expect(x).toBe(y);
      expect(x).toBeGreaterThanOrEqual(0);
      expect(x).toBeLessThan(1);
    }
  });
});
