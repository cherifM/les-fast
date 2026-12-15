import { describe, it, expect } from 'vitest';
import { inflowProfileScale, psiM } from '../src/solver/lbmD3Q19';

describe('ABL inflow profile (log-law + stability)', () => {
  const hub = 24,
    z0 = 0.5;

  it('is exactly 1 at the hub/reference height (any stability)', () => {
    for (const L of [0, 40, -40, 500]) {
      expect(inflowProfileScale(hub, hub, z0, L)).toBeCloseTo(1, 10);
    }
  });

  it('increases monotonically with height', () => {
    let prev = -Infinity;
    for (const z of [0.6, 1, 2, 4, 8, 16, 24, 32, 48]) {
      const s = inflowProfileScale(z, hub, z0, 0);
      expect(s).toBeGreaterThan(prev);
      prev = s;
    }
    expect(inflowProfileScale(2, hub, z0, 0)).toBeLessThan(1);
    expect(inflowProfileScale(48, hub, z0, 0)).toBeGreaterThan(1);
  });

  it('stable stratification (L>0) suppresses low-level wind vs neutral', () => {
    const neutral = inflowProfileScale(2, hub, z0, 0);
    const stable = inflowProfileScale(2, hub, z0, 40);
    expect(stable).toBeLessThan(neutral);
  });

  it('unstable stratification (L<0) enhances low-level wind vs neutral', () => {
    const neutral = inflowProfileScale(2, hub, z0, 0);
    const unstable = inflowProfileScale(2, hub, z0, -40);
    expect(unstable).toBeGreaterThan(neutral);
  });

  it('psiM: 0 at neutral, negative stable, positive unstable', () => {
    expect(psiM(0)).toBeCloseTo(0, 10);
    expect(psiM(0.5)).toBeLessThan(0);
    expect(psiM(-0.1)).toBeGreaterThan(0);
  });
});
