import { describe, it, expect } from 'vitest';
import { jensenDeficit, gaussianDeficit, farmDeficit } from '../src/components/WakeComparisonPanel';
import { gaussianWakeDeficit, farmWakeDeficit } from '../src/solver/lbmD3Q19';
import type { Turbine } from '../src/solver/lbmD3Q19';

const SRC: Turbine = { x: 50, y: 50, z: 0, radius: 6, hubHeight: 24, ct: 0.78, yawDeg: 0 };

describe('Analytical wake models', () => {
  it('zero deficit upstream (x <= 0)', () => {
    expect(jensenDeficit(-5, 0, 6, 0.78)).toBe(0);
    expect(gaussianDeficit(-5, 0, 0, 6, 0.78)).toBe(0);
  });

  it('deficit decays downstream and laterally', () => {
    const near = gaussianDeficit(30, 0, 0, 6, 0.78);
    const far = gaussianDeficit(150, 0, 0, 6, 0.78);
    const offAxis = gaussianDeficit(30, 20, 0, 6, 0.78);
    expect(near).toBeGreaterThan(far);
    expect(near).toBeGreaterThan(offAxis);
    expect(near).toBeGreaterThan(0);
    expect(near).toBeLessThan(1);
  });

  it('Jensen deficit is bounded and positive in-wake', () => {
    const d = jensenDeficit(40, 0, 6, 0.78);
    expect(d).toBeGreaterThan(0);
    expect(d).toBeLessThan(0.6);
    expect(jensenDeficit(40, 100, 6, 0.78)).toBe(0); // outside wake radius
  });

  it('farmDeficit: zero turbines → 0; downstream of a turbine → >0 at 270° wind', () => {
    expect(farmDeficit(80, 50, 24, [], 'gaussian', (270 * Math.PI) / 180)).toBe(0);
    // Wind FROM 270° flows toward +x, so (80,50) is downstream of SRC at (50,50)
    const def = farmDeficit(80, 50, 24, [SRC], 'gaussian', (270 * Math.PI) / 180);
    expect(def).toBeGreaterThan(0.05);
    // Upstream point sees no deficit
    expect(farmDeficit(30, 50, 24, [SRC], 'gaussian', (270 * Math.PI) / 180)).toBe(0);
    // Wind FROM 90° flows toward −x: now (30,50) is downstream, (80,50) upstream
    expect(farmDeficit(30, 50, 24, [SRC], 'gaussian', (90 * Math.PI) / 180)).toBeGreaterThan(0.05);
    expect(farmDeficit(80, 50, 24, [SRC], 'gaussian', (90 * Math.PI) / 180)).toBe(0);
  });

  it('solver smart-init deficit mirrors the panel Gaussian model', () => {
    expect(gaussianWakeDeficit(-5, 0, 0, 6, 0.78)).toBe(0);
    expect(gaussianWakeDeficit(30, 0, 0, 6, 0.78)).toBeCloseTo(
      gaussianDeficit(30, 0, 0, 6, 0.78),
      12,
    );
    expect(farmWakeDeficit(80, 50, 24, [SRC], 270)).toBeCloseTo(
      farmDeficit(80, 50, 24, [SRC], 'gaussian', (270 * Math.PI) / 180),
      12,
    );
    expect(farmWakeDeficit(30, 50, 24, [SRC], 270)).toBe(0); // upstream
    expect(farmWakeDeficit(80, 50, 24, [], 270)).toBe(0);
  });
});
