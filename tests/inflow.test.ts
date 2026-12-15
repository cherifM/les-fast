import { describe, it, expect } from 'vitest';
import {
  inflowProfileScale,
  psiM,
  charnockZ0,
  effectiveRoughness,
  type SolverParams,
} from '../src/solver/lbmD3Q19';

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

  it('Charnock z0 grows with wind speed and alpha, shrinks with hub height', () => {
    const z0 = charnockZ0(0.014, 0.1, 24); // 10 m/s at hub
    // Real ocean Charnock z0 ~1e-4 m ⇒ ~1e-5 cells at 10 m/cell (sub-grid;
    // downstream WGSL/TS clamps apply a 0.1-cell floor when used).
    expect(z0).toBeGreaterThan(0);
    expect(z0).toBeLessThan(0.01);
    expect(charnockZ0(0.014, 0.2, 24)).toBeGreaterThan(z0); // 20 m/s
    expect(charnockZ0(0.028, 0.1, 24)).toBeGreaterThan(z0); // larger alpha
    expect(charnockZ0(0.014, 0.1, 48)).toBeLessThan(z0); // higher hub -> smaller u*/U
  });

  it('effectiveRoughness passes through >=0 and maps negatives via Charnock', () => {
    const base: SolverParams = {
      nx: 32,
      ny: 32,
      nz: 24,
      dx: 1,
      dt: 1,
      windSpeed: 0.1,
      windDirectionDeg: 270,
      turbulenceIntensity: 0.08,
      smagorinskyCs: 0.17,
      wakeStrength: 0.72,
      yawOffset: 0,
    };
    expect(effectiveRoughness({ ...base, roughness: 0.7 })).toBe(0.7);
    const auto = effectiveRoughness({ ...base, roughness: -0.014, hubHeight: 24 });
    expect(auto).toBeGreaterThan(0);
    expect(auto).toBeLessThan(0.01);
  });

  it('psiM: 0 at neutral, negative stable, positive unstable', () => {
    expect(psiM(0)).toBeCloseTo(0, 10);
    expect(psiM(0.5)).toBeLessThan(0);
    expect(psiM(-0.1)).toBeGreaterThan(0);
  });
});
