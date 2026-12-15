import { describe, it, expect } from 'vitest';
import {
  presetLayout,
  serializeLayout,
  parseLayoutJson,
  LAYOUT_PRESETS,
} from '../src/data/layoutPresets';

const DOM = { nx: 128, ny: 96, nz: 48 };

describe('Layout presets', () => {
  it('grid_5x2 has 10 turbines, staggered has 8 (offset middle column), cluster_3 has 9', () => {
    expect(presetLayout('grid_5x2', DOM.nx, DOM.ny, DOM.nz)).toHaveLength(10);
    expect(presetLayout('staggered_3x3', DOM.nx, DOM.ny, DOM.nz)).toHaveLength(8);
    expect(presetLayout('cluster_3', DOM.nx, DOM.ny, DOM.nz)).toHaveLength(9);
  });

  it('all preset turbines lie inside the domain', () => {
    for (const p of LAYOUT_PRESETS) {
      for (const t of presetLayout(p.id, DOM.nx, DOM.ny, DOM.nz)) {
        expect(t.x).toBeGreaterThanOrEqual(0);
        expect(t.x).toBeLessThan(DOM.nx);
        expect(t.y).toBeGreaterThanOrEqual(0);
        expect(t.y).toBeLessThan(DOM.ny);
        expect(t.hubHeight).toBeGreaterThan(0);
        expect(t.hubHeight).toBeLessThan(DOM.nz);
        expect(t.radius).toBeGreaterThan(0);
      }
    }
  });
});

describe('Layout JSON round-trip', () => {
  it('serialize → parse preserves positions on the same domain', () => {
    const ts = presetLayout('staggered_3x3', DOM.nx, DOM.ny, DOM.nz);
    const json = serializeLayout(ts, DOM.nx, DOM.ny, DOM.nz);
    const res = parseLayoutJson(json, DOM);
    expect(res.error).toBeUndefined();
    expect(res.scaled).toBe(false);
    expect(res.turbines).toHaveLength(ts.length);
    res.turbines!.forEach((t, i) => {
      expect(t.x).toBe(ts[i].x);
      expect(t.y).toBe(ts[i].y);
      expect(t.radius).toBeCloseTo(ts[i].radius, 5);
    });
  });

  it('scales positions when the domain differs', () => {
    const ts = presetLayout('grid_5x2', DOM.nx, DOM.ny, DOM.nz);
    const json = serializeLayout(ts, DOM.nx, DOM.ny, DOM.nz);
    const big = { nx: 256, ny: 192, nz: 96 };
    const res = parseLayoutJson(json, big);
    expect(res.scaled).toBe(true);
    expect(res.turbines![0].x).toBeGreaterThan(ts[0].x);
    for (const t of res.turbines!) {
      expect(t.x).toBeLessThan(big.nx);
      expect(t.y).toBeLessThan(big.ny);
    }
  });

  it('rejects invalid input', () => {
    expect(parseLayoutJson('not json', DOM).error).toBeDefined();
    expect(parseLayoutJson('{"turbines":[]}', DOM).error).toContain('no turbines');
    expect(parseLayoutJson('{"turbines":[{"x":1}]}', DOM).error).toContain('Turbine 1');
    expect(parseLayoutJson('{"nope":1}', DOM).error).toBeDefined();
  });
});
