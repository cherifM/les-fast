import { describe, it, expect } from 'vitest';
import { parseEra5Csv, calcStats } from '../src/components/Era5Importer';

describe('ERA5 CSV parser', () => {
  it('parses u100/v100 columns and derives FROM direction', () => {
    // u=+3, v=+4 → speed 5, blowing FROM atan2(-3,-4) ≈ 216.9°
    const { records, level, error } = parseEra5Csv('time,u100,v100\n2020-01-01,3,4\n');
    expect(error).toBeUndefined();
    expect(level).toBe('100 m');
    expect(records).toHaveLength(1);
    expect(records[0].speed).toBeCloseTo(5, 10);
    expect(records[0].dir).toBeCloseTo(216.87, 1);
  });

  it('parses pre-computed wspd/wdir and semicolon delimiter', () => {
    const { records, level } = parseEra5Csv('time;wspd;wdir\n2020-01-01;7.5;270\n');
    expect(level).toBe('direct');
    expect(records[0]).toEqual({ speed: 7.5, dir: 270 });
  });

  it('falls back to u10/v10', () => {
    const { level } = parseEra5Csv('u10,v10\n1,0\n');
    expect(level).toBe('10 m');
  });

  it('errors on missing wind columns', () => {
    const { records, error } = parseEra5Csv('foo,bar\n1,2\n');
    expect(records).toHaveLength(0);
    expect(error).toContain('Could not find wind columns');
  });

  it('skips rows with NaN components', () => {
    const { records } = parseEra5Csv('u100,v100\n,4\n3,4\n');
    expect(records).toHaveLength(1);
  });

  it('calcStats handles very large record sets without RangeError', () => {
    const records = Array.from({ length: 200_000 }, (_, i) => ({
      speed: (i % 25) + 0.5,
      dir: (i * 7) % 360,
    }));
    expect(() => calcStats(records)).not.toThrow();
    const stats = calcStats(records)!;
    expect(stats.maxSpd).toBe(24.5);
    expect(stats.n).toBe(200_000);
  });
});
