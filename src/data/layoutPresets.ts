// Turbine layout presets + JSON export/import.
// Pure functions (no React) so they can be unit-tested.

import type { Turbine } from '../solver/lbmD3Q19';

export type LayoutPresetId = 'grid_5x2' | 'staggered_3x3' | 'cluster_3';

export const LAYOUT_PRESETS: { id: LayoutPresetId; label: string }[] = [
  { id: 'grid_5x2', label: 'Grid 5×2' },
  { id: 'staggered_3x3', label: 'Staggered (3 cols)' },
  { id: 'cluster_3', label: 'Cluster ×3' },
];

export interface LayoutFile {
  version: 1;
  domain: { nx: number; ny: number; nz: number };
  turbines: Turbine[];
}

function mkTurbine(x: number, y: number, radius: number, hubHeight: number): Turbine {
  return { x, y, z: 0, radius, hubHeight, ct: 0.78, yawDeg: 0 };
}

function clampIntoDomain(t: Turbine, nx: number, ny: number, nz: number): Turbine {
  const m = t.radius + 2;
  return {
    ...t,
    x: Math.max(m, Math.min(nx - m, t.x)),
    y: Math.max(m, Math.min(ny - m, t.y)),
    hubHeight: Math.max(2, Math.min(nz - 2, t.hubHeight)),
  };
}

/** Build a preset layout scaled to the given domain. */
export function presetLayout(id: LayoutPresetId, nx: number, ny: number, nz: number): Turbine[] {
  const radius = Math.max(4, Math.round(nx * 0.047));
  const hub = Math.round(nz * 0.5);
  const out: Turbine[] = [];
  const push = (fx: number, fy: number) =>
    out.push(
      clampIntoDomain(mkTurbine(Math.round(fx * nx), Math.round(fy * ny), radius, hub), nx, ny, nz),
    );

  if (id === 'grid_5x2') {
    // 5 columns (x) × 2 rows (y), ≈7D downstream spacing at default preset
    for (const fy of [0.35, 0.65]) for (const fx of [0.18, 0.34, 0.5, 0.66, 0.82]) push(fx, fy);
  } else if (id === 'staggered_3x3') {
    // Classic offshore stagger: alternate columns offset half a row spacing
    const cols = [0.25, 0.5, 0.75];
    cols.forEach((fx, ci) => {
      const rows = ci % 2 === 0 ? [0.25, 0.5, 0.75] : [0.375, 0.625];
      rows.forEach((fy) => push(fx, fy));
    });
  } else {
    // cluster_3: three tight triangular clusters
    const spacing = 3.5 * radius; // centre-to-centre, cells
    const centres: [number, number][] = [
      [0.3, 0.3],
      [0.65, 0.35],
      [0.45, 0.7],
    ];
    for (const [cfx, cfy] of centres) {
      const cx = cfx * nx,
        cy = cfy * ny;
      const offs: [number, number][] = [
        [-spacing / 2, -spacing / 2],
        [spacing / 2, -spacing / 2],
        [0, spacing / 2],
      ];
      for (const [ox, oy] of offs) {
        out.push(
          clampIntoDomain(
            mkTurbine(Math.round(cx + ox), Math.round(cy + oy), radius, hub),
            nx,
            ny,
            nz,
          ),
        );
      }
    }
  }
  return out;
}

/** Serialise a layout to the versioned JSON format. */
export function serializeLayout(turbines: Turbine[], nx: number, ny: number, nz: number): string {
  const file: LayoutFile = {
    version: 1,
    domain: { nx, ny, nz },
    turbines: turbines.map((t) => ({
      x: t.x,
      y: t.y,
      z: t.z ?? 0,
      radius: t.radius,
      hubHeight: t.hubHeight,
      ct: t.ct,
      yawDeg: t.yawDeg ?? 0,
    })),
  };
  return JSON.stringify(file, null, 2);
}

export interface ParseLayoutResult {
  turbines?: Turbine[];
  /** True when the file's domain differed and positions were scaled to fit. */
  scaled?: boolean;
  /** Domain the file was designed for (present when scaled is true). */
  sourceDomain?: { nx: number; ny: number; nz: number };
  error?: string;
}

/**
 * Parse/validate a layout JSON file against the current domain.
 * Positions are scaled (and clamped) when the file's domain differs.
 */
export function parseLayoutJson(
  text: string,
  cur: { nx: number; ny: number; nz: number },
): ParseLayoutResult {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch {
    return { error: 'Not valid JSON.' };
  }
  const file = raw as Partial<LayoutFile>;
  if (!file || typeof file !== 'object' || !Array.isArray(file.turbines)) {
    return { error: 'Layout file must contain a "turbines" array.' };
  }
  if (file.turbines.length === 0) return { error: 'Layout contains no turbines.' };
  if (file.turbines.length > 256) return { error: 'Layout has too many turbines (max 256).' };

  const dom = file.domain;
  const scaled = !!dom && (dom.nx !== cur.nx || dom.ny !== cur.ny || dom.nz !== cur.nz);
  const sx = scaled && dom!.nx > 0 ? cur.nx / dom!.nx : 1;
  const sy = scaled && dom!.ny > 0 ? cur.ny / dom!.ny : 1;
  const sz = scaled && dom!.nz > 0 ? cur.nz / dom!.nz : 1;
  const sr = (sx + sy) / 2;

  const out: Turbine[] = [];
  for (let i = 0; i < file.turbines.length; i++) {
    const t = file.turbines[i] as Partial<Turbine>;
    const num = (v: unknown) => (typeof v === 'number' && Number.isFinite(v) ? v : NaN);
    const x = num(t?.x),
      y = num(t?.y),
      radius = num(t?.radius),
      hubHeight = num(t?.hubHeight);
    if (
      Number.isNaN(x) ||
      Number.isNaN(y) ||
      Number.isNaN(radius) ||
      Number.isNaN(hubHeight) ||
      radius <= 0
    ) {
      return { error: `Turbine ${i + 1} is missing/invalid x, y, radius, or hubHeight.` };
    }
    const ctRaw = num(t?.ct);
    const yawRaw = num(t?.yawDeg);
    out.push(
      clampIntoDomain(
        {
          x: Math.round(x * sx),
          y: Math.round(y * sy),
          z: 0,
          radius: Math.max(2, radius * sr),
          hubHeight: Math.max(2, Math.round(hubHeight * sz)),
          ct: Number.isNaN(ctRaw) ? 0.78 : Math.min(1.5, Math.max(0, ctRaw)),
          yawDeg: Number.isNaN(yawRaw) ? 0 : yawRaw,
        },
        cur.nx,
        cur.ny,
        cur.nz,
      ),
    );
  }
  return {
    turbines: out,
    scaled,
    sourceDomain: scaled && dom ? { nx: dom.nx, ny: dom.ny, nz: dom.nz } : undefined,
  };
}
