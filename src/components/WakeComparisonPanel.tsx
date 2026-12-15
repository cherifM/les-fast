import React, { useMemo, useRef, useEffect, useState } from 'react';
import type { MetricsSample } from './MetricsChart';
import { PHYS_TO_LAT, type Turbine } from '../solver/lbmD3Q19';

interface Props {
  turbines: Turbine[];
  nx: number;
  ny: number;
  windSpeedMs: number;
  windDirDeg: number;
  history: MetricsSample[];
}

// ── Jensen (Top-Hat) wake model ──────────────────────────────
export function jensenDeficit(
  x: number,
  y: number, // target position relative to source turbine
  r0: number, // rotor radius
  ct: number, // thrust coefficient
  k = 0.04, // wake decay constant (offshore)
): number {
  if (x <= 0) return 0;
  const rw = r0 + k * x;
  const a = (1 - Math.sqrt(Math.max(1 - ct, 0))) / 2;
  if (Math.abs(y) > rw) return 0;
  return 2 * a * (r0 / rw) ** 2;
}

// ── Gaussian (Bastankhah) wake model ─────────────────────────
export function gaussianDeficit(
  x: number,
  y: number,
  z: number, // relative to source; z=0 at hub height
  r0: number,
  ct: number,
  k = 0.04,
): number {
  if (x <= 0) return 0;
  const eps =
    0.25 *
    Math.sqrt((1 + Math.sqrt(Math.max(1 - ct, 0.01))) / (2 * Math.sqrt(Math.max(1 - ct, 0.01))));
  const sigma = k * x + eps * r0;
  const C = 1 - Math.sqrt(Math.max(1 - ct / (8 * (sigma / r0) ** 2), 0));
  const r2 = y * y + z * z;
  return C * Math.exp(-r2 / (2 * sigma * sigma));
}

// ── Superposition: sum of squared deficits ────────────────────
export function farmDeficit(
  px: number,
  py: number,
  pz: number,
  turbines: Turbine[],
  model: 'jensen' | 'gaussian',
  windAngle: number, // radians, wind FROM direction → flow direction
  k = 0.04,
): number {
  // Flow direction vector
  const fx = -Math.sin(windAngle);
  const fy = -Math.cos(windAngle);
  let sumSq = 0;
  for (const t of turbines) {
    const dx = px - t.x;
    const dy = py - t.y;
    const axial = dx * fx + dy * fy; // component along flow
    const lat = -dx * fy + dy * fx; // component perpendicular
    const dz = pz - t.hubHeight;
    let def: number;
    if (model === 'jensen') {
      def = jensenDeficit(axial, lat, t.radius, t.ct, k);
    } else {
      def = gaussianDeficit(axial, lat, dz, t.radius, t.ct, k);
    }
    sumSq += def * def;
  }
  return Math.min(Math.sqrt(sumSq), 0.95);
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

export default function WakeComparisonPanel({
  turbines,
  nx,
  ny,
  windSpeedMs,
  windDirDeg,
  history,
}: Props) {
  const [show, setShow] = useState(false);
  const [model, setModel] = useState<'jensen' | 'gaussian'>('gaussian');
  const [kDecay, setKDecay] = useState(0.04);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  // Average measured deficit from LBM metrics (last N samples).
  // uDisc is in lattice units — normalise by the lattice reference speed
  // (previously used raw, which made the "sim" deficit ≈90% always).
  const measuredDeficits = useMemo(() => {
    if (!history.length) return null;
    const uRefLat = Math.max(windSpeedMs * PHYS_TO_LAT, 1e-6);
    const last = history.slice(-50);
    return turbines.map(
      (_, ti) =>
        last.reduce((s, h) => {
          const uD = h.metrics[ti]?.uDisc ?? uRefLat;
          return s + Math.min(1, Math.max(0, 1 - uD / uRefLat));
        }, 0) / last.length,
    );
  }, [history, turbines, windSpeedMs]);

  const windRad = (windDirDeg * Math.PI) / 180;

  // Wake map at hub height
  useEffect(() => {
    const c = canvasRef.current;
    if (!c || !show) return;
    const ctx = c.getContext('2d')!;
    const W = c.width;
    const H = c.height;
    const scX = W / nx;
    const scY = H / ny;
    const img = ctx.createImageData(W, H);

    const hubZ = turbines[0]?.hubHeight ?? ny * 0.5;

    for (let py = 0; py < ny; py++) {
      for (let px = 0; px < nx; px++) {
        const def = farmDeficit(px, py, hubZ, turbines, model, windRad, kDecay);
        const d = (py * W + px) * 4;
        // Color: 0=blue (no deficit), 1=red (full deficit)
        const t = Math.min(def * 2.5, 1);
        img.data[d + 0] = Math.round(lerp(13, 230, t));
        img.data[d + 1] = Math.round(lerp(38, 40, t) * (1 - Math.abs(t - 0.5) * 2));
        img.data[d + 2] = Math.round(lerp(242, 13, t));
        img.data[d + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);

    // Draw turbine discs
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 1;
    for (const t of turbines) {
      ctx.beginPath();
      ctx.arc(t.x * scX, t.y * scY, t.radius * scX, 0, 2 * Math.PI);
      ctx.stroke();
    }
  }, [show, model, kDecay, turbines, nx, ny, windRad]);

  // Analytical farm power (last turbine row disabled by wake)
  const analyticPower = useMemo(() => {
    if (!turbines.length) return [];
    const hubZ = turbines[0]?.hubHeight ?? 20;
    return turbines.map((t) => {
      const uDef = farmDeficit(
        t.x,
        t.y,
        hubZ,
        turbines.filter((o) => o !== t),
        model,
        windRad,
        kDecay,
      );
      const u = 1 - uDef;
      return windSpeedMs * windSpeedMs * windSpeedMs * u * u * u; // relative P ∝ u³
    });
  }, [turbines, model, kDecay, windRad, windSpeedMs]);

  if (!show) {
    return (
      <button
        onClick={() => setShow(true)}
        className="bg-black/50 backdrop-blur text-white text-xs border border-white/10 rounded px-3 py-1 hover:bg-white/10"
      >
        🌬 Wake Models
      </button>
    );
  }

  return (
    <div className="bg-gray-900/95 backdrop-blur border border-gray-700 rounded-xl p-3 text-white text-xs w-[min(320px,92vw)]">
      <div className="flex justify-between items-center mb-2">
        <span className="font-bold text-sm text-cyan-300">🌬 Analytical Wake Models</span>
        <button onClick={() => setShow(false)} className="text-gray-400 hover:text-white">
          ✕
        </button>
      </div>

      {/* Model selector */}
      <div className="flex gap-2 mb-2">
        {(['gaussian', 'jensen'] as const).map((m) => (
          <button
            key={m}
            onClick={() => setModel(m)}
            className={`flex-1 py-0.5 rounded border text-[10px] ${
              model === m
                ? 'bg-cyan-600/40 border-cyan-400 text-cyan-200'
                : 'bg-white/5 border-white/10 text-gray-400'
            }`}
          >
            {m === 'gaussian' ? 'Gaussian (B&PA)' : 'Jensen (Top-Hat)'}
          </button>
        ))}
      </div>

      {/* Wake decay */}
      <label className="flex items-center gap-2 mb-2">
        <span className="text-gray-400 w-24">Decay k:</span>
        <input
          type="range"
          min={0.02}
          max={0.12}
          step={0.005}
          value={kDecay}
          onChange={(e) => setKDecay(+e.target.value)}
          className="flex-1 h-1 accent-cyan-400"
        />
        <span className="text-cyan-300 font-mono w-10">{kDecay.toFixed(3)}</span>
      </label>

      {/* Wake map */}
      <canvas
        ref={canvasRef}
        width={nx}
        height={ny}
        className="w-full rounded border border-gray-700 mb-2"
        style={{ imageRendering: 'pixelated', aspectRatio: `${nx}/${ny}` }}
      />

      {/* Per-turbine comparison */}
      <div className="border-t border-gray-700 pt-2">
        <div className="text-[10px] text-gray-400 mb-1 font-semibold uppercase">
          Power comparison (relative)
        </div>
        <div className="flex flex-col gap-0.5 max-h-32 overflow-y-auto">
          {turbines.map((_, i) => {
            const analytic = (analyticPower[i] ?? 0) / Math.max(analyticPower[0] ?? 1, 0.001);
            const simDef = measuredDeficits?.[i] ?? 0;
            const simPwr = (1 - simDef) ** 3;
            return (
              <div key={i} className="flex items-center gap-1">
                <span className="text-gray-500 w-6">T{i + 1}</span>
                <div className="flex-1 h-2 bg-gray-800 rounded overflow-hidden relative">
                  <div
                    className="absolute inset-y-0 left-0 bg-cyan-500/60 rounded"
                    style={{ width: `${analytic * 100}%` }}
                  />
                  <div
                    className="absolute inset-y-0 left-0 bg-orange-400/60 rounded border-r border-orange-400"
                    style={{ width: `${simPwr * 100}%` }}
                  />
                </div>
                <span className="text-[10px] font-mono text-cyan-300 w-8">
                  {(analytic * 100).toFixed(0)}%
                </span>
                <span className="text-[10px] font-mono text-orange-300 w-8">
                  {(simPwr * 100).toFixed(0)}%
                </span>
              </div>
            );
          })}
        </div>
        <div className="flex gap-3 mt-1 text-[10px] text-gray-500">
          <span className="flex items-center gap-1">
            <span className="w-3 h-2 bg-cyan-500/60 rounded inline-block"></span>Analytic
          </span>
          <span className="flex items-center gap-1">
            <span className="w-3 h-2 bg-orange-400/60 rounded inline-block"></span>LBM sim
          </span>
        </div>
      </div>
    </div>
  );
}
