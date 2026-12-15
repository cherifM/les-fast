import React, { useEffect, useRef, useMemo, useState } from 'react';
import type { WindRecord } from './WindRose';

export interface SweepResult {
  dir: number;
  power: number;
}

interface Props {
  /** Callback to start a new sweep; return false if it could not start */
  onStartSweep: (nDirs: number, stepsPerDir: number) => boolean;
  /** Results from the completed sweep, null if not yet run */
  sweepResults: SweepResult[] | null;
  /** 0–1 progress while sweep is running */
  sweepProgress: number;
  /** ERA5 wind records for direction-weighted AEP */
  windRecords?: WindRecord[];
  /** Current wind speed (m/s) for power scaling */
  windSpeedMs: number;
}

const SIZE = 210;
const COLORS = ['#22d3ee', '#34d399', '#a78bfa', '#f97316', '#fb7185'];

function polarChart(canvas: HTMLCanvasElement, results: SweepResult[], size: number) {
  const ctx = canvas.getContext('2d')!;
  ctx.clearRect(0, 0, size, size);
  ctx.fillStyle = '#030712';
  ctx.fillRect(0, 0, size, size);

  const cx = size / 2,
    cy = size / 2;
  const maxR = size * 0.38;
  const maxP = Math.max(...results.map((r) => r.power), 1);

  // Grid circles
  for (let g = 1; g <= 4; g++) {
    const r = (maxR * g) / 4;
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.strokeStyle = 'rgba(255,255,255,0.1)';
    ctx.lineWidth = 0.5;
    ctx.stroke();
    ctx.fillStyle = 'rgba(255,255,255,0.3)';
    ctx.font = `${size * 0.045}px monospace`;
    ctx.textAlign = 'left';
    ctx.fillText(`${(((maxP / 4) * g) / 1e6).toFixed(1)}MW`, cx + 2, cy - r + size * 0.05);
  }

  // Spokes
  results.forEach((r) => {
    const rad = ((r.dir - 90) * Math.PI) / 180;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(cx + Math.cos(rad) * maxR, cy + Math.sin(rad) * maxR);
    ctx.strokeStyle = 'rgba(255,255,255,0.08)';
    ctx.lineWidth = 0.5;
    ctx.stroke();
  });

  // Filled polygon
  const n = results.length;
  if (n < 2) return;

  ctx.beginPath();
  results.forEach((r, i) => {
    const rad = ((r.dir - 90) * Math.PI) / 180;
    const radius = (r.power / maxP) * maxR;
    const x = cx + Math.cos(rad) * radius;
    const y = cy + Math.sin(rad) * radius;
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.closePath();

  const grad = ctx.createRadialGradient(cx, cy, 0, cx, cy, maxR);
  grad.addColorStop(0, 'rgba(34,211,238,0.3)');
  grad.addColorStop(1, 'rgba(139,92,246,0.15)');
  ctx.fillStyle = grad;
  ctx.strokeStyle = '#22d3ee';
  ctx.lineWidth = 1.5;
  ctx.fill();
  ctx.stroke();

  // Dots at each direction
  results.forEach((r, i) => {
    const rad = ((r.dir - 90) * Math.PI) / 180;
    const radius = (r.power / maxP) * maxR;
    ctx.beginPath();
    ctx.arc(cx + Math.cos(rad) * radius, cy + Math.sin(rad) * radius, 3, 0, Math.PI * 2);
    ctx.fillStyle = COLORS[i % COLORS.length];
    ctx.fill();
  });

  // Cardinal labels
  const cardinals = ['N', 'E', 'S', 'W'];
  ctx.fillStyle = 'rgba(255,255,255,0.6)';
  ctx.font = `bold ${size * 0.06}px sans-serif`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  const labelR = maxR + size * 0.08;
  [
    [0, 1],
    [90, 0],
    [180, -1],
    [270, 0],
  ].forEach(([deg, _], i) => {
    const rad = ((deg - 90) * Math.PI) / 180;
    ctx.fillText(cardinals[i], cx + Math.cos(rad) * labelR, cy + Math.sin(rad) * labelR);
  });
}

// Compute direction-weighted AEP using sweep results + ERA5 frequencies
function dirWeightedAep(results: SweepResult[], records: WindRecord[]): number {
  if (!results.length || !records.length) return 0;
  const sectorAngle = 360 / results.length;
  const counts = Array(results.length).fill(0);
  const total = records.length || 1;
  for (const rec of records) {
    // Center each sector on its swept direction (0°, sectorAngle, …) so a
    // record is credited to the *nearest* swept direction, not the one below it.
    const shifted = (((rec.dir + sectorAngle / 2) % 360) + 360) % 360;
    const s = Math.floor(shifted / sectorAngle) % results.length;
    counts[s]++;
  }
  const freqs = counts.map((c) => c / total);
  // Frequency-weighted sum: Σ_d freq_d × P_d × 8760 hours
  return results.reduce((sum, r, i) => sum + freqs[i] * r.power * 8760, 0);
}

export default function DirectionSweep({
  onStartSweep,
  sweepResults,
  sweepProgress,
  windRecords,
  windSpeedMs: _windSpeedMs,
}: Props) {
  const [open, setOpen] = useState(false);
  const [nDirs, setNDirs] = useState(8);
  const [stepsPerDir, setStepsPerDir] = useState(300);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  // Track running explicitly: sweepProgress stays 0 for the entire first
  // direction, so it can't tell us the sweep has started.
  const [started, setStarted] = useState(false);
  const isRunning = started;
  // Clear running state once results land (sweep finished) — render-phase
  // previous-prop pattern.
  const [prevSweepResults, setPrevSweepResults] = useState(sweepResults);
  if (sweepResults !== prevSweepResults) {
    setPrevSweepResults(sweepResults);
    if (sweepResults) setStarted(false);
  }

  // Redraw polar chart when results update (and when the panel opens —
  // the canvas is only mounted while open)
  useEffect(() => {
    if (canvasRef.current && sweepResults?.length) {
      polarChart(canvasRef.current, sweepResults, SIZE);
    }
  }, [sweepResults, open]);

  // Direction-weighted AEP (only if ERA5 data + sweep available)
  const dirAep = useMemo(() => {
    if (!sweepResults?.length || !windRecords?.length) return null;
    return dirWeightedAep(sweepResults, windRecords);
  }, [sweepResults, windRecords]);

  if (!open) {
    return (
      <button
        onClick={() => setOpen(true)}
        className="bg-black/50 backdrop-blur text-white text-xs border border-white/10 rounded px-3 py-1 hover:bg-white/10"
      >
        🧭 Direction Sweep
      </button>
    );
  }

  return (
    <div className="bg-gray-900/95 backdrop-blur border border-gray-700 rounded-xl p-3 text-white text-xs w-[min(288px,92vw)]">
      <div className="flex justify-between items-center mb-2">
        <span className="font-bold text-sm text-purple-300">🧭 Multi-Direction Sweep</span>
        <button onClick={() => setOpen(false)} className="text-gray-400 hover:text-white">
          ✕
        </button>
      </div>

      <p className="text-[10px] text-gray-500 mb-2">
        Runs the LBM solver for N directions and records steady-state farm power.
      </p>

      {/* Config */}
      <div className="mb-2 space-y-2">
        <label className="flex items-center gap-2">
          <span className="text-gray-300 w-28">Directions:</span>
          <input
            type="range"
            min={4}
            max={16}
            step={4}
            value={nDirs}
            onChange={(e) => setNDirs(+e.target.value)}
            className="flex-1 h-1 accent-purple-400"
          />
          <span className="text-purple-300 font-mono w-6">{nDirs}</span>
        </label>
        <label className="flex items-center gap-2">
          <span className="text-gray-300 w-28">Steps/dir:</span>
          <input
            type="range"
            min={100}
            max={2000}
            step={100}
            value={stepsPerDir}
            onChange={(e) => setStepsPerDir(+e.target.value)}
            className="flex-1 h-1 accent-purple-400"
          />
          <span className="text-purple-300 font-mono w-12">{stepsPerDir}</span>
        </label>
      </div>

      {/* Run / Progress */}
      {isRunning ? (
        <div className="mb-2">
          <div className="flex justify-between text-[10px] text-gray-400 mb-0.5">
            <span>Running sweep…</span>
            <span>{Math.round(sweepProgress * 100)} %</span>
          </div>
          <div className="h-1.5 bg-gray-700 rounded-full overflow-hidden">
            <div
              className="h-full bg-purple-500 rounded-full transition-all"
              style={{ width: `${sweepProgress * 100}%` }}
            />
          </div>
        </div>
      ) : (
        <button
          onClick={() => {
            if (onStartSweep(nDirs, stepsPerDir)) setStarted(true);
          }}
          disabled={isRunning}
          className="w-full py-1.5 mb-2 rounded text-[11px] font-semibold border bg-purple-500/20 border-purple-500/50 text-purple-300 hover:bg-purple-500/30 disabled:opacity-40"
        >
          ▶ Run {nDirs}-direction sweep (~{Math.round((nDirs * stepsPerDir) / 30)} s GPU time)
        </button>
      )}

      {/* Results */}
      {sweepResults && sweepResults.length > 0 && (
        <>
          <div className="border-t border-gray-700 pt-2 mb-2">
            <div className="text-gray-400 mb-1 font-semibold uppercase tracking-wider text-[10px]">
              Power vs Direction
            </div>
            <canvas ref={canvasRef} width={SIZE} height={SIZE} className="w-full rounded-lg" />
          </div>

          {/* Table */}
          <div className="border-t border-gray-700 pt-1 mb-2 max-h-32 overflow-y-auto">
            <div className="grid grid-cols-3 gap-x-2 text-[10px] text-gray-500 mb-0.5">
              <span>Dir</span>
              <span>Power (MW)</span>
              <span>% of max</span>
            </div>
            {sweepResults.map((r, i) => {
              const maxP = Math.max(...sweepResults.map((x) => x.power), 1);
              return (
                <div key={i} className="grid grid-cols-3 gap-x-2 text-[10px]">
                  <span className="text-gray-300">{r.dir}°</span>
                  <span className="text-cyan-300 font-mono">{(r.power / 1e6).toFixed(2)}</span>
                  <span className="font-mono" style={{ color: COLORS[i % COLORS.length] }}>
                    {((r.power / maxP) * 100).toFixed(0)} %
                  </span>
                </div>
              );
            })}
          </div>

          {/* Direction-weighted AEP */}
          {dirAep !== null ? (
            <div className="border-t border-gray-700 pt-1">
              <div className="text-gray-400 text-[10px] mb-0.5">Direction × Speed weighted AEP</div>
              <div className="text-yellow-300 font-bold font-mono text-sm">
                {(dirAep / 1e9).toFixed(2)} GWh/yr
              </div>
              <p className="text-[10px] text-gray-600 mt-0.5">
                Using ERA5 direction frequencies × sweep power
              </p>
            </div>
          ) : (
            <p className="text-[10px] text-gray-600 border-t border-gray-700 pt-1">
              Load ERA5 data to compute direction-weighted AEP
            </p>
          )}
        </>
      )}
    </div>
  );
}
