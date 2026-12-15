import React, { useEffect, useMemo, useRef, useState } from 'react';
import type { MetricsSample } from './MetricsChart';
import type { WindRecord } from './WindRose';
import { fitWeibull, weibullPDF } from '../utils/weibull';
import { monteCarloAep, computeFarmAep, type McResult } from '../utils/monteCarloAep';

interface Props {
  history: MetricsSample[];
  turbines: { label: string }[];
  windSpeedMs: number; // current physical wind speed (m/s)
  windRecords?: WindRecord[]; // ERA5 data for histogram-based AEP
}

// Weibull/Rayleigh PDF: k=2, scale c = Vmean * 2/sqrt(π)
function rayleighPDF(v: number, vmean: number): number {
  const c = vmean * Math.sqrt(Math.PI / 2); // scale parameter
  if (c <= 0 || v < 0) return 0;
  return ((2 * v) / (c * c)) * Math.exp(-(v * v) / (c * c));
}

// Integrate Rayleigh PDF over wind speed bins to get probability in each bin
function rayleighProbs(vmean: number, vBins: number[]): number[] {
  return vBins.map((v) => rayleighPDF(v, vmean) * 1.0); // 1 m/s bins
}

// Build histogram probabilities from ERA5 records
function era5Probs(records: WindRecord[], vBins: number[]): number[] {
  const counts = vBins.map(() => 0);
  for (const r of records) {
    const i = Math.min(Math.floor(r.speed), vBins.length - 1);
    if (i >= 0) counts[i]++;
  }
  const total = records.length || 1;
  return counts.map((c) => c / total);
}

// Turbine power curve (pcTurbine) lives in utils/monteCarloAep.ts (shared with MC).

export default function AepPanel({ history, turbines, windSpeedMs, windRecords }: Props) {
  const [vmean, setVmean] = useState(8.5); // site mean wind speed
  const [vRated, setVRated] = useState(12); // rated wind speed
  const [nTurbines, setNTurbines] = useState(Math.max(turbines.length, 1));
  // Re-sync when the layout/domain changes the turbine count (render-phase
  // previous-prop pattern — avoids setState-in-effect cascades)
  const [prevTurbineCount, setPrevTurbineCount] = useState(turbines.length);
  if (turbines.length !== prevTurbineCount) {
    setPrevTurbineCount(turbines.length);
    setNTurbines(Math.max(turbines.length, 1));
  }
  const [showPanel, setShowPanel] = useState(false);
  const [distMode, setDistMode] = useState<'rayleigh' | 'weibull' | 'era5'>('rayleigh');

  // Auto-switch to ERA5 when records arrive
  const hasEra5 = (windRecords?.length ?? 0) > 0;

  // MLE Weibull fit to the ERA5 speed samples (shape k, scale c)
  const weibullFit = useMemo(
    () => (hasEra5 ? fitWeibull(windRecords!.map((r) => r.speed)) : null),
    [windRecords, hasEra5],
  );

  // Weibull-vs-histogram overlay chart (drawn when the Weibull mode is shown)
  const weibullCanvasRef = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const cvs = weibullCanvasRef.current;
    if (!cvs || distMode !== 'weibull' || !weibullFit || !windRecords?.length) return;
    const ctx = cvs.getContext('2d');
    if (!ctx) return;
    const W = cvs.width,
      H = cvs.height;
    const PAD = { l: 30, r: 6, t: 8, b: 18 };
    const cw = W - PAD.l - PAD.r,
      ch = H - PAD.t - PAD.b;
    const NB = 26;
    const counts = new Array(NB).fill(0);
    for (const r of windRecords) {
      const i = Math.min(Math.floor(r.speed), NB - 1);
      if (i >= 0) counts[i]++;
    }
    const yMax = Math.max(...counts, weibullFit.n * 0.2, 1);
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = '#111827';
    ctx.fillRect(0, 0, W, H);
    // Histogram bars (ERA5 counts per 1 m/s bin)
    ctx.fillStyle = 'rgba(56,189,248,0.55)';
    const bw = cw / NB;
    counts.forEach((cnt, i) => {
      const h = (cnt / yMax) * ch;
      ctx.fillRect(PAD.l + i * bw, PAD.t + ch - h, Math.max(bw - 1, 1), h);
    });
    // Fitted Weibull PDF curve scaled to counts (bin width = 1 m/s)
    ctx.strokeStyle = '#fbbf24';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    for (let v = 0; v < NB; v += 0.25) {
      const x = PAD.l + (v / NB) * cw;
      const y =
        PAD.t + ch - ((weibullFit.n * weibullPDF(v, weibullFit.k, weibullFit.c)) / yMax) * ch;
      if (v === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.strokeStyle = '#374151';
    ctx.strokeRect(PAD.l, PAD.t, cw, ch);
    ctx.fillStyle = '#9ca3af';
    ctx.font = '8px monospace';
    ctx.fillText('0', PAD.l - 8, PAD.t + ch);
    ctx.fillText('25 m/s', PAD.l + cw - 28, PAD.t + ch);
    ctx.fillStyle = '#38bdf8';
    ctx.fillText('■ ERA5', PAD.l + 4, PAD.t + 9);
    ctx.fillStyle = '#fbbf24';
    ctx.fillText('— Weibull fit', PAD.l + 44, PAD.t + 9);
  }, [distMode, weibullFit, windRecords, showPanel]);

  // Average power from recent metrics history
  const recentPower = useMemo(() => {
    if (!history.length) return 0;
    const last = Math.min(history.length, 50);
    const slice = history.slice(history.length - last);
    const totalW = slice.reduce(
      (s, sample) => s + sample.metrics.reduce((ss, m) => ss + m.power, 0),
      0,
    );
    return totalW / slice.length;
  }, [history]);

  // Estimate rated power from current simulation at rated wind speed (extrapolate from Cp)
  // P_rated = P_sim × (v_rated / v_sim)^3
  const pRatedEst = useMemo(() => {
    if (recentPower <= 0 || windSpeedMs <= 0) return 5e6; // default 5 MW
    const ratio = vRated / windSpeedMs;
    return recentPower * Math.pow(ratio, 3);
  }, [recentPower, windSpeedMs, vRated]);

  // Normalised speed-bin probabilities for the selected distribution
  const distProbs = useMemo(() => {
    const vBins = Array.from({ length: 26 }, (_, i) => i); // 0–25 m/s
    let probs: number[];
    if (distMode === 'era5' && hasEra5 && windRecords) {
      probs = era5Probs(windRecords, vBins);
    } else if (distMode === 'weibull' && weibullFit) {
      probs = vBins.map((v) => weibullPDF(v, weibullFit.k, weibullFit.c));
    } else {
      probs = rayleighProbs(vmean, vBins);
    }
    const totalProb = probs.reduce((s, p) => s + p, 0);
    return probs.map((p) => p / Math.max(totalProb, 0.001));
  }, [vmean, distMode, windRecords, hasEra5, weibullFit]);

  // AEP calculation: integrate power curve over chosen wind distribution
  const { aepFarm, cfFarm } = useMemo(() => {
    const farmPRated = pRatedEst * nTurbines;
    const aepFarm = computeFarmAep(distProbs, farmPRated, vRated);
    const cfFarm = aepFarm / Math.max(8760 * farmPRated, 1);
    return { aepFarm, cfFarm };
  }, [distProbs, vRated, pRatedEst, nTurbines]);

  // Monte Carlo uncertainty (P10/P50/P90)
  const [mcResult, setMcResult] = useState<McResult | null>(null);
  const mcSeedRef = useRef(42);
  const runMc = () => {
    mcSeedRef.current += 1;
    setMcResult(
      monteCarloAep({
        probs: distProbs,
        farmPRated: pRatedEst * nTurbines,
        vRated,
        samples: 1000,
        seed: mcSeedRef.current,
      }),
    );
  };

  // Per-turbine AEP from sim metrics
  const perTurbineAep = useMemo(() => {
    if (!history.length || !turbines.length) return [];
    const last = Math.min(history.length, 100);
    const slice = history.slice(history.length - last);
    return turbines.map((_, ti) => {
      const avgP = slice.reduce((s, smp) => s + (smp.metrics[ti]?.power ?? 0), 0) / slice.length;
      // Scale to full year at site Vmean: simple capacity factor weighting
      const simCf = avgP / Math.max(pRatedEst, 1);
      const siteP = pRatedEst * Math.min(cfFarm / Math.max(simCf, 0.001), 1.5);
      return (8760 * siteP) / 1e6; // GWh
    });
  }, [history, turbines, pRatedEst, cfFarm]);

  if (!showPanel) {
    return (
      <button
        onClick={() => setShowPanel(true)}
        className="bg-black/50 backdrop-blur text-white text-xs border border-white/10 rounded px-3 py-1 hover:bg-white/10"
      >
        ⚡ AEP Calculator
      </button>
    );
  }

  return (
    <div className="bg-gray-900/95 backdrop-blur border border-gray-700 rounded-xl p-3 text-white text-xs w-[min(288px,92vw)]">
      <div className="flex justify-between items-center mb-2">
        <span className="font-bold text-sm text-yellow-300">⚡ AEP Calculator</span>
        <button onClick={() => setShowPanel(false)} className="text-gray-400 hover:text-white">
          ✕
        </button>
      </div>

      {/* Site wind resource */}
      <div className="mb-2 border-t border-gray-700 pt-2">
        <div className="flex items-center justify-between mb-1">
          <div className="text-gray-400 font-semibold uppercase tracking-wider text-[10px]">
            Site Wind Resource
          </div>
          {/* Distribution toggle */}
          <div className="flex gap-0.5">
            {(['rayleigh', 'weibull', 'era5'] as const).map((mode) => (
              <button
                key={mode}
                onClick={() => setDistMode(mode)}
                disabled={(mode === 'era5' && !hasEra5) || (mode === 'weibull' && !weibullFit)}
                className={`px-1.5 py-0.5 rounded text-[9px] border transition-colors ${
                  distMode === mode
                    ? 'bg-yellow-500/20 border-yellow-500/50 text-yellow-300'
                    : 'bg-white/5 border-white/10 text-gray-500 hover:text-gray-300'
                } disabled:opacity-30`}
              >
                {mode === 'rayleigh' ? 'Rayleigh' : mode === 'weibull' ? 'Weibull' : 'ERA5'}
              </button>
            ))}
          </div>
        </div>
        {distMode === 'era5' && hasEra5 && (
          <p className="text-[10px] text-sky-400 mb-1">
            Using ERA5 speed histogram ({windRecords!.length.toLocaleString()} records)
          </p>
        )}
        {distMode === 'weibull' && weibullFit && (
          <>
            <p className="text-[10px] text-sky-400 mb-1">
              Weibull MLE fit: k={weibullFit.k.toFixed(2)}, c={weibullFit.c.toFixed(1)} m/s (
              {weibullFit.n.toLocaleString()} records, mean {weibullFit.mean.toFixed(1)} m/s)
            </p>
            <canvas
              ref={weibullCanvasRef}
              width={248}
              height={104}
              className="w-full rounded border border-gray-700 mb-2"
              aria-label="ERA5 speed histogram with fitted Weibull curve"
            />
          </>
        )}
        {distMode === 'rayleigh' && (
          <label className="flex items-center gap-2 mb-1">
            <span className="text-gray-300 w-28">Mean wind (m/s):</span>
            <input
              type="range"
              min={4}
              max={14}
              step={0.5}
              value={vmean}
              onChange={(e) => setVmean(+e.target.value)}
              className="flex-1 h-1 accent-yellow-400"
            />
            <span className="text-yellow-300 font-mono w-8">{vmean}</span>
          </label>
        )}
        <label className="flex items-center gap-2 mb-1">
          <span className="text-gray-300 w-28">Rated speed (m/s):</span>
          <input
            type="range"
            min={8}
            max={16}
            step={1}
            value={vRated}
            onChange={(e) => setVRated(+e.target.value)}
            className="flex-1 h-1 accent-yellow-400"
          />
          <span className="text-yellow-300 font-mono w-8">{vRated}</span>
        </label>
        <label className="flex items-center gap-2">
          <span className="text-gray-300 w-28">Turbine count:</span>
          <input
            type="range"
            min={1}
            max={20}
            step={1}
            value={nTurbines}
            onChange={(e) => setNTurbines(+e.target.value)}
            className="flex-1 h-1 accent-yellow-400"
          />
          <span className="text-yellow-300 font-mono w-8">{nTurbines}</span>
        </label>
      </div>

      {/* Farm summary */}
      <div className="mb-2 border-t border-gray-700 pt-2">
        <div className="text-gray-400 mb-1 font-semibold uppercase tracking-wider text-[10px]">
          Farm Summary
        </div>
        <div className="grid grid-cols-2 gap-x-3 gap-y-0.5">
          <div className="text-gray-400">Est. rated power:</div>
          <div className="text-cyan-300 font-mono">
            {((pRatedEst * nTurbines) / 1e6).toFixed(1)} MW
          </div>
          <div className="text-gray-400">Farm AEP:</div>
          <div className="text-yellow-300 font-mono font-bold">
            {(aepFarm / 1e9).toFixed(2)} GWh
          </div>
          <div className="text-gray-400">Capacity factor:</div>
          <div className="text-green-300 font-mono">{(cfFarm * 100).toFixed(1)} %</div>
          <div className="text-gray-400">CO₂ offset:</div>
          <div className="text-emerald-300 font-mono">
            {((aepFarm / 1e9) * 0.4).toFixed(1)} kt/yr
          </div>
        </div>
      </div>

      {/* Monte Carlo uncertainty */}
      <div className="mb-2 border-t border-gray-700 pt-2">
        <div className="flex items-center justify-between mb-1">
          <div className="text-gray-400 font-semibold uppercase tracking-wider text-[10px]">
            Uncertainty (Monte Carlo)
          </div>
          <button
            onClick={runMc}
            className="px-1.5 py-0.5 rounded text-[10px] border border-purple-500/50 bg-purple-500/20 text-purple-300 hover:bg-purple-500/30"
          >
            ▶ Run MC (N=1000)
          </button>
        </div>
        {mcResult ? (
          <div className="space-y-1">
            {(
              [
                ['P90', mcResult.p90, '#a78bfa'],
                ['P50', mcResult.p50, '#c4b5fd'],
                ['P10', mcResult.p10, '#7c3aed'],
              ] as const
            ).map(([label, val, color]) => (
              <div key={label} className="flex items-center gap-1.5">
                <span className="text-gray-400 w-7">{label}</span>
                <div className="flex-1 h-2.5 bg-gray-800 rounded overflow-hidden">
                  <div
                    className="h-full rounded"
                    style={{
                      width: `${Math.max(0, Math.min(100, (val / Math.max(mcResult.p90, 1)) * 100))}%`,
                      background: color,
                    }}
                  />
                </div>
                <span className="font-mono text-purple-200 w-16 text-right">
                  {(val / 1e9).toFixed(2)} GWh
                </span>
              </div>
            ))}
            {/* Mini histogram of sampled AEPs */}
            <div className="mt-1" aria-label="Monte Carlo AEP distribution histogram">
              <div className="flex items-end gap-[1px] h-10 bg-gray-800 rounded px-1 pt-1">
                {mcResult.histCounts.map((cnt, i) => (
                  <div
                    key={i}
                    className="flex-1 bg-purple-400/70 rounded-t-sm"
                    style={{
                      height: `${Math.max(4, (cnt / Math.max(...mcResult.histCounts, 1)) * 100)}%`,
                    }}
                    title={`${(mcResult.histEdges[i] / 1e9).toFixed(2)} GWh: ${cnt} samples`}
                  />
                ))}
              </div>
              <div className="flex justify-between text-[9px] text-gray-500 mt-0.5">
                <span>{(mcResult.histEdges[0] / 1e9).toFixed(1)} GWh</span>
                <span>
                  {(mcResult.histEdges[mcResult.histEdges.length - 1] / 1e9).toFixed(1)} GWh
                </span>
              </div>
            </div>
            <p className="text-[10px] text-gray-500">
              Mean {(mcResult.mean / 1e9).toFixed(2)} GWh · σIAV 6% · σmeas 2.5% · σwake 7.5%
              (seeded, reproducible)
            </p>
          </div>
        ) : (
          <p className="text-[10px] text-gray-500">
            Propagates interannual (6%), measurement (2.5%) and wake-model (7.5%) uncertainty into
            P10/P50/P90 AEP.
          </p>
        )}
      </div>

      {/* Per-turbine AEP */}
      {perTurbineAep.length > 0 && (
        <div className="border-t border-gray-700 pt-2">
          <div className="text-gray-400 mb-1 font-semibold uppercase tracking-wider text-[10px]">
            Per-Turbine AEP (est.)
          </div>
          <div className="flex flex-wrap gap-1">
            {perTurbineAep.map((aep, i) => (
              <div key={i} className="bg-gray-800 rounded px-1.5 py-0.5 text-[10px]">
                <span className="text-gray-400">T{i + 1} </span>
                <span className="text-cyan-300 font-mono">{aep.toFixed(1)} GWh</span>
              </div>
            ))}
          </div>
        </div>
      )}

      <div className="mt-2 text-[10px] text-gray-600 border-t border-gray-800 pt-1">
        {distMode === 'era5' && hasEra5
          ? `ERA5 speed histogram (${windRecords!.length.toLocaleString()} records) + sim Cp at ${windSpeedMs} m/s`
          : distMode === 'weibull' && weibullFit
            ? `Weibull (k=${weibullFit.k.toFixed(2)}, c=${weibullFit.c.toFixed(1)} m/s, MLE) + sim Cp at ${windSpeedMs} m/s`
            : `Rayleigh distribution (k=2) + sim Cp at ${windSpeedMs} m/s`}
      </div>
    </div>
  );
}
