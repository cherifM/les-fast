import React, { useEffect, useRef, useState } from 'react';
import type { SweepResult } from './DirectionSweep';

interface Props {
  /** Start a speed sweep; return false if it could not start. Results use
   *  SweepResult.dir to carry the wind speed in m/s. */
  onStartSpeedSweep: (
    nPoints: number,
    stepsPerPoint: number,
    minMs: number,
    maxMs: number,
  ) => boolean;
  sweepResults: SweepResult[] | null;
  sweepProgress: number;
}

const W = 260,
  H = 150;

function lineChart(canvas: HTMLCanvasElement, results: SweepResult[]) {
  const ctx = canvas.getContext('2d')!;
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = '#030712';
  ctx.fillRect(0, 0, W, H);
  if (results.length < 2) return;
  const PAD = { l: 38, r: 8, t: 10, b: 24 };
  const cw = W - PAD.l - PAD.r,
    ch = H - PAD.t - PAD.b;
  const xs = results.map((r) => r.dir);
  const ys = results.map((r) => r.power);
  const xMin = Math.min(...xs),
    xMax = Math.max(...xs);
  const yMax = Math.max(...ys, 1e-9);
  const px = (x: number) => PAD.l + (xMax === xMin ? cw / 2 : ((x - xMin) / (xMax - xMin)) * cw);
  const py = (y: number) => PAD.t + ch - (y / yMax) * ch;

  ctx.strokeStyle = 'rgba(255,255,255,0.12)';
  ctx.fillStyle = 'rgba(255,255,255,0.45)';
  ctx.font = '9px monospace';
  ctx.lineWidth = 1;
  for (let g = 0; g <= 4; g++) {
    const y = PAD.t + (ch * g) / 4;
    ctx.beginPath();
    ctx.moveTo(PAD.l, y);
    ctx.lineTo(PAD.l + cw, y);
    ctx.stroke();
    ctx.fillText(`${((yMax / 1e6) * (1 - g / 4)).toFixed(1)}`, 4, y + 3);
  }
  ctx.fillText(`${xMin.toFixed(0)} m/s`, PAD.l, H - 6);
  const xMaxLabel = `${xMax.toFixed(0)} m/s`;
  ctx.fillText(xMaxLabel, PAD.l + cw - ctx.measureText(xMaxLabel).width, H - 6);
  ctx.fillText('MW', 4, 10);

  ctx.strokeStyle = '#22d3ee';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  results.forEach((r, i) => {
    const X = px(r.dir),
      Y = py(r.power);
    if (i === 0) ctx.moveTo(X, Y);
    else ctx.lineTo(X, Y);
  });
  ctx.stroke();
  ctx.fillStyle = '#22d3ee';
  for (const r of results) {
    ctx.beginPath();
    ctx.arc(px(r.dir), py(r.power), 2.5, 0, Math.PI * 2);
    ctx.fill();
  }
}

export default function SpeedSweepPanel({ onStartSpeedSweep, sweepResults, sweepProgress }: Props) {
  const [open, setOpen] = useState(false);
  const [nPoints, setNPoints] = useState(8);
  const [stepsPer, setStepsPer] = useState(300);
  const [minMs, setMinMs] = useState(6);
  const [maxMs, setMaxMs] = useState(16);
  const [started, setStarted] = useState(false);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  const [prevSweepResults, setPrevSweepResults] = useState(sweepResults);
  if (sweepResults !== prevSweepResults) {
    setPrevSweepResults(sweepResults);
    if (sweepResults) setStarted(false);
  }
  useEffect(() => {
    if (canvasRef.current && sweepResults?.length) lineChart(canvasRef.current, sweepResults);
  }, [sweepResults, open]);

  if (!open) {
    return (
      <button
        onClick={() => setOpen(true)}
        className="bg-black/50 backdrop-blur text-white text-xs border border-white/10 rounded px-3 py-1 hover:bg-white/10"
      >
        🌪 Speed Sweep
      </button>
    );
  }

  return (
    <div className="bg-gray-900/95 backdrop-blur border border-gray-700 rounded-xl p-3 text-white text-xs w-[min(288px,92vw)]">
      <div className="flex justify-between items-center mb-2">
        <span className="font-bold text-sm text-cyan-300">🌪 Wind-Speed Sweep</span>
        <button onClick={() => setOpen(false)} className="text-gray-400 hover:text-white">
          ✕
        </button>
      </div>
      <p className="text-[10px] text-gray-500 mb-2">
        Records steady-state farm power across wind speeds (dir. fixed at UI setting).
      </p>
      <div className="mb-2 space-y-2">
        <label className="flex items-center gap-2">
          <span className="text-gray-300 w-28">Points:</span>
          <input
            type="range"
            min={4}
            max={12}
            step={1}
            value={nPoints}
            onChange={(e) => setNPoints(+e.target.value)}
            className="flex-1 h-1 accent-cyan-400"
            aria-label="Sweep points"
          />
          <span className="text-cyan-300 font-mono w-6">{nPoints}</span>
        </label>
        <label className="flex items-center gap-2">
          <span className="text-gray-300 w-28">Steps/point:</span>
          <input
            type="range"
            min={100}
            max={2000}
            step={100}
            value={stepsPer}
            onChange={(e) => setStepsPer(+e.target.value)}
            className="flex-1 h-1 accent-cyan-400"
            aria-label="Steps per point"
          />
          <span className="text-cyan-300 font-mono w-12">{stepsPer}</span>
        </label>
        <label className="flex items-center gap-2">
          <span className="text-gray-300 w-28">Speed range:</span>
          <input
            type="range"
            min={4}
            max={12}
            step={1}
            value={minMs}
            onChange={(e) => setMinMs(+e.target.value)}
            className="flex-1 h-1 accent-cyan-400"
            aria-label="Minimum speed"
          />
          <span className="text-cyan-300 font-mono w-12">{minMs}–</span>
          <input
            type="range"
            min={12}
            max={20}
            step={1}
            value={maxMs}
            onChange={(e) => setMaxMs(+e.target.value)}
            className="flex-1 h-1 accent-cyan-400"
            aria-label="Maximum speed"
          />
          <span className="text-cyan-300 font-mono w-6">{maxMs}</span>
        </label>
      </div>
      {started ? (
        <div className="mb-2">
          <div className="flex justify-between text-[10px] text-gray-400 mb-0.5">
            <span>Running sweep…</span>
            <span>{Math.round(sweepProgress * 100)} %</span>
          </div>
          <div className="h-1.5 bg-gray-700 rounded-full overflow-hidden">
            <div
              className="h-full bg-cyan-500 rounded-full transition-all"
              style={{ width: `${sweepProgress * 100}%` }}
            />
          </div>
        </div>
      ) : (
        <button
          onClick={() => {
            if (onStartSpeedSweep(nPoints, stepsPer, minMs, maxMs)) setStarted(true);
          }}
          className="w-full py-1.5 mb-2 rounded text-[11px] font-semibold border bg-cyan-500/20 border-cyan-500/50 text-cyan-300 hover:bg-cyan-500/30"
        >
          ▶ Run {nPoints}-point speed sweep
        </button>
      )}
      {sweepResults && sweepResults.length > 0 && (
        <>
          <canvas ref={canvasRef} width={W} height={H} className="w-full rounded-lg mb-2" />
          <div className="grid grid-cols-3 gap-x-2 text-[10px] text-gray-500 mb-0.5">
            <span>Speed</span>
            <span>Power</span>
            <span>Cp-ish ∝P/U³</span>
          </div>
          <div className="max-h-28 overflow-y-auto">
            {sweepResults.map((r, i) => (
              <div key={i} className="grid grid-cols-3 gap-x-2 text-[10px]">
                <span className="text-gray-300">{r.dir.toFixed(1)} m/s</span>
                <span className="text-cyan-300 font-mono">{(r.power / 1e6).toFixed(3)}</span>
                <span className="font-mono text-gray-300">
                  {((r.power / Math.max(r.dir ** 3, 1e-9)) * 1e5).toFixed(2)}
                </span>
              </div>
            ))}
          </div>
        </>
      )}
    </div>
  );
}
