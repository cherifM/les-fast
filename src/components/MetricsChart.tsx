import { useRef, useEffect, useCallback } from 'react';
import type { TurbineMetrics } from '../solver/SolverMetrics';

export interface MetricsSample {
  step: number;
  metrics: TurbineMetrics[];
}

interface Props {
  history: MetricsSample[]; // rolling buffer, most-recent last
  turbines: { label: string }[];
  uRef: number; // lattice reference speed (for normalisation)
  visible: boolean;
}

const COLORS = [
  '#60a5fa',
  '#34d399',
  '#fbbf24',
  '#f87171',
  '#a78bfa',
  '#fb923c',
  '#38bdf8',
  '#4ade80',
];

export default function MetricsChart({ history, turbines, uRef, visible }: Props) {
  const powerRef = useRef<HTMLCanvasElement>(null);
  const thrustRef = useRef<HTMLCanvasElement>(null);
  const velRef = useRef<HTMLCanvasElement>(null);

  const draw = useCallback(() => {
    if (!history.length) return;

    const drawPanel = (
      cvs: HTMLCanvasElement,
      title: string,
      getter: (m: TurbineMetrics) => number,
      yLabel: string,
      yMax?: number,
    ) => {
      const ctx = cvs.getContext('2d');
      if (!ctx) return;
      const W = cvs.width,
        H = cvs.height;
      const PAD = { t: 28, r: 12, b: 34, l: 52 };
      const CW = W - PAD.l - PAD.r;
      const CH = H - PAD.t - PAD.b;

      ctx.clearRect(0, 0, W, H);

      // Background
      ctx.fillStyle = '#111827';
      ctx.fillRect(0, 0, W, H);
      ctx.strokeStyle = '#1f2937';
      ctx.lineWidth = 1;
      ctx.strokeRect(PAD.l, PAD.t, CW, CH);

      // Compute data range
      let ymin = Infinity,
        ymax = -Infinity;
      for (const s of history) {
        for (const m of s.metrics) {
          const v = getter(m);
          if (v < ymin) ymin = v;
          if (v > ymax) ymax = v;
        }
      }
      if (yMax !== undefined) ymax = Math.max(ymax, yMax);
      ymin = Math.min(ymin, 0);
      const yRange = Math.max(ymax - ymin, 1e-9);

      // Grid lines + y-axis labels
      ctx.font = '10px monospace';
      ctx.fillStyle = '#6b7280';
      ctx.textAlign = 'right';
      const nGrid = 4;
      for (let i = 0; i <= nGrid; i++) {
        const v = ymin + (yRange * i) / nGrid;
        const yPx = PAD.t + CH - (CH * i) / nGrid;
        ctx.strokeStyle = '#1f2937';
        ctx.lineWidth = 0.5;
        ctx.beginPath();
        ctx.moveTo(PAD.l, yPx);
        ctx.lineTo(PAD.l + CW, yPx);
        ctx.stroke();
        ctx.fillStyle = '#6b7280';
        ctx.fillText(v.toExponential(2), PAD.l - 4, yPx + 3);
      }

      // Title
      ctx.font = '11px sans-serif';
      ctx.fillStyle = '#d1d5db';
      ctx.textAlign = 'center';
      ctx.fillText(title, PAD.l + CW / 2, 16);

      // Y-axis label (rotated)
      ctx.save();
      ctx.translate(12, PAD.t + CH / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.fillText(yLabel, 0, 0);
      ctx.restore();

      // X-axis: step numbers
      ctx.textAlign = 'center';
      ctx.fillStyle = '#6b7280';
      if (history.length > 1) {
        const step0 = history[0].step;
        const stepN = history[history.length - 1].step;
        for (let i = 0; i <= 4; i++) {
          const s = step0 + ((stepN - step0) * i) / 4;
          const xPx = PAD.l + (CW * i) / 4;
          ctx.fillText(s.toFixed(0), xPx, H - 8);
        }
      }

      // Plot each turbine (colours cycle if there are more than COLORS.length)
      const N = turbines.length;
      for (let t = 0; t < N; t++) {
        ctx.strokeStyle = COLORS[t % COLORS.length];
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        let first = true;
        for (let si = 0; si < history.length; si++) {
          const m = history[si].metrics[t];
          if (!m) continue;
          const v = getter(m);
          const xPx = PAD.l + (CW * si) / Math.max(history.length - 1, 1);
          const yPx = PAD.t + CH - CH * ((v - ymin) / yRange);
          if (first) {
            ctx.moveTo(xPx, yPx);
            first = false;
          } else {
            ctx.lineTo(xPx, yPx);
          }
        }
        ctx.stroke();
      }

      // Legend (wrapped rows if many turbines)
      for (let t = 0; t < N; t++) {
        const lx = PAD.l + 8 + (t % 8) * 60;
        const ly = PAD.t + 4 + Math.floor(t / 8) * 14;
        ctx.fillStyle = COLORS[t % COLORS.length];
        ctx.fillRect(lx, ly, 20, 3);
        ctx.fillText(`T${t + 1}`, lx + 24, ly + 6);
      }
    };

    if (powerRef.current) {
      drawPanel(
        powerRef.current,
        'Power (normalised)',
        (m) => m.power / Math.max(0.5 * uRef ** 3, 1e-9),
        'P/P_ref',
      );
    }
    if (thrustRef.current) {
      drawPanel(
        thrustRef.current,
        'Thrust (normalised)',
        (m) => m.thrust / Math.max(0.5 * uRef ** 2, 1e-9),
        'T/T_ref',
      );
    }
    if (velRef.current) {
      drawPanel(
        velRef.current,
        'Disc-avg velocity / U_hub',
        (m) => m.uDisc / Math.max(uRef, 1e-9),
        'u/U₀',
        1.1,
      );
    }
  }, [history, turbines, uRef]);

  useEffect(() => {
    draw();
  }, [draw]);

  // Use CSS visibility (not conditional render) so the 180px height is
  // always reserved — avoiding layout shifts that resize the WebGPU canvas
  return (
    <div
      className="bg-gray-900 border-t border-gray-700 p-2 flex gap-2 overflow-x-auto"
      style={{ height: '180px', visibility: visible ? 'visible' : 'hidden' }}
    >
      <canvas ref={powerRef} width={320} height={160} className="rounded" />
      <canvas ref={thrustRef} width={320} height={160} className="rounded" />
      <canvas ref={velRef} width={320} height={160} className="rounded" />
      <div className="text-xs text-gray-500 self-center min-w-[130px] leading-5">
        <div className="text-gray-400 font-bold mb-1">Convergence</div>
        {turbines.map((_, i) => (
          <div key={i} className="flex items-center gap-1">
            <span
              className="inline-block w-3 h-0.5"
              style={{ background: COLORS[i % COLORS.length] }}
            ></span>
            <span>T{i + 1}</span>
          </div>
        ))}
        <button
          onClick={() => {
            if (!history.length) return;
            const nT = turbines.length;
            const hdr = [
              'step',
              ...Array.from({ length: nT }, (_, i) => `T${i + 1}_power`),
              ...Array.from({ length: nT }, (_, i) => `T${i + 1}_thrust`),
              ...Array.from({ length: nT }, (_, i) => `T${i + 1}_uDisc`),
            ].join(',');
            const rows = history.map((s) =>
              [
                s.step,
                ...s.metrics.map((m) => m.power.toExponential(4)),
                ...s.metrics.map((m) => m.thrust.toExponential(4)),
                ...s.metrics.map((m) => m.uDisc.toExponential(4)),
              ].join(','),
            );
            const csv = [hdr, ...rows].join('\n');
            const blob = new Blob([csv], { type: 'text/csv' });
            const a = document.createElement('a');
            const url = URL.createObjectURL(blob);
            a.href = url;
            a.download = `lbm_metrics.csv`;
            a.click();
            setTimeout(() => URL.revokeObjectURL(url), 1000);
          }}
          className="mt-2 w-full py-0.5 rounded border border-gray-600 bg-gray-800 hover:bg-gray-700 text-gray-300 text-[11px]"
        >
          ⬇ CSV
        </button>
      </div>
    </div>
  );
}
