import React, { useEffect, useRef, useMemo } from 'react';

export interface WindRecord {
  speed: number;
  dir: number;
}

const N_SECTORS = 16;
const SPEED_BINS = [0, 5, 10, 15, Infinity] as const;
const BIN_LABELS = ['<5', '5–10', '10–15', '≥15'];
const BIN_COLORS = ['#4ade80', '#facc15', '#f97316', '#ef4444'];

interface Props {
  records: WindRecord[];
  size?: number;
}

export default function WindRose({ records, size = 220 }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  // Build sector × speed-bin frequency matrix
  const { sectors, maxFreq } = useMemo(() => {
    const sAngle = 360 / N_SECTORS;
    const bins: number[][] = Array.from({ length: N_SECTORS }, () =>
      Array(BIN_COLORS.length).fill(0),
    );

    for (const r of records) {
      const normalDir = ((r.dir % 360) + 360) % 360;
      const s = Math.floor(normalDir / sAngle) % N_SECTORS;
      let b = BIN_COLORS.length - 1;
      for (let i = 0; i < SPEED_BINS.length - 1; i++) {
        if (r.speed < SPEED_BINS[i + 1]) {
          b = i;
          break;
        }
      }
      bins[s][b]++;
    }

    const total = records.length || 1;
    const sectorFreqs = bins.map((row) => row.map((v) => (v / total) * 100));
    const maxF = Math.max(1, ...sectorFreqs.map((row) => row.reduce((s, v) => s + v, 0)));

    return { sectors: sectorFreqs, maxFreq: maxF };
  }, [records]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d')!;
    const W = size,
      H = size;
    const cx = W / 2,
      cy = H / 2;
    const rose = W * 0.37; // radius of the rose area

    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = '#030712';
    ctx.fillRect(0, 0, W, H);

    const scale = rose / maxFreq;
    const sAngle = (2 * Math.PI) / N_SECTORS;

    // Grid rings
    for (let g = 1; g <= 4; g++) {
      const r = (rose / 4) * g;
      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.strokeStyle = 'rgba(255,255,255,0.12)';
      ctx.lineWidth = 0.5;
      ctx.stroke();
      const label = ((maxFreq / 4) * g).toFixed(1) + '%';
      ctx.fillStyle = 'rgba(255,255,255,0.35)';
      ctx.font = `${size * 0.045}px monospace`;
      ctx.textAlign = 'left';
      ctx.fillText(label, cx + 2, cy - r + size * 0.05);
    }

    // Spokes
    for (let s = 0; s < N_SECTORS; s++) {
      const angle = s * sAngle - Math.PI / 2;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(cx + Math.cos(angle) * rose, cy + Math.sin(angle) * rose);
      ctx.strokeStyle = 'rgba(255,255,255,0.07)';
      ctx.lineWidth = 0.5;
      ctx.stroke();
    }

    // Rose bars
    ctx.lineWidth = 0.4;
    for (let s = 0; s < N_SECTORS; s++) {
      const startA = s * sAngle - Math.PI / 2 - sAngle / 2;
      const endA = startA + sAngle;
      let cumR = 0;

      for (let b = 0; b < BIN_COLORS.length; b++) {
        const freq = sectors[s][b];
        const innerR = cumR * scale;
        const outerR = (cumR + freq) * scale;
        cumR += freq;
        if (outerR <= innerR + 0.1) continue;

        ctx.beginPath();
        ctx.arc(cx, cy, outerR, startA, endA);
        ctx.arc(cx, cy, innerR, endA, startA, true);
        ctx.closePath();
        ctx.fillStyle = BIN_COLORS[b] + 'cc';
        ctx.strokeStyle = BIN_COLORS[b] + '44';
        ctx.fill();
        ctx.stroke();
      }
    }

    // Compass cardinal labels
    const cardinals = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW'];
    ctx.fillStyle = 'rgba(255,255,255,0.75)';
    ctx.font = `bold ${size * 0.06}px sans-serif`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    for (let i = 0; i < 8; i++) {
      const angle = (i / 8) * 2 * Math.PI - Math.PI / 2;
      const r = rose + size * 0.085;
      ctx.fillText(cardinals[i], cx + Math.cos(angle) * r, cy + Math.sin(angle) * r);
    }
  }, [sectors, maxFreq, size]);

  return (
    <div className="flex flex-col items-center gap-1">
      <canvas ref={canvasRef} width={size} height={size} className="rounded-lg" />
      {/* Speed bin legend */}
      <div className="flex gap-2 flex-wrap justify-center">
        {BIN_LABELS.map((lbl, i) => (
          <div key={i} className="flex items-center gap-1">
            <div className="w-2.5 h-2.5 rounded-sm" style={{ background: BIN_COLORS[i] }} />
            <span className="text-[10px] text-slate-400">{lbl} m/s</span>
          </div>
        ))}
      </div>
    </div>
  );
}
