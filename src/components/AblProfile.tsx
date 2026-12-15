import React, { useEffect, useRef } from 'react';

interface Props {
  windSpeedMs: number; // hub-height reference speed
  hubHeightM?: number; // hub height in metres (default 80)
  roughnessM?: number; // z0 in metres (default 0.005 offshore)
  stabilityL?: number; // Monin-Obukhov length in metres (0 = neutral)
  maxZ?: number; // top of chart in metres (default 150)
}

function logLaw(z: number, uRef: number, zRef: number, z0: number): number {
  if (z <= 0 || z0 <= 0) return 0;
  return (uRef * Math.log(Math.max(z, z0) / z0)) / Math.log(zRef / z0);
}

function powerLaw(z: number, uRef: number, zRef: number, alpha = 0.14): number {
  return uRef * Math.pow(Math.max(z, 0.1) / zRef, alpha);
}

function stabilityCorrection(z: number, L: number, u: number): number {
  if (Math.abs(L) < 1) return u;
  const zeta = z / L;
  if (L > 0) return u / (1 + 5 * Math.max(zeta, 0));
  return u * Math.pow(Math.max(1 - 16 * zeta, 0.01), 0.25);
}

function turbulenceIntensity(z: number, z0: number, L: number, uRef: number): number {
  const kap = 0.41; // von Karman constant
  const uStar = (kap * uRef) / Math.log(Math.max(z, z0) / z0);
  const base = uStar / Math.max(uRef, 0.001); // ≈ TI
  if (Math.abs(L) < 1) return base;
  return L > 0 ? base * 0.8 : base * 1.3; // stable / unstable correction
}

export default function AblProfile({
  windSpeedMs,
  hubHeightM = 80,
  roughnessM = 0.005,
  stabilityL = 0,
  maxZ = 150,
}: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const c = canvasRef.current;
    if (!c) return;
    const ctx = c.getContext('2d')!;
    const W = c.width;
    const H = c.height;
    ctx.clearRect(0, 0, W, H);

    const pad = { l: 32, r: 12, t: 8, b: 18 };
    const cW = W - pad.l - pad.r;
    const cH = H - pad.t - pad.b;
    const maxU = windSpeedMs * 1.35;

    function toX(u: number) {
      return pad.l + (u / maxU) * cW;
    }
    function toY(z: number) {
      return pad.t + cH - (z / maxZ) * cH;
    }

    // Background
    ctx.fillStyle = '#111827';
    ctx.fillRect(0, 0, W, H);

    // Grid lines
    ctx.strokeStyle = '#374151';
    ctx.lineWidth = 0.5;
    for (let u = 0; u <= maxU; u += 2) {
      ctx.beginPath();
      ctx.moveTo(toX(u), pad.t);
      ctx.lineTo(toX(u), pad.t + cH);
      ctx.stroke();
    }
    for (let z = 0; z <= maxZ; z += 20) {
      ctx.beginPath();
      ctx.moveTo(pad.l, toY(z));
      ctx.lineTo(pad.l + cW, toY(z));
      ctx.stroke();
    }

    // Hub height marker
    ctx.strokeStyle = '#6b7280';
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(pad.l, toY(hubHeightM));
    ctx.lineTo(pad.l + cW, toY(hubHeightM));
    ctx.stroke();
    ctx.setLineDash([]);

    const nZ = 200;
    const zStep = maxZ / nZ;

    // Power-law profile (grey dashed)
    ctx.strokeStyle = '#6b7280';
    ctx.lineWidth = 1.5;
    ctx.setLineDash([6, 3]);
    ctx.beginPath();
    for (let i = 0; i < nZ; i++) {
      const z = (i + 0.5) * zStep;
      const u = powerLaw(z, windSpeedMs, hubHeightM);
      if (i === 0) ctx.moveTo(toX(u), toY(z));
      else ctx.lineTo(toX(u), toY(z));
    }
    ctx.stroke();
    ctx.setLineDash([]);

    // Log-law profile (cyan)
    ctx.strokeStyle = '#22d3ee';
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let i = 0; i < nZ; i++) {
      const z = (i + 0.5) * zStep;
      let u = logLaw(z, windSpeedMs, hubHeightM, roughnessM);
      u = stabilityCorrection(z, stabilityL, u);
      if (i === 0) ctx.moveTo(toX(u), toY(z));
      else ctx.lineTo(toX(u), toY(z));
    }
    ctx.stroke();

    // TI profile (orange, in 0-30% range mapped to cW)
    ctx.strokeStyle = '#fb923c';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    for (let i = 0; i < nZ; i++) {
      const z = (i + 0.5) * zStep;
      const ti = turbulenceIntensity(z, roughnessM, stabilityL, windSpeedMs);
      const u = (ti / 0.3) * maxU; // scale TI to 30%max
      if (i === 0) ctx.moveTo(toX(u), toY(z));
      else ctx.lineTo(toX(u), toY(z));
    }
    ctx.stroke();

    // Hub height label
    ctx.fillStyle = '#9ca3af';
    ctx.font = '9px monospace';
    ctx.fillText(`${hubHeightM}m`, pad.l + 2, toY(hubHeightM) - 2);

    // X axis labels
    for (let u = 0; u <= maxU; u += 4) {
      ctx.fillStyle = '#4b5563';
      ctx.fillText(`${u}`, toX(u) - 5, pad.t + cH + 13);
    }

    // Y axis labels
    for (let z = 0; z <= maxZ; z += 40) {
      ctx.fillStyle = '#4b5563';
      ctx.fillText(`${z}`, 0, toY(z) + 3);
    }
  }, [windSpeedMs, hubHeightM, roughnessM, stabilityL, maxZ]);

  return (
    <div className="bg-gray-900/95 backdrop-blur border border-gray-700 rounded-xl p-2 text-xs text-white">
      <div className="text-[10px] text-gray-400 mb-1 font-semibold uppercase tracking-wider">
        ABL Wind Profile
      </div>
      <canvas ref={canvasRef} width={200} height={130} className="block" />
      <div className="flex gap-3 mt-1 text-[10px] text-gray-500">
        <span className="flex items-center gap-1">
          <span className="inline-block w-4 border-t-2 border-cyan-400"></span>Log-law
        </span>
        <span className="flex items-center gap-1">
          <span className="inline-block w-4 border-t border-dashed border-gray-500"></span>Power-law
        </span>
        <span className="flex items-center gap-1">
          <span className="inline-block w-4 border-t-2 border-orange-400"></span>TI(z)
        </span>
      </div>
    </div>
  );
}
