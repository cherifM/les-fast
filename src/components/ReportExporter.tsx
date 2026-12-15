import React, { useCallback } from 'react';
import type { MetricsSample } from './MetricsChart';

interface Props {
  canvasRef: React.RefObject<HTMLCanvasElement | null>;
  history: MetricsSample[];
  turbines: { label: string }[];
  windSpeedMs: number;
  windDirDeg: number;
  solverType: string;
  domainLabel: string;
  roughness: number;
  stabilityL: number;
  coriolisF: number;
  stepCount: number;
  fps: number;
  /** GPU-readback snapshot (canvas.toDataURL is unreliable on WebGPU canvases) */
  onCaptureSnapshot?: () => Promise<string>;
}

export default function ReportExporter({
  canvasRef,
  history,
  turbines,
  windSpeedMs,
  windDirDeg,
  solverType,
  domainLabel,
  roughness,
  stabilityL,
  coriolisF,
  stepCount,
  fps,
  onCaptureSnapshot,
}: Props) {
  const exportReport = useCallback(async () => {
    let imgSrc: string;
    try {
      imgSrc = onCaptureSnapshot ? await onCaptureSnapshot() : '';
    } catch {
      imgSrc = '';
    }
    if (!imgSrc) {
      // Fallback: best-effort (buffer may already have been cleared)
      const canvas = canvasRef.current;
      try {
        imgSrc = canvas ? canvas.toDataURL('image/png') : '';
      } catch {
        imgSrc = '';
      }
    }

    // Build metrics CSV rows
    const hdr = [
      'step',
      ...turbines.map((_, i) => `T${i + 1}_power`),
      ...turbines.map((_, i) => `T${i + 1}_thrust`),
      ...turbines.map((_, i) => `T${i + 1}_uDisc`),
    ].join(',');
    const rows = history.map((s) =>
      [
        s.step,
        ...s.metrics.map((m) => m.power.toExponential(4)),
        ...s.metrics.map((m) => m.thrust.toExponential(4)),
        ...s.metrics.map((m) => m.uDisc.toFixed(5)),
      ].join(','),
    );
    const csvContent = [hdr, ...rows].join('\n');

    // Last metrics
    const last = history[history.length - 1];
    const turbineRows = turbines
      .map((t, i) => {
        const m = last?.metrics[i];
        if (!m) return '';
        return `
        <tr>
          <td>${t.label}</td>
          <td>${m.power.toExponential(3)} LU³</td>
          <td>${m.thrust.toExponential(3)} LU²</td>
          <td>${m.uDisc.toFixed(4)} LU/s</td>
          <td>${((1 - m.uDisc / (windSpeedMs * 0.01)) * 100).toFixed(1)}%</td>
        </tr>`;
      })
      .join('');

    const now = new Date().toISOString().replace('T', ' ').split('.')[0];

    const html = `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>LES Wind Farm Report — ${now}</title>
  <style>
    body { font-family: 'Segoe UI', sans-serif; background: #0f172a; color: #e2e8f0;
           max-width: 1000px; margin: 0 auto; padding: 2rem; }
    h1   { color: #38bdf8; font-size: 1.6rem; margin-bottom: 0.25rem; }
    h2   { color: #7dd3fc; font-size: 1.1rem; margin: 1.5rem 0 0.5rem; border-bottom: 1px solid #1e40af; padding-bottom: 0.25rem; }
    .meta { display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem; margin: 1rem 0; }
    .card { background: #1e293b; border: 1px solid #334155; border-radius: 0.5rem; padding: 0.75rem; }
    .card-title { color: #94a3b8; font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.05em; }
    .card-val   { color: #38bdf8; font-size: 1.2rem; font-weight: bold; font-family: monospace; margin-top: 0.25rem; }
    table { width: 100%; border-collapse: collapse; margin-top: 0.5rem; }
    th, td { padding: 0.4rem 0.75rem; text-align: left; border-bottom: 1px solid #1e293b; font-size: 0.85rem; }
    th { color: #94a3b8; font-weight: 600; background: #1e293b; }
    tr:hover td { background: #1e293b; }
    img { max-width: 100%; border-radius: 0.5rem; border: 1px solid #334155; margin-top: 0.5rem; }
    pre { background: #0f172a; border: 1px solid #1e40af; padding: 1rem; border-radius: 0.5rem;
          font-size: 0.75rem; color: #67e8f9; overflow-x: auto; max-height: 200px; overflow-y: auto; }
    .badge { display: inline-block; background: #1e3a5f; color: #7dd3fc; padding: 0.15rem 0.5rem;
             border-radius: 9999px; font-size: 0.75rem; margin-right: 0.25rem; }
    footer { margin-top: 2rem; color: #475569; font-size: 0.75rem; }
  </style>
</head>
<body>
  <h1>🌬 WebGPU LES Wind Farm Simulation Report</h1>
  <p style="color:#64748b">Generated: ${now} UTC</p>

  <div class="meta">
    <div class="card">
      <div class="card-title">Solver</div>
      <div class="card-val">${solverType.toUpperCase()}</div>
    </div>
    <div class="card">
      <div class="card-title">Domain</div>
      <div class="card-val" style="font-size:0.9rem">${domainLabel}</div>
    </div>
    <div class="card">
      <div class="card-title">Steps completed</div>
      <div class="card-val">${stepCount.toLocaleString()}</div>
    </div>
    <div class="card">
      <div class="card-title">Wind speed</div>
      <div class="card-val">${windSpeedMs} m/s</div>
    </div>
    <div class="card">
      <div class="card-title">Wind direction</div>
      <div class="card-val">${windDirDeg}°</div>
    </div>
    <div class="card">
      <div class="card-title">Frame rate</div>
      <div class="card-val">${fps} fps</div>
    </div>
  </div>

  <h2>Physics Parameters</h2>
  <p>
    <span class="badge">Roughness z₀: ${roughness.toFixed(2)} cells</span>
    <span class="badge">Stability L: ${stabilityL === 0 ? 'neutral' : `${stabilityL} cells`}</span>
    <span class="badge">Coriolis f: ${(coriolisF * 1e4).toFixed(2)}×10⁻⁴</span>
    <span class="badge">Turbines: ${turbines.length}</span>
  </p>

  <h2>3D Simulation Snapshot</h2>
  ${imgSrc ? `<img src="${imgSrc}" alt="Simulation snapshot" />` : '<p style="color:#64748b">No canvas capture available</p>'}

  <h2>Turbine Performance at t=${stepCount}</h2>
  <table>
    <thead>
      <tr><th>Turbine</th><th>Power</th><th>Thrust</th><th>Disc Velocity</th><th>Wake Deficit</th></tr>
    </thead>
    <tbody>${turbineRows}</tbody>
  </table>

  <h2>Metrics History (CSV)</h2>
  <pre>${csvContent.split('\n').slice(0, 20).join('\n')}${history.length > 20 ? `\n... ${history.length - 20} more rows ...` : ''}</pre>
  <p style="font-size:0.8rem;color:#64748b">Full CSV data embedded below (hidden download).</p>

  <footer>
    WebGPU LBM/LES Wind Farm Workbench · D3Q27 TRT + Smagorinsky SGS + Actuator Line Method<br>
    <em>Report generated by the in-browser simulation engine. All values in lattice units (LU) unless noted.</em>
  </footer>

  <script>
    // Auto-trigger CSV download
    const csvData = ${JSON.stringify(csvContent)};
    window._csvData = csvData;
    console.log('CSV data available: window._csvData.length =', csvData.length);
  </script>
</body>
</html>`;

    const blob = new Blob([html], { type: 'text/html' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `les_report_t${stepCount}.html`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000); // deferred: immediate revoke can cancel the download
  }, [
    canvasRef,
    history,
    turbines,
    windSpeedMs,
    windDirDeg,
    solverType,
    domainLabel,
    roughness,
    stabilityL,
    coriolisF,
    stepCount,
    fps,
    onCaptureSnapshot,
  ]);

  return (
    <button
      onClick={exportReport}
      className="bg-black/50 backdrop-blur text-white text-xs border border-white/10 rounded px-3 py-1 hover:bg-white/10 flex items-center gap-1.5"
      title="Export HTML report with snapshot + metrics CSV"
    >
      📄 Export Report
    </button>
  );
}
