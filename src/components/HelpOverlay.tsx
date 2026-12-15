import React from 'react';

/** Help / shortcuts / physics glossary overlay (extracted from the main app). */
export default function HelpOverlay({ open, onClose }: { open: boolean; onClose: () => void }) {
  if (!open) return null;
  return (
    <div
      className="absolute inset-0 flex items-center justify-center bg-black/70 z-50 p-4"
      role="dialog"
      aria-label="Help"
    >
      <div className="max-w-md w-full bg-[#0b1220] border border-white/15 rounded-2xl p-5 text-slate-300 text-sm max-h-[85vh] overflow-y-auto">
        <div className="flex items-center justify-between mb-3">
          <h2 className="text-white font-bold">Help — WebGPU LES Lab</h2>
          <button
            onClick={onClose}
            aria-label="Close help"
            className="text-slate-400 hover:text-white text-lg leading-none"
          >
            ✕
          </button>
        </div>
        <h3 className="text-cyan-300 font-semibold mb-1">Camera & keyboard</h3>
        <ul className="list-disc ml-5 mb-3 space-y-0.5 text-[13px]">
          <li>Drag (mouse/touch): orbit · Right-drag: pan · Scroll/pinch: zoom</li>
          <li>
            <b>Space</b>: run/pause · <b>R</b>: reset camera · <b>H</b> or <b>?</b>: help ·{' '}
            <b>Esc</b>: close
          </li>
        </ul>
        <h3 className="text-cyan-300 font-semibold mb-1">Physics in 30 seconds</h3>
        <ul className="list-disc ml-5 mb-3 space-y-0.5 text-[13px]">
          <li>
            <b>LBM</b>: lattice-Boltzmann flow solver on the GPU (D3Q27 TRT or D3Q19 BGK).
          </li>
          <li>
            <b>Smagorinsky Cs</b>: sub-grid turbulence intensity of the LES closure.
          </li>
          <li>
            <b>TI</b>: inflow turbulence intensity (0.08 ≈ 8% offshore).
          </li>
          <li>
            <b>Wake strength</b>: scales actuator-line thrust (1.0 = physical Ct).
          </li>
          <li>
            <b>Λ=3/16 (TRT)</b>: magic parameter suppressing checkerboard modes.
          </li>
          <li>
            <b>Gusts</b>: sinusoidal wind-speed modulation over time.
          </li>
        </ul>
        <h3 className="text-cyan-300 font-semibold mb-1">Tools</h3>
        <p className="text-[13px]">
          AEP (Rayleigh/Weibull/ERA5 + Monte Carlo P10–P90), wake-model comparison, ERA5 import,
          direction & speed sweeps, layout editor (presets + JSON), HTML report export, WebM screen
          recording. Settings and custom layouts persist in localStorage.
        </p>
      </div>
    </div>
  );
}
