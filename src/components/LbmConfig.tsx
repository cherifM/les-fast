import { useState } from 'react';
import type { SolverParams } from '../solver/lbmD3Q19';

export type SolverType = 'd3q19-bgk' | 'd3q27-trt';

export interface DomainPreset {
  label: string;
  nx: number;
  ny: number;
  nz: number;
}

export const DOMAIN_PRESETS: DomainPreset[] = [
  { label: 'Small  (128×96×48)', nx: 128, ny: 96, nz: 48 },
  { label: 'Medium (192×128×64)', nx: 192, ny: 128, nz: 64 },
  { label: 'Large  (256×160×80)', nx: 256, ny: 160, nz: 80 },
];

interface Props {
  params: Partial<SolverParams>;
  solverType: SolverType;
  stepsPerFrame: number;
  domainPresetIdx: number;
  onParamChange: (key: keyof SolverParams, value: number) => void;
  onSolverChange: (s: SolverType) => void;
  onStepsChange: (n: number) => void;
  onDomainChange: (idx: number) => void;
  onRestart: () => void;
}

function Slider({
  label,
  value,
  min,
  max,
  step,
  onChange,
  fmt,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (v: number) => void;
  fmt?: (v: number) => string;
}) {
  return (
    <div className="flex flex-col gap-0.5">
      <div className="flex justify-between text-xs text-gray-300">
        <span>{label}</span>
        <span className="text-blue-300 font-mono">{fmt ? fmt(value) : value.toFixed(3)}</span>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(parseFloat(e.target.value))}
        className="w-full accent-blue-500 h-1"
      />
    </div>
  );
}

export default function LbmConfig({
  params,
  solverType,
  stepsPerFrame,
  domainPresetIdx,
  onParamChange,
  onSolverChange,
  onStepsChange,
  onDomainChange,
  onRestart,
}: Props) {
  const [open, setOpen] = useState(false);

  return (
    <div className="absolute top-2 left-2 z-10 text-white select-none">
      <button
        onClick={() => setOpen((o) => !o)}
        className="bg-gray-800/80 backdrop-blur px-3 py-1 rounded text-sm font-medium hover:bg-gray-700 border border-gray-600"
      >
        ⚙ LBM Config {open ? '▲' : '▼'}
      </button>

      {open && (
        <div className="mt-1 bg-gray-900/95 backdrop-blur border border-gray-700 rounded-lg p-3 w-[min(288px,92vw)] flex flex-col gap-3 text-sm">
          {/* Solver type */}
          <div>
            <div className="text-xs text-gray-400 mb-1 font-semibold">SOLVER / COLLISION MODEL</div>
            <div className="flex gap-2">
              {(['d3q19-bgk', 'd3q27-trt'] as SolverType[]).map((s) => (
                <button
                  key={s}
                  onClick={() => onSolverChange(s)}
                  className={`flex-1 py-1 rounded text-xs border ${
                    solverType === s
                      ? 'bg-blue-700 border-blue-500'
                      : 'bg-gray-800 border-gray-600 hover:bg-gray-700'
                  }`}
                >
                  {s === 'd3q19-bgk' ? 'D3Q19 BGK' : 'D3Q27 TRT'}
                </button>
              ))}
            </div>
            <div className="text-xs text-gray-500 mt-1">
              {solverType === 'd3q19-bgk'
                ? 'Single relaxation time · fast · mild anisotropy'
                : 'Two relaxation times · isotropic · no checkerboard noise'}
            </div>
          </div>

          {/* Domain preset */}
          <div>
            <div className="text-xs text-gray-400 mb-1 font-semibold">DOMAIN SIZE</div>
            <select
              value={domainPresetIdx}
              onChange={(e) => onDomainChange(parseInt(e.target.value))}
              className="w-full bg-gray-800 border border-gray-600 rounded px-2 py-1 text-xs"
            >
              {DOMAIN_PRESETS.map((p, i) => (
                <option key={i} value={i}>
                  {p.label}
                </option>
              ))}
            </select>
            <div className="text-xs text-gray-500 mt-0.5">Restart required to apply.</div>
          </div>

          {/* Steps per frame */}
          <Slider
            label="Steps / frame"
            value={stepsPerFrame}
            min={1}
            max={32}
            step={1}
            onChange={onStepsChange}
            fmt={(v) => `${v}`}
          />

          {/* Wind */}
          <div className="border-t border-gray-700 pt-2">
            <div className="text-xs text-gray-400 mb-1 font-semibold">WIND</div>
            <div className="flex flex-col gap-2">
              <Slider
                label="Wind speed (lat.)"
                value={params.windSpeed ?? 0.1}
                min={0.02}
                max={0.18}
                step={0.005}
                onChange={(v) => onParamChange('windSpeed', v)}
                fmt={(v) => `${(v / 0.01).toFixed(0)} m/s eq.`}
              />
              <Slider
                label="Wind direction (°)"
                value={params.windDirectionDeg ?? 270}
                min={0}
                max={360}
                step={5}
                onChange={(v) => onParamChange('windDirectionDeg', v)}
                fmt={(v) => `${v}°`}
              />
              <Slider
                label="Turbulence intensity"
                value={params.turbulenceIntensity ?? 0.07}
                min={0.0}
                max={0.25}
                step={0.005}
                onChange={(v) => onParamChange('turbulenceIntensity', v)}
                fmt={(v) => `${(v * 100).toFixed(0)}%`}
              />
            </div>
          </div>

          {/* SGS / Physics */}
          <div className="border-t border-gray-700 pt-2">
            <div className="text-xs text-gray-400 mb-1 font-semibold">LES / PHYSICS</div>
            <div className="flex flex-col gap-2">
              <Slider
                label="Smagorinsky Cs"
                value={params.smagorinskyCs ?? 0.17}
                min={0.05}
                max={0.28}
                step={0.01}
                onChange={(v) => onParamChange('smagorinskyCs', v)}
              />
              <Slider
                label="Wake strength"
                value={params.wakeStrength ?? 0.72}
                min={0.1}
                max={1.5}
                step={0.05}
                onChange={(v) => onParamChange('wakeStrength', v)}
              />
              <Slider
                label="Yaw offset (°)"
                value={params.yawOffset ?? 0}
                min={-30}
                max={30}
                step={1}
                onChange={(v) => onParamChange('yawOffset', v)}
                fmt={(v) => `${v}°`}
              />
            </div>
          </div>

          {/* Atmospheric */}
          <div className="border-t border-gray-700 pt-2">
            <div className="text-xs text-gray-400 mb-1 font-semibold">
              ATMOSPHERIC BOUNDARY LAYER
            </div>
            <div className="flex flex-col gap-2">
              <Slider
                label="Roughness z₀ (cells)"
                value={params.roughness ?? 0.5}
                min={-0.03}
                max={5.0}
                step={0.005}
                onChange={(v) => onParamChange('roughness', v)}
                fmt={(v) => (v < 0 ? `Charnock α=${(-v).toFixed(3)}` : `${v.toFixed(2)}`)}
              />
              <Slider
                label="Stability L (cells)"
                value={params.stabilityL ?? 0}
                min={-200}
                max={200}
                step={5}
                onChange={(v) => onParamChange('stabilityL', v)}
                fmt={(v) => (v === 0 ? 'neutral' : v > 0 ? `+${v} stable` : `${v} unstbl`)}
              />
              <Slider
                label="Coriolis f (×10⁻⁴)"
                value={(params.coriolisF ?? 0) * 1e4}
                min={-2}
                max={2}
                step={0.1}
                onChange={(v) => onParamChange('coriolisF', v / 1e4)}
                fmt={(v) => `${v.toFixed(1)}×10⁻⁴`}
              />
            </div>
          </div>

          {/* Restart button */}
          <button
            onClick={onRestart}
            className="bg-red-900/60 hover:bg-red-800 border border-red-700 rounded py-1 text-xs font-semibold"
          >
            ↺ Restart simulation
          </button>
        </div>
      )}
    </div>
  );
}
