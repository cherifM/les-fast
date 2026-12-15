import React from 'react';

// ── Shared UI primitives (extracted from OffshoreWindFarmLab) ────────────────

export type SliderProps = {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  unit?: string;
  digits?: number;
  onChange: (v: number) => void;
};

export function Slider({
  label,
  value,
  min,
  max,
  step,
  unit = '',
  digits = 2,
  onChange,
}: SliderProps) {
  return (
    <div className="mb-3">
      <div className="flex justify-between text-xs mb-1 text-slate-300">
        <span>{label}</span>
        <span className="font-mono text-cyan-300">
          {value.toFixed(digits)}
          {unit}
        </span>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        aria-label={label}
        onChange={(e) => onChange(Number(e.target.value))}
        className="w-full"
      />
    </div>
  );
}

export function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className="bg-black/50 backdrop-blur rounded-xl p-3 border border-white/10">
      <h3 className="text-[10px] font-semibold text-slate-500 uppercase tracking-wider mb-2">
        {title}
      </h3>
      {children}
    </div>
  );
}
