import React, { useCallback, useEffect, useRef, useState } from 'react';
import type { Turbine } from '../solver/lbmD3Q19';
import {
  LAYOUT_PRESETS,
  presetLayout,
  serializeLayout,
  parseLayoutJson,
  type LayoutPresetId,
} from '../data/layoutPresets';

interface Props {
  nx: number;
  ny: number;
  nz: number;
  initialTurbines: Turbine[];
  onApplyLayout: (turbines: Turbine[]) => void;
}

const CANVAS_W = 256;
const CANVAS_H = 160;

type DragState = { idx: number; offX: number; offY: number };

// Convert canvas px → lattice cell coords
function toCell(px: number, py: number, nx: number, ny: number) {
  return {
    x: Math.round((px / CANVAS_W) * nx),
    y: Math.round(ny - (py / CANVAS_H) * ny),
  };
}
// Convert lattice cell → canvas px
function toCanvas(cx: number, cy: number, nx: number, ny: number) {
  return {
    px: (cx / nx) * CANVAS_W,
    py: CANVAS_H - (cy / ny) * CANVAS_H,
  };
}

export default function TurbineLayoutEditor({ nx, ny, nz, initialTurbines, onApplyLayout }: Props) {
  const [open, setOpen] = useState(false);
  const [turbines, setTurbines] = useState<Turbine[]>(initialTurbines);
  const [selected, setSelected] = useState<number | null>(null);
  const [layoutError, setLayoutError] = useState('');
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const dragRef = useRef<DragState | null>(null);
  const importRef = useRef<HTMLInputElement>(null);

  // Keep turbines in sync if initialTurbines changes (e.g. new domain) —
  // render-phase previous-prop pattern.
  const [prevInitial, setPrevInitial] = useState(initialTurbines);
  if (initialTurbines !== prevInitial) {
    setPrevInitial(initialTurbines);
    setTurbines(initialTurbines);
    setSelected(null);
  }

  // ── Drawing ────────────────────────────────────────────────────────────────
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d')!;
    ctx.clearRect(0, 0, CANVAS_W, CANVAS_H);

    // Domain background
    ctx.fillStyle = '#020917';
    ctx.fillRect(0, 0, CANVAS_W, CANVAS_H);

    // Grid lines (faint)
    ctx.strokeStyle = 'rgba(255,255,255,0.04)';
    ctx.lineWidth = 0.5;
    for (let gx = 0; gx <= 4; gx++) {
      const x = gx * (CANVAS_W / 4);
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, CANVAS_H);
      ctx.stroke();
    }
    for (let gy = 0; gy <= 4; gy++) {
      const y = gy * (CANVAS_H / 4);
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(CANVAS_W, y);
      ctx.stroke();
    }

    // Wind arrow (left edge)
    ctx.strokeStyle = 'rgba(0,200,255,0.5)';
    ctx.lineWidth = 1.5;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(0, CANVAS_H * 0.25);
    ctx.lineTo(0, CANVAS_H * 0.75);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = 'rgba(0,200,255,0.4)';
    ctx.font = '9px sans-serif';
    ctx.fillText('→', 4, CANVAS_H / 2 + 3);

    // Turbines
    const minScale = Math.min(CANVAS_W / nx, CANVAS_H / ny);
    turbines.forEach((t, i) => {
      const { px, py } = toCanvas(t.x, t.y, nx, ny);
      const r = Math.max(3.5, t.radius * minScale * 0.55);
      const isSel = i === selected;

      // Disc shadow
      ctx.beginPath();
      ctx.arc(px, py, r + 2, 0, Math.PI * 2);
      ctx.fillStyle = isSel ? 'rgba(251,191,36,0.15)' : 'rgba(0,200,255,0.08)';
      ctx.fill();

      // Disc
      ctx.beginPath();
      ctx.arc(px, py, r, 0, Math.PI * 2);
      ctx.fillStyle = isSel ? 'rgba(251,191,36,0.4)' : 'rgba(0,200,255,0.25)';
      ctx.strokeStyle = isSel ? '#fbbf24' : '#22d3ee';
      ctx.lineWidth = isSel ? 1.5 : 1;
      ctx.fill();
      ctx.stroke();

      // Label
      ctx.fillStyle = isSel ? '#fbbf24' : '#e2e8f0';
      ctx.font = `bold ${Math.max(8, r * 0.9)}px sans-serif`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(`T${i + 1}`, px, py);
    });

    ctx.textAlign = 'left';
    ctx.textBaseline = 'alphabetic';
  }, [turbines, selected, nx, ny, open]); // `open`: canvas only mounts when shown

  // ── Pointer helpers ────────────────────────────────────────────────────────
  const getCanvasPos = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = canvasRef.current!.getBoundingClientRect();
    return {
      px: ((e.clientX - rect.left) / rect.width) * CANVAS_W,
      py: ((e.clientY - rect.top) / rect.height) * CANVAS_H,
    };
  };

  const hitTest = useCallback(
    (px: number, py: number) => {
      const minScale = Math.min(CANVAS_W / nx, CANVAS_H / ny);
      for (let i = turbines.length - 1; i >= 0; i--) {
        const { px: tx, py: ty } = toCanvas(turbines[i].x, turbines[i].y, nx, ny);
        const r = Math.max(5, turbines[i].radius * minScale * 0.55) + 3;
        if ((px - tx) ** 2 + (py - ty) ** 2 <= r * r) return i;
      }
      return -1;
    },
    [turbines, nx, ny],
  );

  const onMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    e.preventDefault();
    const { px, py } = getCanvasPos(e);
    const hit = hitTest(px, py);
    if (hit >= 0) {
      setSelected(hit);
      const { px: tx, py: ty } = toCanvas(turbines[hit].x, turbines[hit].y, nx, ny);
      dragRef.current = { idx: hit, offX: px - tx, offY: py - ty };
    } else {
      // Add turbine
      const defR = Math.max(4, Math.round(nx * 0.047));
      const defH = Math.round(nz * 0.5);
      const cell = toCell(px, py, nx, ny);
      // clamp to safe domain margin
      const cx = Math.max(defR, Math.min(nx - defR, cell.x));
      const cy = Math.max(defR, Math.min(ny - defR, cell.y));
      const newT: Turbine = {
        x: cx,
        y: cy,
        z: 0,
        radius: defR,
        hubHeight: defH,
        ct: 0.78,
        yawDeg: 0,
      };
      setTurbines((ts) => [...ts, newT]);
      setSelected(turbines.length);
      dragRef.current = null;
    }
  };

  const onMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const drag = dragRef.current;
    if (!drag) return;
    const { px, py } = getCanvasPos(e);
    const cell = toCell(px - drag.offX, py - drag.offY, nx, ny);
    const defR = turbines[drag.idx]?.radius ?? 4;
    const cx = Math.max(defR, Math.min(nx - defR, cell.x));
    const cy = Math.max(defR, Math.min(ny - defR, cell.y));
    setTurbines((ts) => ts.map((t, i) => (i === drag.idx ? { ...t, x: cx, y: cy } : t)));
  };

  const onMouseUp = () => {
    dragRef.current = null;
  };

  const onContextMenu = (e: React.MouseEvent<HTMLCanvasElement>) => {
    e.preventDefault();
    if (turbines.length <= 1) return; // keep at least one turbine (0-turbine dispatches are invalid)
    const { px, py } = getCanvasPos(e);
    const hit = hitTest(px, py);
    if (hit >= 0) {
      setTurbines((ts) => ts.filter((_, i) => i !== hit));
      setSelected(null);
    }
  };

  const deleteSelected = () => {
    if (selected === null || turbines.length <= 1) return;
    setTurbines((ts) => ts.filter((_, i) => i !== selected));
    setSelected(null);
  };

  const loadPreset = (id: LayoutPresetId) => {
    setLayoutError('');
    setTurbines(presetLayout(id, nx, ny, nz));
    setSelected(null);
  };

  const exportLayout = () => {
    const json = serializeLayout(turbines, nx, ny, nz);
    const url = URL.createObjectURL(new Blob([json], { type: 'application/json' }));
    const a = document.createElement('a');
    a.href = url;
    a.download = `turbine_layout_${nx}x${ny}x${nz}.json`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  const importLayout = (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    e.target.value = ''; // allow re-selecting the same file
    if (!f) return;
    const reader = new FileReader();
    reader.onload = () => {
      const res = parseLayoutJson(String(reader.result ?? ''), { nx, ny, nz });
      if (res.error || !res.turbines) {
        setLayoutError(res.error ?? 'Import failed.');
        return;
      }
      if (res.scaled && res.sourceDomain) {
        const sd = res.sourceDomain;
        const ok = window.confirm(
          `This layout was designed for a ${sd.nx}×${sd.ny}×${sd.nz} domain.\n` +
            `Scale it to the current ${nx}×${ny}×${nz} domain?`,
        );
        if (!ok) {
          setLayoutError('Import cancelled (domain mismatch).');
          return;
        }
      }
      setLayoutError(res.scaled ? 'Layout scaled to the current domain size.' : '');
      setTurbines(res.turbines);
      setSelected(null);
    };
    reader.onerror = () => setLayoutError('Failed to read file.');
    reader.readAsText(f);
  };

  if (!open) {
    return (
      <button
        onClick={() => setOpen(true)}
        className="bg-black/50 backdrop-blur text-white text-xs border border-white/10 rounded px-3 py-1 hover:bg-white/10"
      >
        🗺 Layout Editor
      </button>
    );
  }

  return (
    <div className="bg-gray-900/95 backdrop-blur border border-gray-700 rounded-xl p-3 text-white text-xs w-[min(288px,92vw)]">
      <div className="flex justify-between items-center mb-2">
        <span className="font-bold text-sm text-emerald-300">🗺 Turbine Layout Editor</span>
        <button onClick={() => setOpen(false)} className="text-gray-400 hover:text-white">
          ✕
        </button>
      </div>

      <p className="text-[10px] text-gray-500 mb-2">
        Click empty → add · Drag → move · Right-click → remove
      </p>

      <canvas
        ref={canvasRef}
        width={CANVAS_W}
        height={CANVAS_H}
        className="w-full rounded-lg mb-2 cursor-crosshair border border-gray-700"
        style={{ imageRendering: 'pixelated' }}
        onMouseDown={onMouseDown}
        onMouseMove={onMouseMove}
        onMouseUp={onMouseUp}
        onMouseLeave={onMouseUp}
        onContextMenu={onContextMenu}
      />

      <div className="flex gap-2 items-center mb-2">
        <span className="text-gray-400">{turbines.length} turbines</span>
        {selected !== null && <span className="text-yellow-400">T{selected + 1} selected</span>}
        {selected !== null && turbines[selected] && (
          <label className="flex items-center gap-1 ml-1">
            <span className="text-gray-400">Yaw</span>
            <input
              type="range"
              min={-30}
              max={30}
              step={1}
              value={turbines[selected].yawDeg ?? 0}
              aria-label={`Yaw angle for turbine ${selected + 1}`}
              onChange={(e) => {
                const v = +e.target.value;
                setTurbines((ts) => ts.map((t, i) => (i === selected ? { ...t, yawDeg: v } : t)));
              }}
              className="w-20 h-1 accent-yellow-400"
            />
            <span className="text-yellow-300 font-mono w-9">{turbines[selected].yawDeg ?? 0}°</span>
          </label>
        )}
        <div className="flex-1" />
        <button
          disabled={selected === null || turbines.length <= 1}
          onClick={deleteSelected}
          className="px-2 py-0.5 rounded text-[11px] border border-red-500/40 text-red-400 hover:bg-red-500/20 disabled:opacity-30"
        >
          🗑 Delete
        </button>
        <button
          onClick={() => {
            setTurbines(initialTurbines);
            setSelected(null);
          }}
          className="px-2 py-0.5 rounded text-[11px] border border-gray-600 text-gray-400 hover:bg-white/10"
        >
          ↺ Reset
        </button>
      </div>

      {/* Presets + JSON import/export */}
      <div className="flex gap-2 items-center mb-2">
        <select
          aria-label="Load preset layout"
          className="bg-gray-800 border border-gray-600 rounded px-1.5 py-0.5 text-[11px] text-gray-300"
          defaultValue=""
          onChange={(e) => {
            if (e.target.value) loadPreset(e.target.value as LayoutPresetId);
            e.target.value = '';
          }}
        >
          <option value="" disabled>
            Load preset…
          </option>
          {LAYOUT_PRESETS.map((p) => (
            <option key={p.id} value={p.id}>
              {p.label}
            </option>
          ))}
        </select>
        <div className="flex-1" />
        <button
          onClick={exportLayout}
          className="px-2 py-0.5 rounded text-[11px] border border-gray-600 text-gray-300 hover:bg-white/10"
        >
          ⬇ JSON
        </button>
        <button
          onClick={() => importRef.current?.click()}
          className="px-2 py-0.5 rounded text-[11px] border border-gray-600 text-gray-300 hover:bg-white/10"
        >
          ⬆ JSON
        </button>
        <input
          ref={importRef}
          type="file"
          accept=".json,application/json"
          className="hidden"
          onChange={importLayout}
        />
      </div>
      {layoutError && <p className="text-[10px] text-amber-400 mb-2">{layoutError}</p>}

      <button
        disabled={turbines.length === 0}
        onClick={() => {
          onApplyLayout(turbines);
          setOpen(false);
        }}
        className="w-full py-1.5 rounded text-[11px] font-semibold border bg-emerald-500/20 border-emerald-500/50 text-emerald-300 hover:bg-emerald-500/30 disabled:opacity-40"
      >
        ✓ Apply Layout &amp; Restart
      </button>
    </div>
  );
}
