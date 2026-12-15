import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import WindRose, { type WindRecord } from './WindRose';

interface Props {
  /** Called when user clicks "Apply to simulation" */
  onApply?: (windSpeedMs: number, windDirDeg: number) => void;
  /** Called whenever records are successfully parsed */
  onRecords?: (records: WindRecord[]) => void;
}

// ── CSV parser ────────────────────────────────────────────────────────────────

type ColMap = { u: number; v: number; wspd?: number; wdir?: number; level: string };

function detectColumns(headers: string[]): ColMap | null {
  const h = headers.map((s) => s.trim().toLowerCase());

  // Pre-computed speed + direction columns (most permissive)
  const wspdIdx = h.findIndex((s) => ['wspd', 'wind_speed', 'ws', 'speed'].includes(s));
  const wdirIdx = h.findIndex((s) => ['wdir', 'wind_dir', 'wd', 'direction'].includes(s));
  if (wspdIdx !== -1 && wdirIdx !== -1) {
    return { u: -1, v: -1, wspd: wspdIdx, wdir: wdirIdx, level: 'direct' };
  }

  // 100 m components (hub height)
  const u100 = h.findIndex(
    (s) => s === 'u100' || s === 'u-component of wind (100m)' || s === 'u100m',
  );
  const v100 = h.findIndex(
    (s) => s === 'v100' || s === 'v-component of wind (100m)' || s === 'v100m',
  );
  if (u100 !== -1 && v100 !== -1) return { u: u100, v: v100, level: '100 m' };

  // 10 m components (fallback)
  const u10 = h.findIndex((s) => ['u10', 'u-component of wind (10m)', 'u10m', 'u'].includes(s));
  const v10 = h.findIndex((s) => ['v10', 'v-component of wind (10m)', 'v10m', 'v'].includes(s));
  if (u10 !== -1 && v10 !== -1) return { u: u10, v: v10, level: '10 m' };

  return null;
}

export function parseEra5Csv(text: string): {
  records: WindRecord[];
  level: string;
  error?: string;
} {
  const lines = text.trim().split(/\r?\n/);
  if (lines.length < 2) return { records: [], level: '', error: 'File too short' };

  // Support comma or semicolon delimiters
  const delim = lines[0].includes(';') ? ';' : ',';
  const headers = lines[0].split(delim);

  const cols = detectColumns(headers);
  if (!cols) {
    return {
      records: [],
      level: '',
      error: `Could not find wind columns. Expected: u100/v100, u10/v10, or wspd/wdir.\nFound: ${headers.join(', ')}`,
    };
  }

  const records: WindRecord[] = [];
  for (let i = 1; i < lines.length; i++) {
    const row = lines[i].split(delim);
    if (row.length < 2) continue;

    const parseF = (idx: number) => parseFloat(row[idx]?.trim() ?? '');

    let speed: number;
    let dir: number;

    if (cols.wspd !== undefined && cols.wdir !== undefined) {
      speed = parseF(cols.wspd);
      dir = parseF(cols.wdir);
    } else {
      const u = parseF(cols.u);
      const v = parseF(cols.v);
      if (isNaN(u) || isNaN(v)) continue;
      speed = Math.sqrt(u * u + v * v);
      // Meteorological FROM direction → simulation inflow direction (same convention)
      dir = ((Math.atan2(-u, -v) * 180) / Math.PI + 360) % 360;
    }

    if (!isNaN(speed) && !isNaN(dir)) records.push({ speed, dir });
  }

  return { records, level: cols.level };
}

// ── Stats helpers ─────────────────────────────────────────────────────────────

export function calcStats(records: WindRecord[]) {
  if (!records.length) return null;
  const n = records.length;
  const meanSpd = records.reduce((s, r) => s + r.speed, 0) / n;
  let maxSpd = 0;
  for (const r of records) if (r.speed > maxSpd) maxSpd = r.speed; // avoid spread RangeError on huge files
  // Vectorial mean direction
  const sinSum = records.reduce((s, r) => s + Math.sin((r.dir * Math.PI) / 180), 0);
  const cosSum = records.reduce((s, r) => s + Math.cos((r.dir * Math.PI) / 180), 0);
  const meanDir = ((Math.atan2(sinSum, cosSum) * 180) / Math.PI + 360) % 360;
  // Dominant 45°-sector
  const sectCounts = Array(8).fill(0);
  records.forEach((r) => sectCounts[Math.round(r.dir / 45) % 8]++);
  const domSect = sectCounts.indexOf(Math.max(...sectCounts));
  const sectors = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW'];
  // Calm %
  const calmPct = (records.filter((r) => r.speed < 1).length / n) * 100;
  return { meanSpd, maxSpd, meanDir, domSect: sectors[domSect], calmPct, n };
}

// ── Component ─────────────────────────────────────────────────────────────────

export default function Era5Importer({ onApply, onRecords }: Props) {
  const [open, setOpen] = useState(false);
  const [records, setRecords] = useState<WindRecord[]>([]);
  const [level, setLevel] = useState('');
  const [error, setError] = useState('');
  const [dragging, setDragging] = useState(false);
  const fileRef = useRef<HTMLInputElement>(null);

  const stats = useMemo(() => calcStats(records), [records]);

  const mountedRef = useRef(true);
  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const processFile = useCallback(
    (file: File) => {
      setError('');
      const reader = new FileReader();
      reader.onload = (e) => {
        if (!mountedRef.current) return;
        const text = e.target?.result as string;
        const { records: recs, level: lv, error: err } = parseEra5Csv(text);
        if (err) {
          setError(err);
          return;
        }
        setRecords(recs);
        setLevel(lv);
        onRecords?.(recs);
      };
      reader.onerror = () => {
        if (mountedRef.current) setError('Failed to read file.');
      };
      reader.readAsText(file);
    },
    [onRecords],
  );

  const onFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    e.target.value = ''; // allow re-selecting the same file
    if (f) processFile(f);
  };

  const onDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setDragging(false);
    const f = e.dataTransfer.files?.[0];
    if (f) processFile(f);
  };

  const handleApply = () => {
    if (!stats || !onApply) return;
    onApply(parseFloat(stats.meanSpd.toFixed(1)), parseFloat(stats.meanDir.toFixed(0)));
  };

  if (!open) {
    return (
      <button
        onClick={() => setOpen(true)}
        className="bg-black/50 backdrop-blur text-white text-xs border border-white/10 rounded px-3 py-1 hover:bg-white/10"
      >
        🌬 Metocean / ERA5
      </button>
    );
  }

  return (
    <div className="bg-gray-900/95 backdrop-blur border border-gray-700 rounded-xl p-3 text-white text-xs w-[min(288px,92vw)]">
      {/* Header */}
      <div className="flex justify-between items-center mb-2">
        <span className="font-bold text-sm text-sky-300">🌬 Metocean / ERA5 Import</span>
        <button onClick={() => setOpen(false)} className="text-gray-400 hover:text-white">
          ✕
        </button>
      </div>

      {/* Drop zone */}
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
        onClick={() => fileRef.current?.click()}
        className={`border-2 border-dashed rounded-lg p-3 text-center cursor-pointer mb-2 transition-colors ${
          dragging ? 'border-sky-400 bg-sky-400/10' : 'border-gray-600 hover:border-gray-500'
        }`}
      >
        <input
          ref={fileRef}
          type="file"
          accept=".csv,.txt"
          className="hidden"
          onChange={onFileChange}
        />
        <p className="text-gray-400 text-[11px]">
          {records.length > 0
            ? `✅ ${records.length.toLocaleString()} records (${level})`
            : 'Drop ERA5 CSV or click to upload'}
        </p>
        <p className="text-gray-600 text-[10px] mt-0.5">
          Columns: <code>u100/v100</code>, <code>u10/v10</code>, or <code>wspd/wdir</code>
        </p>
      </div>

      {/* Error */}
      {error && (
        <div className="bg-red-900/50 border border-red-600 rounded p-2 text-red-300 text-[10px] mb-2 whitespace-pre-wrap">
          {error}
        </div>
      )}

      {/* Stats */}
      {stats && (
        <div className="mb-2 border-t border-gray-700 pt-2">
          <div className="text-gray-400 mb-1 font-semibold uppercase tracking-wider text-[10px]">
            Site Statistics — {stats.n.toLocaleString()} records
          </div>
          <div className="grid grid-cols-2 gap-x-3 gap-y-0.5">
            <span className="text-gray-400">Mean speed</span>
            <span className="text-cyan-300 font-mono">{stats.meanSpd.toFixed(1)} m/s</span>
            <span className="text-gray-400">Max speed</span>
            <span className="text-orange-300 font-mono">{stats.maxSpd.toFixed(1)} m/s</span>
            <span className="text-gray-400">Mean direction</span>
            <span className="text-yellow-300 font-mono">{stats.meanDir.toFixed(0)}°</span>
            <span className="text-gray-400">Dominant sector</span>
            <span className="text-green-300 font-mono">{stats.domSect}</span>
            <span className="text-gray-400">Calm (&lt;1 m/s)</span>
            <span className="text-gray-300 font-mono">{stats.calmPct.toFixed(1)} %</span>
          </div>
          {onApply && (
            <button
              onClick={handleApply}
              className="mt-2 w-full py-1 rounded text-[11px] border bg-sky-500/20 border-sky-500/50 text-sky-300 hover:bg-sky-500/30"
            >
              ↗ Apply mean wind to simulation
            </button>
          )}
        </div>
      )}

      {/* Wind Rose */}
      {records.length > 0 && (
        <div className="border-t border-gray-700 pt-2">
          <div className="text-gray-400 mb-1 font-semibold uppercase tracking-wider text-[10px]">
            Wind Rose — 16 sectors × 4 speed bins
          </div>
          <div className="flex justify-center">
            <WindRose records={records} size={220} />
          </div>
        </div>
      )}

      {/* ERA5 download hint */}
      <div className="mt-2 text-[10px] text-gray-600 border-t border-gray-800 pt-1">
        Get ERA5 data: <span className="text-sky-700">cds.climate.copernicus.eu</span>
        <br />
        Variables: <code>100m_u/v_component_of_wind</code>, format: CSV
      </div>
    </div>
  );
}
