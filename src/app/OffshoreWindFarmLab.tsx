import React, { useCallback, useEffect, useRef, useState } from 'react';

import {
  LbmD3Q19Solver,
  PHYS_TO_LAT,
  inflowProfileScale,
  type Turbine,
  type SolverParams,
  type StepTimestamps,
} from '../solver/lbmD3Q19';
import { LbmD3Q27Solver } from '../solver/lbmD3Q27';
import { SolverMetrics, type TurbineMetrics } from '../solver/SolverMetrics';
import { DiagnosticsMonitor, type DiagSample } from '../solver/Diagnostics';
import { Renderer3D } from '../render/renderer3D';
import { ParticleSystem } from '../render/ParticleSystem';
import { IsoSurfaceExtractor } from '../render/isoSurface';
import LbmConfig, { DOMAIN_PRESETS, type SolverType } from '../components/LbmConfig';
import MetricsChart, { type MetricsSample } from '../components/MetricsChart';
import AepPanel from '../components/AepPanel';
import WakeComparisonPanel from '../components/WakeComparisonPanel';
import AblProfile from '../components/AblProfile';
import ReportExporter from '../components/ReportExporter';
import Era5Importer from '../components/Era5Importer';
import TurbineLayoutEditor from '../components/TurbineLayoutEditor';
import DirectionSweep, { type SweepResult } from '../components/DirectionSweep';
import SpeedSweepPanel from '../components/SpeedSweepPanel';
import { Slider, Section } from '../components/ui';
import HelpOverlay from '../components/HelpOverlay';
import { useKeyboardShortcuts } from '../hooks/useKeyboardShortcuts';
import { useVideoRecorder } from '../hooks/useVideoRecorder';
import type { WindRecord } from '../components/WindRose';

// ── Turbine layout — scaled from domain size ────────────────────────────────
function makeTurbines(nx: number, ny: number, nz: number): Turbine[] {
  const r = Math.max(4, Math.round(nx * 0.047));
  const h = Math.round(nz * 0.5);
  const cols = [0.27, 0.55, 0.82].map((f) => Math.round(f * nx));
  const rows = [0.21, 0.36, 0.5, 0.64, 0.79].map((f) => Math.round(f * ny));
  const ts: Turbine[] = [];
  cols.forEach((x, ci) => {
    const ri = ci % 2 === 0 ? [0, 2, 4] : [1, 3];
    ri.forEach((r2) =>
      ts.push({ x, y: rows[r2], z: 0, radius: r, hubHeight: h, ct: 0.78, yawDeg: 0 }),
    );
  });
  return ts;
}

const METRICS_EVERY = 30; // dispatch metrics every N simulation steps

// Common interface for both solver types (duck-typed)
type AnyLbmSolver = {
  step: (enc: GPUCommandEncoder, ts?: StepTimestamps) => void;
  updateParams: (p: Partial<SolverParams>) => void;
  updateTurbineYaw: (index: number, yawDeg: number) => void;
  destroy: () => void;
  ping: boolean;
  fA: GPUBuffer;
  fB: GPUBuffer;
  macro: GPUBuffer;
  turbineBuffer: GPUBuffer;
  paramsBuffer: GPUBuffer;
  params: SolverParams;
  turbines: Turbine[];
  time: number;
};

// Slider/Section UI primitives live in ../components/ui

// ── Persisted settings (localStorage) ────────────────────────────────────────
const STORAGE_KEY = 'les-lab-settings-v1';
type StoredSettings = {
  solverType?: string;
  domainIdx?: number;
  windSpeedMs?: number;
  windDir?: number;
  ti?: number;
  cs?: number;
  wakeStrength?: number;
  yawOffset?: number;
  coriolisF?: number;
  roughness?: number;
  stabilityL?: number;
  vizMode?: number;
  showChart?: boolean;
  gustAmp?: number;
  gustPeriod?: number;
  isoEnabled?: boolean;
  isoLevel?: number;
  geoForce?: number;
  piEnabled?: boolean;
  layout?: { domain: { nx: number; ny: number; nz: number }; turbines: Turbine[] } | null;
};
function readStoredSettings(): StoredSettings {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw) as StoredSettings;
    const num = (v: unknown) => (typeof v === 'number' && Number.isFinite(v) ? v : undefined);
    return {
      ...parsed,
      windSpeedMs: num(parsed.windSpeedMs),
      windDir: num(parsed.windDir),
      ti: num(parsed.ti),
      cs: num(parsed.cs),
      wakeStrength: num(parsed.wakeStrength),
      yawOffset: num(parsed.yawOffset),
      coriolisF: num(parsed.coriolisF),
      roughness: num(parsed.roughness),
      stabilityL: num(parsed.stabilityL),
      vizMode: num(parsed.vizMode),
      gustAmp: num(parsed.gustAmp),
      gustPeriod: num(parsed.gustPeriod),
      isoLevel: num(parsed.isoLevel),
      geoForce: num(parsed.geoForce),
      domainIdx: num(parsed.domainIdx),
    };
  } catch {
    return {};
  }
}

// ── Main component ────────────────────────────────────────────────────────────
export default function OffshoreWindFarmLab() {
  const storedRef = useRef<StoredSettings | null>(null);
  if (storedRef.current === null) storedRef.current = readStoredSettings();
  const stored = storedRef.current;
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const solverRef = useRef<AnyLbmSolver | null>(null);
  const metricsRef = useRef<SolverMetrics | null>(null);
  const rend3DRef = useRef<Renderer3D | null>(null);
  const particleRef = useRef<ParticleSystem | null>(null);
  const deviceRef = useRef<GPUDevice | null>(null);
  const ctxRef = useRef<GPUCanvasContext | null>(null);
  const rafRef = useRef<number>(0);
  const frameRef = useRef<number>(0);
  // Generation token: incremented on every restart/unmount. Async work
  // (init, metrics readback) captures the generation at dispatch and
  // discards its result if the generation has moved on.
  const genRef = useRef(0);
  const runningRef = useRef(false);
  const stepsPFRef = useRef(8);
  const manualSpfRef = useRef(false); // true once the user drags the SPF slider
  const windDirRef = useRef(stored.windDir ?? 270);
  const windSpdRef = useRef(stored.windSpeedMs ?? 10);
  const metricsStepRef = useRef(0);

  const [ready, setReady] = useState(false);
  const [gpuError, setGpuError] = useState('');
  const [running, setRunning] = useState(false);
  const [fps, setFps] = useState(0);
  const [stepCount, setStepCount] = useState(0);
  const [showChart, setShowChart] = useState(stored.showChart ?? true);
  const [showHelp, setShowHelp] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);
  // (recording state lives in useVideoRecorder hook)
  const [vizMode, setVizMode] = useState(stored.vizMode ?? 0); // 0=deficit, 1=vorticity, 2=Q-criterion

  // LBM params (UI state, persisted to localStorage)
  const [solverType, setSolverType] = useState<SolverType>(
    stored.solverType === 'd3q19-bgk' ? 'd3q19-bgk' : 'd3q27-trt',
  );
  const [domainIdx, setDomainIdx] = useState(
    Math.min(Math.max(stored.domainIdx ?? 0, 0), DOMAIN_PRESETS.length - 1),
  );
  const [windSpeedMs, setWindSpeedMs] = useState(stored.windSpeedMs ?? 10);
  const [windDir, setWindDir] = useState(stored.windDir ?? 270);
  const [ti, setTi] = useState(stored.ti ?? 0.08);
  const [cs, setCs] = useState(stored.cs ?? 0.17);
  const [wakeStrength, setWakeStrength] = useState(stored.wakeStrength ?? 0.72);
  const [yawOffset, setYawOffset] = useState(stored.yawOffset ?? 0);
  const [stepsPerFrame, setStepsPerFrame] = useState(8);
  // Physics add-ons
  const [coriolisF, setCoriolisF] = useState(stored.coriolisF ?? 0);
  const [roughness, setRoughness] = useState(stored.roughness ?? 0.5);
  const [stabilityL, setStabilityL] = useState(stored.stabilityL ?? 0);
  // Gusts (time-varying wind speed)
  const [gustAmp, setGustAmp] = useState(stored.gustAmp ?? 0); // % of mean speed
  const [gustPeriod, setGustPeriod] = useState(stored.gustPeriod ?? 1200); // steps per gust cycle
  // Wake iso-surface overlay
  const [isoEnabled, setIsoEnabled] = useState(stored.isoEnabled ?? false);
  const [isoLevel, setIsoLevel] = useState(stored.isoLevel ?? 0.15);
  const [geoForce, setGeoForce] = useState(stored.geoForce ?? 0);
  const [piEnabled, setPiEnabled] = useState(stored.piEnabled ?? false);
  const geoForceRef = useRef(stored.geoForce ?? 0);
  const piEnabledRef = useRef(stored.piEnabled ?? false);
  const isoEnabledRef = useRef(stored.isoEnabled ?? false);
  const isoLevelRef = useRef(stored.isoLevel ?? 0.15);
  const isoExtractorRef = useRef<IsoSurfaceExtractor | null>(null);
  const lastIsoFrameRef = useRef(-1000);
  const lastDiagFrameRef = useRef(-1000);
  const gustAmpRef = useRef(stored.gustAmp ?? 0);
  const gustPeriodRef = useRef(stored.gustPeriod ?? 1200);
  const gustWasActiveRef = useRef(false);
  const lastGustFrameRef = useRef(-100);
  // Yaw optimization state
  const [yawOpt, setYawOpt] = useState(false); // enable auto-yaw
  const yawOptRef = useRef(false);

  // ERA5 / metocean data
  const [windRecords, setWindRecords] = useState<WindRecord[]>([]);

  // Direction sweep state
  type SweepState = {
    active: boolean;
    kind: 'dir' | 'speed';
    dirs: number[]; // direction sweep values (deg FROM)
    values: number[]; // speed sweep values (m/s)
    currentIdx: number;
    totalSteps: number;
    stepsDone: number;
    powerAccum: number;
    powerCount: number;
    results: SweepResult[]; // for speed sweeps, `dir` holds the speed (m/s)
  };
  const sweepRef = useRef<SweepState | null>(null);
  const lastMetricsRef = useRef<TurbineMetrics[]>([]);
  const [sweepResults, setSweepResults] = useState<SweepResult[] | null>(null);
  const [sweepProgress, setSweepProgress] = useState(0);
  const [speedSweepResults, setSpeedSweepResults] = useState<SweepResult[] | null>(null);
  const [speedSweepProgress, setSpeedSweepProgress] = useState(0);

  // Custom turbine layout (null = use default makeTurbines); restored from
  // localStorage only when it was saved for the same domain preset.
  const customTurbinesRef = useRef<Turbine[] | null>(null);
  {
    const p =
      DOMAIN_PRESETS[Math.min(Math.max(stored.domainIdx ?? 0, 0), DOMAIN_PRESETS.length - 1)];
    const lay = stored.layout;
    if (
      lay &&
      lay.domain.nx === p.nx &&
      lay.domain.ny === p.ny &&
      lay.domain.nz === p.nz &&
      Array.isArray(lay.turbines) &&
      lay.turbines.length > 0
    ) {
      customTurbinesRef.current = lay.turbines;
    }
  }
  const solverTypeRef = useRef(solverType);
  const domainIdxRef = useRef(domainIdx);

  // Metrics state
  const [metricsHistory, setMetricsHistory] = useState<MetricsSample[]>([]);
  const [turbineLabels, setTurbineLabels] = useState<{ label: string }[]>([]);
  const [turbineGeom, setTurbineGeom] = useState<Turbine[]>([]);

  const mouseRef = useRef({ down: false, button: 0, lastX: 0, lastY: 0 });

  useEffect(() => {
    runningRef.current = running;
  }, [running]);
  useEffect(() => {
    stepsPFRef.current = stepsPerFrame;
  }, [stepsPerFrame]);
  useEffect(() => {
    windDirRef.current = windDir;
  }, [windDir]);
  useEffect(() => {
    windSpdRef.current = windSpeedMs;
  }, [windSpeedMs]);
  useEffect(() => {
    yawOptRef.current = yawOpt;
  }, [yawOpt]);
  useEffect(() => {
    solverTypeRef.current = solverType;
  }, [solverType]);
  useEffect(() => {
    domainIdxRef.current = domainIdx;
  }, [domainIdx]);
  useEffect(() => {
    gustAmpRef.current = gustAmp;
    gustPeriodRef.current = gustPeriod;
  }, [gustAmp, gustPeriod]);
  useEffect(() => {
    isoEnabledRef.current = isoEnabled;
    isoLevelRef.current = isoLevel;
    if (!isoEnabled) rend3DRef.current?.setIsoMesh(null);
  }, [isoEnabled, isoLevel]);
  useEffect(() => {
    geoForceRef.current = geoForce;
    piEnabledRef.current = piEnabled;
  }, [geoForce, piEnabled]);

  // Persist settings + custom layout (debounced)
  useEffect(() => {
    const t = setTimeout(() => {
      try {
        const preset = DOMAIN_PRESETS[domainIdx];
        const ct = customTurbinesRef.current;
        const data: StoredSettings = {
          solverType,
          domainIdx,
          windSpeedMs,
          windDir,
          ti,
          cs,
          wakeStrength,
          yawOffset,
          coriolisF,
          roughness,
          stabilityL,
          vizMode,
          showChart,
          gustAmp,
          gustPeriod,
          isoEnabled,
          isoLevel,
          geoForce,
          piEnabled,
          layout: ct
            ? { domain: { nx: preset.nx, ny: preset.ny, nz: preset.nz }, turbines: ct }
            : null,
        };
        localStorage.setItem(STORAGE_KEY, JSON.stringify(data));
      } catch {
        /* storage unavailable/full — ignore */
      }
    }, 300);
    return () => clearTimeout(t);
  }, [
    solverType,
    domainIdx,
    windSpeedMs,
    windDir,
    ti,
    cs,
    wakeStrength,
    yawOffset,
    coriolisF,
    roughness,
    stabilityL,
    vizMode,
    showChart,
    gustAmp,
    gustPeriod,
    isoEnabled,
    isoLevel,
    geoForce,
    piEnabled,
  ]);

  // ── Teardown: destroy every GPU buffer owned by the current sim ──────────
  const destroySimObjects = useCallback(() => {
    try {
      solverRef.current?.destroy();
    } catch {
      /* already destroyed */
    }
    try {
      metricsRef.current?.destroy();
    } catch {
      /* already destroyed */
    }
    try {
      rend3DRef.current?.destroy();
    } catch {
      /* already destroyed */
    }
    try {
      particleRef.current?.destroy();
    } catch {
      /* already destroyed */
    }
    try {
      isoExtractorRef.current?.destroy();
    } catch {
      /* already destroyed */
    }
    try {
      diagRef.current?.destroy();
    } catch {
      /* already destroyed */
    }
    diagRef.current = null;
    solverRef.current = null;
    metricsRef.current = null;
    rend3DRef.current = null;
    particleRef.current = null;
    isoExtractorRef.current = null;
  }, []);

  // ── Build/rebuild the simulation ──────────────────────────────────────────
  // Returns false if superseded by a newer restart/unmount (genId mismatch);
  // partial objects are destroyed on every failure/cancel path.
  const startSim = useCallback(
    async (
      device: GPUDevice,
      ctx: GPUCanvasContext,
      sType: SolverType,
      dIdx: number,
      initParams: Partial<SolverParams>,
      genId?: number,
    ): Promise<boolean> => {
      const cancelled = () => genId !== undefined && genRef.current !== genId;
      const preset = DOMAIN_PRESETS[dIdx];
      const { nx, ny, nz } = preset;
      const turbines = customTurbinesRef.current ?? makeTurbines(nx, ny, nz);
      const spBase: SolverParams = {
        nx,
        ny,
        nz,
        dx: 1,
        dt: 1,
        windSpeed: windSpdRef.current * PHYS_TO_LAT,
        windDirectionDeg: windDirRef.current,
        turbulenceIntensity: 0.08,
        smagorinskyCs: 0.17,
        wakeStrength: 0.72,
        yawOffset: 0,
        hubHeight: turbines[0]?.hubHeight ?? nz * 0.5,
        geoForce: geoForceRef.current,
        ...initParams,
      };

      let solver: AnyLbmSolver | null = null;
      let met: SolverMetrics | null = null;
      let r3d: Renderer3D | null = null;
      let psys: ParticleSystem | null = null;
      const cleanupPartials = () => {
        try {
          diagRef.current?.destroy();
        } catch {
          /* ignore */
        }
        diagRef.current = null;
        try {
          psys?.destroy();
        } catch {
          /* ignore */
        }
        try {
          r3d?.destroy();
        } catch {
          /* ignore */
        }
        try {
          met?.destroy();
        } catch {
          /* ignore */
        }
        try {
          solver?.destroy();
        } catch {
          /* ignore */
        }
        if (particleRef.current === psys) particleRef.current = null;
        if (rend3DRef.current === r3d) rend3DRef.current = null;
        if (metricsRef.current === met) metricsRef.current = null;
        if (solverRef.current === solver) solverRef.current = null;
      };

      try {
        if (sType === 'd3q27-trt') {
          const s = new LbmD3Q27Solver(device, spBase, turbines);
          await s.initialise();
          solver = s as unknown as AnyLbmSolver;
        } else {
          const s = new LbmD3Q19Solver(device, spBase, turbines);
          await s.initialise();
          solver = s as unknown as AnyLbmSolver;
        }
        if (cancelled()) {
          cleanupPartials();
          return false;
        }
        solverRef.current = solver;
        diagRef.current = new DiagnosticsMonitor(
          device,
          solver.fA,
          solver.fB,
          solver.macro,
          nx,
          ny,
          nz,
          sType === 'd3q27-trt' ? 27 : 19,
        );
        setDiag(null);
        setDiagAlert('');

        // Warm-up
        for (let i = 0; i < 16; i++) {
          const enc = device.createCommandEncoder();
          solver.step(enc);
          device.queue.submit([enc.finish()]);
        }

        met = new SolverMetrics(device, turbines);
        await met.initialise(solver.macro, solver.turbineBuffer, solver.paramsBuffer);
        if (cancelled()) {
          cleanupPartials();
          return false;
        }
        metricsRef.current = met;
        setTurbineLabels(turbines.map((_, i) => ({ label: `T${i + 1}` })));
        setTurbineGeom(turbines);
        setMetricsHistory([]);
        frameRef.current = 0;
        metricsStepRef.current = 0;

        r3d = new Renderer3D(
          device,
          ctx,
          solver.macro,
          solver.turbineBuffer,
          nx,
          ny,
          nz,
          turbines.length,
        );
        await r3d.initialise();
        if (cancelled()) {
          cleanupPartials();
          return false;
        }
        rend3DRef.current = r3d;

        psys = new ParticleSystem(
          device,
          solver.macro,
          nx,
          ny,
          nz,
          windSpdRef.current * PHYS_TO_LAT,
          turbines,
          windDirRef.current,
        );
        await psys.initialise();
        if (cancelled()) {
          cleanupPartials();
          return false;
        }
        particleRef.current = psys;
        r3d.setParticleBuffer(psys.trailBuffer, psys.headBuffer);
        r3d.isoEnabled = isoEnabledRef.current;
        isoExtractorRef.current = new IsoSurfaceExtractor(device, solver.macro, nx, ny, nz);
        lastIsoFrameRef.current = -1000;

        // Reset camera to new domain size
        const CAM_TARGET = [nx / 2, ny / 2, nz * 0.45] as [number, number, number];
        r3d.camera.resetTo(CAM_TARGET, Math.PI * 1.1, 0.4, Math.max(nx, ny) * 1.9);

        setReady(true);
        setRunning(true);
        runningRef.current = true;
        return true;
      } catch (e) {
        cleanupPartials();
        throw e;
      }
    },
    [],
  );

  const vizModeRef = useRef(vizMode);
  useEffect(() => {
    vizModeRef.current = vizMode;
  }, [vizMode]);

  // ── Single RAF loop (started once; reads current solver refs each frame) ──
  const frameStateRef = useRef({
    lastFpsTime: 0,
    fpsFrames: 0,
    lastFrameMs: 0,
    adaptCount: 0,
    yawOptStep: 0,
    yawOptBasePwr: 0,
    submitPending: false,
    yawOptTurbine: 0,
    yawOptDir: 1,
    yawOptPrevYaw: 0,
    perfCount: 0,
    perfPending: false,
  });
  // GPU timestamp perf HUD (created in mount effect when supported)
  const diagRef = useRef<DiagnosticsMonitor | null>(null);
  const [diag, setDiag] = useState<DiagSample | null>(null);
  const [diagAlert, setDiagAlert] = useState('');
  const perfQuerySetRef = useRef<GPUQuerySet | null>(null);
  const perfResolveRef = useRef<GPUBuffer | null>(null);
  const perfStagingRef = useRef<GPUBuffer | null>(null);
  const [perfHud, setPerfHud] = useState<{
    solver: number;
    particles: number;
    render: number;
    mlups: number;
  } | null>(null);
  const perfTrackRef = useRef({ step: 0, t: 0 });
  const frame = useCallback(function frame() {
    rafRef.current = requestAnimationFrame(frame);
    const st = frameStateRef.current;
    const canvas = canvasRef.current;
    if (!canvas) return;
    if (!st.lastFpsTime) {
      st.lastFpsTime = performance.now();
      st.lastFrameMs = st.lastFpsTime;
    }
    const now = performance.now();
    st.fpsFrames++;

    // Inline canvas resize (no ctx.configure — swapchain auto-updates)
    {
      const dpr = window.devicePixelRatio || 1;
      const wW = Math.round(canvas.clientWidth * dpr);
      const wH = Math.round(canvas.clientHeight * dpr);
      if (wW > 0 && wH > 0 && (canvas.width !== wW || canvas.height !== wH)) {
        canvas.width = wW;
        canvas.height = wH;
      }
    }

    // Throttled UI state updates (every 500 ms)
    if (now - st.lastFpsTime >= 500) {
      setFps(Math.round((st.fpsFrames * 1000) / (now - st.lastFpsTime)));
      setStepCount(frameRef.current);
      setStepsPerFrame(stepsPFRef.current);
      st.fpsFrames = 0;
      st.lastFpsTime = now;
    }

    // Adaptive steps/frame (every 30 frames; disabled once user sets it manually)
    const dtMs = now - st.lastFrameMs;
    st.lastFrameMs = now;
    if (!manualSpfRef.current && ++st.adaptCount >= 30) {
      st.adaptCount = 0;
      if (dtMs > 22 && stepsPFRef.current > 1) {
        stepsPFRef.current = Math.max(1, stepsPFRef.current - 1);
      } else if (dtMs < 14 && stepsPFRef.current < 32) {
        stepsPFRef.current = Math.min(32, stepsPFRef.current + 1);
      }
    }

    const solver = solverRef.current;
    const r3d = rend3DRef.current;
    const device = deviceRef.current;
    if (!solver || !r3d || !device) return;

    // Backpressure: at most one submitted frame in flight. Without this, a
    // GPU slower than the RAF rate accumulates an unbounded submission queue
    // (starving metrics mapAsync and eventually OOM-crashing the device).
    if (st.submitPending) return;

    const enc = device.createCommandEncoder();

    // Hoisted: metrics readback runs after submit(), outside the running block
    const met = metricsRef.current;
    let diagDue = false;
    let pendingMetrics: {
      snap: number;
      genAtDispatch: number;
      swAtDispatch: SweepState | null;
      idxAtDispatch: number;
    } | null = null;

    if (runningRef.current) {
      const spf = stepsPFRef.current;

      // Gusts: sinusoidal wind-speed modulation (paused during speed sweeps,
      // which own the windSpeed parameter)
      const swNow = sweepRef.current;
      if (!(swNow?.active && swNow.kind === 'speed')) {
        const gAmp = gustAmpRef.current;
        if (gAmp > 0) {
          gustWasActiveRef.current = true;
          if (frameRef.current - lastGustFrameRef.current >= 6) {
            lastGustFrameRef.current = frameRef.current;
            const period = Math.max(gustPeriodRef.current, 1);
            const factor = 1 + (gAmp / 100) * Math.sin((2 * Math.PI * frameRef.current) / period);
            solver.updateParams({ windSpeed: windSpdRef.current * PHYS_TO_LAT * factor });
          }
        } else if (gustWasActiveRef.current) {
          gustWasActiveRef.current = false;
          solver.updateParams({ windSpeed: windSpdRef.current * PHYS_TO_LAT });
        }
      }

      const perfQs = perfQuerySetRef.current;
      for (let s = 0; s < spf; s++) {
        solver.step(
          enc,
          perfQs
            ? {
                querySet: perfQs,
                ...(s === 0 ? { beginIndex: 0 } : {}),
                ...(s === spf - 1 ? { endIndex: 1 } : {}),
              }
            : undefined,
        );
      }
      frameRef.current += spf;

      // Dispatch metrics every N steps. The async readback MUST start after
      // queue.submit(): calling mapAsync() on the staging buffer before the
      // submit that copies into it is a validation error ("used in submit
      // while mapped") and Dawn drops the ENTIRE command buffer.
      metricsStepRef.current += spf;
      if (met && metricsStepRef.current >= METRICS_EVERY) {
        metricsStepRef.current = 0;
        met.dispatch(enc);
        pendingMetrics = {
          snap: frameRef.current,
          genAtDispatch: genRef.current,
          swAtDispatch: sweepRef.current,
          idxAtDispatch: sweepRef.current?.currentIdx ?? -1,
        };
      }

      // ── Direction/speed sweep state machine ───────────────────────────
      const sw = sweepRef.current;
      if (sw?.active) {
        const nTotal = sw.kind === 'dir' ? sw.dirs.length : sw.values.length;
        const valAt = (i: number) => (sw.kind === 'dir' ? sw.dirs[i] : sw.values[i]);
        const applyVal = (v: number) => {
          if (sw.kind === 'dir') solver.updateParams({ windDirectionDeg: v });
          else solver.updateParams({ windSpeed: v * PHYS_TO_LAT });
        };
        sw.stepsDone += spf;
        if (sw.stepsDone >= sw.totalSteps) {
          const avgPower = sw.powerCount > 0 ? sw.powerAccum / sw.powerCount : 0;
          sw.results.push({ dir: valAt(sw.currentIdx), power: avgPower });
          sw.currentIdx++;
          sw.stepsDone = 0;
          sw.powerAccum = 0;
          sw.powerCount = 0;
          if (sw.kind === 'dir') setSweepProgress(sw.currentIdx / nTotal);
          else setSpeedSweepProgress(sw.currentIdx / nTotal);
          if (sw.currentIdx >= nTotal) {
            sw.active = false;
            if (sw.kind === 'dir') setSweepResults([...sw.results]);
            else setSpeedSweepResults([...sw.results]);
            if (sw.kind === 'dir') solver.updateParams({ windDirectionDeg: windDirRef.current });
            else solver.updateParams({ windSpeed: windSpdRef.current * PHYS_TO_LAT });
            sweepRef.current = null;
          } else {
            applyVal(valAt(sw.currentIdx));
          }
        }
      }

      // Iso-surface extraction (periodic, async; discarded if gen moves on)
      if (
        isoEnabledRef.current &&
        isoExtractorRef.current &&
        frameRef.current - lastIsoFrameRef.current >= 120
      ) {
        lastIsoFrameRef.current = frameRef.current;
        const ext = isoExtractorRef.current;
        const genAtExtract = genRef.current;
        const cells = solver.params.nx * solver.params.ny * solver.params.nz;
        const stride = Math.max(1, Math.ceil(Math.cbrt(cells / 500_000)));
        // Reference speed per height from the log profile (so only wake
        // deficits, not the shear layer, are inside the iso-surface)
        const hubCells = solver.params.hubHeight ?? solver.params.nz * 0.5;
        const refSpeeds = new Float32Array(solver.params.nz);
        for (let iz = 0; iz < solver.params.nz; iz++) {
          refSpeeds[iz] =
            windSpdRef.current *
            PHYS_TO_LAT *
            inflowProfileScale(
              iz,
              hubCells,
              solver.params.roughness ?? 0.5,
              solver.params.stabilityL ?? 0,
            );
        }
        ext
          .extract(windSpdRef.current * PHYS_TO_LAT, isoLevelRef.current, stride, refSpeeds)
          .then((mesh) => {
            if (genRef.current === genAtExtract) rend3DRef.current?.setIsoMesh(mesh);
          })
          .catch(() => {});
      }

      // Diagnostics (every ~120 steps; newest populations per solver.ping)
      diagDue = false;
      if (diagRef.current && frameRef.current - lastDiagFrameRef.current >= 120) {
        lastDiagFrameRef.current = frameRef.current;
        diagRef.current.dispatch(enc, solver.ping);
        diagDue = true;
      }

      // Particle advection locked to accumulated solver time
      const psys = particleRef.current;
      if (psys)
        psys.dispatch(
          enc,
          spf,
          windSpdRef.current * PHYS_TO_LAT,
          perfQuerySetRef.current ? { querySet: perfQuerySetRef.current, endIndex: 2 } : undefined,
        );
    }

    r3d.isoEnabled = isoEnabledRef.current;
    r3d.render(
      enc,
      frameRef.current * 0.016,
      windDirRef.current,
      windSpdRef.current * PHYS_TO_LAT,
      vizModeRef.current,
      perfQuerySetRef.current && runningRef.current
        ? { querySet: perfQuerySetRef.current, endIndex: 3 }
        : undefined,
    );
    device.queue.submit([enc.finish()]);
    st.submitPending = true;
    void device.queue.onSubmittedWorkDone().then(() => {
      st.submitPending = false;
    });

    // Perf HUD: resolve GPU timestamps every ~30 frames (async, after submit)
    if (
      perfQuerySetRef.current &&
      perfResolveRef.current &&
      perfStagingRef.current &&
      !st.perfPending &&
      ++st.perfCount >= 30
    ) {
      st.perfCount = 0;
      st.perfPending = true;
      const qs = perfQuerySetRef.current;
      const resBuf = perfResolveRef.current;
      const staging = perfStagingRef.current;
      const enc2 = device.createCommandEncoder();
      enc2.resolveQuerySet(qs, 0, 4, resBuf, 0);
      enc2.copyBufferToBuffer(resBuf, 0, staging, 0, 32);
      device.queue.submit([enc2.finish()]);
      staging
        .mapAsync(GPUMapMode.READ)
        .then(() => {
          const ts = new BigUint64Array(staging.getMappedRange().slice(0));
          staging.unmap();
          st.perfPending = false;
          const ms = (a: bigint, b: bigint) => (b > a ? Number(b - a) / 1e6 : null);
          const solverMs = ms(ts[0], ts[1]);
          const partMs = ms(ts[1], ts[2]);
          const renderMs = ms(ts[2], ts[3]);
          if (solverMs !== null && partMs !== null && renderMs !== null) {
            // MLUPS from wall-clock step rate between perf samples
            const nowMs = performance.now();
            const track = perfTrackRef.current;
            const cells = solver.params.nx * solver.params.ny * solver.params.nz;
            let mlups = 0;
            if (track.t > 0 && nowMs > track.t) {
              mlups = ((frameRef.current - track.step) * cells) / ((nowMs - track.t) / 1000) / 1e6;
            }
            track.step = frameRef.current;
            track.t = nowMs;
            setPerfHud({ solver: solverMs, particles: partMs, render: renderMs, mlups });
          }
        })
        .catch(() => {
          st.perfPending = false;
        });
    }

    // Diagnostics readback AFTER submit (same rule as metrics)
    if (diagDue && diagRef.current) {
      const genAtDiag = genRef.current;
      diagRef.current
        .read()
        .then((s) => {
          if (!s || genRef.current !== genAtDiag) return;
          setDiag(s);
          // PI hub-speed control: integral-only adjustment of geostrophic
          // forcing toward the target hub speed (probe is freestream-side)
          if (piEnabledRef.current) {
            const err = windSpdRef.current * PHYS_TO_LAT - s.hubSpeed;
            setGeoForce((prev) => Math.min(0.001, Math.max(0, prev + 0.01 * err)));
          }
          if (s.nanCells > 0 || s.mach > 0.6) {
            setRunning(false);
            runningRef.current = false;
            setDiagAlert(
              s.nanCells > 0
                ? `⚠ Diagnostics: ${s.nanCells} NaN cells — simulation paused`
                : `⚠ Diagnostics: Mach ${s.mach.toFixed(2)} too high — simulation paused`,
            );
          }
        })
        .catch(() => {});
    }

    // Metrics readback AFTER submit (see note at dispatch site above)
    if (pendingMetrics && met) {
      const pm = pendingMetrics;
      met
        .read()
        .then((res) => {
          if (!res || genRef.current !== pm.genAtDispatch) return;
          lastMetricsRef.current = res;
          setMetricsHistory((h) => {
            const next = [...h, { step: pm.snap, metrics: res }];
            if (next.length <= 500) return next;
            // Decimate (keep every 2nd sample + last) instead of dropping the
            // oldest history — long runs keep full-span coverage.
            const kept = next.filter((_, i) => i % 2 === 0 || i === next.length - 1);
            return kept;
          });
          const sw = sweepRef.current;
          if (sw?.active && sw === pm.swAtDispatch && sw.currentIdx === pm.idxAtDispatch) {
            sw.powerAccum += res.reduce((s, m) => s + m.power, 0);
            sw.powerCount++;
          }
          if (yawOptRef.current && res.length > 0 && solver.turbines.length > 0) {
            // Per-turbine gradient ascent: trial ±2° yaw on one turbine at a
            // time (cycling), keep only if farm power improves >1%.
            const farmPwr = res.reduce((s, m) => s + m.power, 0);
            st.yawOptStep++;
            const idx = st.yawOptTurbine % solver.turbines.length;
            if (st.yawOptStep === 1) {
              st.yawOptBasePwr = farmPwr;
              st.yawOptPrevYaw = solver.turbines[idx].yawDeg;
              solver.updateTurbineYaw(idx, st.yawOptPrevYaw + st.yawOptDir * 2);
            } else if (st.yawOptStep >= 3) {
              if (farmPwr < st.yawOptBasePwr * 0.99) {
                solver.updateTurbineYaw(idx, st.yawOptPrevYaw); // revert trial
                st.yawOptDir *= -1;
              } else {
                st.yawOptBasePwr = farmPwr; // keep trial yaw
              }
              st.yawOptTurbine++;
              st.yawOptStep = 0;
            }
          }
        })
        .catch(() => {
          /* read() never rejects; belt-and-braces */
        });
    }
  }, []);

  // ── Initial setup (single mount; StrictMode-safe via cancelled flag) ──────
  useEffect(() => {
    let cancelled = false;
    const gen = genRef; // stable ref object for cleanup (lint)

    (async () => {
      if (!navigator.gpu) {
        setGpuError('WebGPU unavailable. Use Chrome 113+.');
        return;
      }
      const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
      if (cancelled) return;
      if (!adapter) {
        setGpuError('No WebGPU adapter found.');
        return;
      }
      const device = await adapter.requestDevice();
      if (cancelled) {
        try {
          device.destroy();
        } catch {
          /* ignore */
        }
        return;
      }
      device.lost.then((i) => {
        if (i.reason !== 'destroyed') setGpuError(`GPU device lost: ${i.message}`);
      });
      device.addEventListener('uncapturederror', (e: GPUUncapturedErrorEvent) => {
        console.error(e.error);
        setGpuError(`GPU validation error: ${e.error.message}`);
      });
      deviceRef.current = device;

      // Perf HUD timestamp queries (optional feature — absent = HUD hidden)
      try {
        if (device.features.has('timestamp-query')) {
          perfQuerySetRef.current = device.createQuerySet({ type: 'timestamp', count: 4 });
          perfResolveRef.current = device.createBuffer({
            label: 'perf-resolve',
            size: 32,
            usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
          });
          perfStagingRef.current = device.createBuffer({
            label: 'perf-staging',
            size: 32,
            usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
          });
        }
      } catch {
        perfQuerySetRef.current = null;
      }

      const canvas = canvasRef.current;
      if (!canvas) {
        setGpuError('Canvas not ready.');
        return;
      }
      canvas.width = (canvas.clientWidth || window.innerWidth) * window.devicePixelRatio;
      canvas.height = (canvas.clientHeight || window.innerHeight) * window.devicePixelRatio;
      const ctx = canvas.getContext('webgpu') as GPUCanvasContext;
      ctx.configure({
        device,
        format: navigator.gpu.getPreferredCanvasFormat(),
        alphaMode: 'opaque',
      });
      ctxRef.current = ctx;

      const ok = await startSim(
        device,
        ctx,
        solverTypeRef.current,
        domainIdxRef.current,
        {},
        genRef.current,
      );
      if (cancelled || !ok) return;
      rafRef.current = requestAnimationFrame(frame);
    })().catch((e) => {
      if (!cancelled) setGpuError(String(e));
    });

    return () => {
      cancelled = true;
      gen.current++; // invalidate in-flight async work
      cancelAnimationFrame(rafRef.current);
      destroySimObjects();
      try {
        perfQuerySetRef.current?.destroy();
      } catch {
        /* ignore */
      }
      try {
        perfResolveRef.current?.destroy();
      } catch {
        /* ignore */
      }
      try {
        perfStagingRef.current?.destroy();
      } catch {
        /* ignore */
      }
      perfQuerySetRef.current = null;
      perfResolveRef.current = null;
      perfStagingRef.current = null;
      try {
        deviceRef.current?.destroy();
      } catch {
        /* already destroyed */
      }
      deviceRef.current = null;
      ctxRef.current = null;
    };
  }, [startSim, destroySimObjects, frame]);

  // ── Restart handler (destroys the old sim; loop keeps running on new refs) ─
  const handleRestart = useCallback(async () => {
    if (!deviceRef.current || !ctxRef.current) return;
    const genId = ++genRef.current;
    setGpuError('');
    setReady(false);
    setRunning(false);
    runningRef.current = false;
    sweepRef.current = null; // a restart kills any running sweep
    destroySimObjects();

    const currentParams: Partial<SolverParams> = {
      windSpeed: windSpeedMs * PHYS_TO_LAT,
      windDirectionDeg: windDir,
      turbulenceIntensity: ti,
      smagorinskyCs: cs,
      wakeStrength,
      yawOffset,
      coriolisF,
      roughness,
      stabilityL,
      geoForce,
    };
    try {
      await startSim(
        deviceRef.current,
        ctxRef.current,
        solverType,
        domainIdx,
        currentParams,
        genId,
      );
    } catch (e) {
      if (genRef.current === genId) setGpuError(String(e));
    }
  }, [
    solverType,
    domainIdx,
    windSpeedMs,
    windDir,
    ti,
    cs,
    wakeStrength,
    yawOffset,
    coriolisF,
    roughness,
    stabilityL,
    geoForce,
    startSim,
    destroySimObjects,
  ]);

  // ── E2E/diagnostic hook (only with ?e2e=1; used by Playwright smoke test) ─
  useEffect(() => {
    if (!new URLSearchParams(window.location.search).has('e2e')) return;
    (window as unknown as { __les?: unknown }).__les = {
      step: () => frameRef.current,
      metrics: () => lastMetricsRef.current,
      solverTime: () => solverRef.current?.time ?? -1,
      snapshot: async () => (rend3DRef.current ? rend3DRef.current.captureSnapshot() : ''),
      iso: () => {
        const r = rend3DRef.current as unknown as {
          isoEnabled?: boolean;
          isoVertexCount?: number;
        } | null;
        return r ? { enabled: r.isoEnabled, verts: r.isoVertexCount } : null;
      },
      metricsState: () => {
        const m = metricsRef.current as unknown as {
          inFlight?: boolean[];
          latestSlot?: number;
        } | null;
        return m ? { inFlight: m.inFlight, latestSlot: m.latestSlot } : null;
      },
    };
  }, []);

  // ── Direction sweep start callback (returns false if no solver yet) ──────
  const startSweep = useCallback((nDirs: number, stepsPerDir: number): boolean => {
    if (!solverRef.current) return false;
    const dirs = Array.from({ length: nDirs }, (_, i) => Math.round((i * 360) / nDirs));
    setSweepResults(null);
    setSweepProgress(0);
    sweepRef.current = {
      active: true,
      kind: 'dir',
      dirs,
      values: [],
      currentIdx: 0,
      totalSteps: stepsPerDir,
      stepsDone: 0,
      powerAccum: 0,
      powerCount: 0,
      results: [],
    };
    solverRef.current.updateParams({ windDirectionDeg: dirs[0] });
    return true;
  }, []);

  // ── Speed sweep start callback (values in m/s) ────────────────────────────
  const startSpeedSweep = useCallback(
    (nPoints: number, stepsPerPoint: number, minMs: number, maxMs: number): boolean => {
      if (!solverRef.current) return false;
      const lo = Math.min(minMs, maxMs),
        hi = Math.max(minMs, maxMs);
      const values = Array.from({ length: nPoints }, (_, i) =>
        nPoints === 1 ? lo : lo + ((hi - lo) * i) / (nPoints - 1),
      );
      setSpeedSweepResults(null);
      setSpeedSweepProgress(0);
      sweepRef.current = {
        active: true,
        kind: 'speed',
        dirs: [],
        values,
        currentIdx: 0,
        totalSteps: stepsPerPoint,
        stepsDone: 0,
        powerAccum: 0,
        powerCount: 0,
        results: [],
      };
      solverRef.current.updateParams({ windSpeed: values[0] * PHYS_TO_LAT });
      return true;
    },
    [],
  );

  // ── Canvas resize: checked inline at the start of each RAF frame ────────────
  // No ResizeObserver and no ctx.configure() call after resize.
  // Per WebGPU spec, setting canvas.width/height automatically updates the
  // swapchain texture on the next getCurrentTexture() — no reconfigure needed.
  // ── Reactive param updates ────────────────────────────────────────────────
  const upd = useCallback((p: Partial<SolverParams>) => solverRef.current?.updateParams(p), []);
  useEffect(() => {
    upd({ windSpeed: windSpeedMs * PHYS_TO_LAT });
  }, [windSpeedMs, upd]);
  useEffect(() => {
    upd({ windDirectionDeg: windDir });
  }, [windDir, upd]);
  useEffect(() => {
    upd({ turbulenceIntensity: ti });
  }, [ti, upd]);
  useEffect(() => {
    upd({ smagorinskyCs: cs });
  }, [cs, upd]);
  useEffect(() => {
    upd({ wakeStrength });
  }, [wakeStrength, upd]);
  useEffect(() => {
    upd({ yawOffset });
  }, [yawOffset, upd]);
  useEffect(() => {
    upd({ coriolisF });
  }, [coriolisF, upd]);
  useEffect(() => {
    upd({ roughness });
  }, [roughness, upd]);
  useEffect(() => {
    upd({ stabilityL });
  }, [stabilityL, upd]);
  useEffect(() => {
    upd({ geoForce });
  }, [geoForce, upd]);
  // Keep particle seeding/speed colour in sync with the wind (reseeds on dir change)
  useEffect(() => {
    particleRef.current?.setWind(windSpeedMs * PHYS_TO_LAT, windDir);
  }, [windSpeedMs, windDir]);

  // ── Pointer handlers (mouse + touch + pinch) ──────────────────────────────
  const pointersRef = useRef(new Map<number, { x: number; y: number }>());
  const pinchDistRef = useRef(0);
  const onPointerDown = useCallback((e: React.PointerEvent) => {
    e.preventDefault();
    canvasRef.current?.setPointerCapture?.(e.pointerId);
    pointersRef.current.set(e.pointerId, { x: e.clientX, y: e.clientY });
    mouseRef.current = { down: true, button: e.button, lastX: e.clientX, lastY: e.clientY };
    if (pointersRef.current.size === 2) {
      const [a, b] = [...pointersRef.current.values()];
      pinchDistRef.current = Math.hypot(a.x - b.x, a.y - b.y);
    }
  }, []);
  const onPointerMove = useCallback((e: React.PointerEvent) => {
    const cam = rend3DRef.current?.camera;
    if (!cam || !pointersRef.current.has(e.pointerId)) return;
    const prev = pointersRef.current.get(e.pointerId)!;
    const dx = e.clientX - prev.x,
      dy = e.clientY - prev.y;
    pointersRef.current.set(e.pointerId, { x: e.clientX, y: e.clientY });

    if (pointersRef.current.size === 2) {
      // Pinch zoom (spreading fingers zooms in)
      const [a, b] = [...pointersRef.current.values()];
      const dist = Math.hypot(a.x - b.x, a.y - b.y);
      if (pinchDistRef.current > 0) cam.handleWheel(-(dist - pinchDistRef.current) * 3);
      pinchDistRef.current = dist;
      return;
    }
    const m = mouseRef.current;
    if (!m.down) return;
    if ((e.buttons & 2) !== 0) {
      // right-button pan (mouse)
      const sc = cam.radius * 0.0015;
      for (let k = 0; k < 3; k++) cam.target[k] -= sc * (dx * cam.right[k] - dy * cam.up[k]);
      cam._recompute();
    } else {
      cam.handleMouseDelta(dx, dy);
    }
    m.lastX = e.clientX;
    m.lastY = e.clientY;
  }, []);
  const onPointerUp = useCallback((e: React.PointerEvent) => {
    pointersRef.current.delete(e.pointerId);
    if (pointersRef.current.size === 0) {
      mouseRef.current.down = false;
      pinchDistRef.current = 0;
    }
  }, []);
  const onWheel = useCallback((e: React.WheelEvent) => {
    rend3DRef.current?.camera.handleWheel(e.deltaY);
  }, []);
  const onContextMenu = useCallback((e: React.MouseEvent) => e.preventDefault(), []);
  const resetCamera = useCallback(() => {
    const preset = DOMAIN_PRESETS[domainIdx];
    rend3DRef.current?.camera.resetTo(
      [preset.nx / 2, preset.ny / 2, preset.nz * 0.45],
      Math.PI * 1.1,
      0.4,
      Math.max(preset.nx, preset.ny) * 1.9,
    );
  }, [domainIdx]);

  // ── Keyboard shortcuts + WebM recording (extracted hooks) ─────────────────
  useKeyboardShortcuts({
    onToggleRun: () => setRunning((r) => !r),
    onResetCamera: resetCamera,
    onToggleHelp: () => setShowHelp((h) => !h),
    onCloseHelp: () => setShowHelp(false),
  });
  const { recording, toggle: toggleRecordDirect } = useVideoRecorder(() => frameRef.current);
  const toggleRecord = useCallback(
    () => toggleRecordDirect(canvasRef.current),
    [toggleRecordDirect],
  );

  const preset = DOMAIN_PRESETS[domainIdx];

  return (
    <div
      className="relative w-screen bg-[#020917] overflow-hidden select-none flex flex-col"
      style={{ height: '100dvh' }}
    >
      {/* 3D canvas — fills remaining height above chart */}
      <div className="relative flex-1 min-h-0">
        <canvas
          ref={canvasRef}
          role="img"
          aria-label="3D wind farm simulation. Drag to orbit, right-drag to pan, scroll or pinch to zoom."
          className="absolute inset-0 w-full h-full cursor-grab active:cursor-grabbing [touch-action:none]"
          onPointerDown={onPointerDown}
          onPointerMove={onPointerMove}
          onPointerUp={onPointerUp}
          onPointerCancel={onPointerUp}
          onWheel={onWheel}
          onContextMenu={onContextMenu}
        />

        <HelpOverlay open={showHelp} onClose={() => setShowHelp(false)} />

        {/* GPU error */}
        {gpuError && (
          <div className="absolute inset-0 flex items-center justify-center bg-black/80 z-50 p-8">
            <div className="max-w-sm text-center">
              <p className="text-4xl mb-3">⚠️</p>
              <h2 className="text-white text-lg font-bold mb-2">WebGPU error</h2>
              <p className="text-slate-300 text-sm">{gpuError}</p>
            </div>
          </div>
        )}

        {/* Loading */}
        {!ready && !gpuError && (
          <div className="absolute inset-0 flex items-center justify-center bg-[#020917]/90 z-40">
            <div className="text-center">
              <div className="w-10 h-10 border-4 border-cyan-500 border-t-transparent rounded-full animate-spin mx-auto mb-3" />
              <p className="text-cyan-300 text-sm">
                Initialising {solverType.toUpperCase()} solver…
              </p>
            </div>
          </div>
        )}

        {/* LBM Config panel (top-left, replaces old sliders for physics) */}
        <LbmConfig
          params={{
            windSpeed: windSpeedMs * PHYS_TO_LAT,
            windDirectionDeg: windDir,
            turbulenceIntensity: ti,
            smagorinskyCs: cs,
            wakeStrength,
            yawOffset,
            coriolisF,
            roughness,
            stabilityL,
          }}
          solverType={solverType}
          stepsPerFrame={stepsPerFrame}
          domainPresetIdx={domainIdx}
          onParamChange={(key, value) => {
            if (key === 'windSpeed') setWindSpeedMs(value / PHYS_TO_LAT);
            else if (key === 'windDirectionDeg') setWindDir(value);
            else if (key === 'turbulenceIntensity') setTi(value);
            else if (key === 'smagorinskyCs') setCs(value);
            else if (key === 'wakeStrength') setWakeStrength(value);
            else if (key === 'yawOffset') setYawOffset(value);
            else if (key === 'coriolisF') setCoriolisF(value);
            else if (key === 'roughness') setRoughness(value);
            else if (key === 'stabilityL') setStabilityL(value);
          }}
          onSolverChange={(t) => {
            setSolverType(t);
          }}
          onStepsChange={(n) => {
            manualSpfRef.current = true;
            stepsPFRef.current = n;
            setStepsPerFrame(n);
          }}
          onDomainChange={(i) => {
            customTurbinesRef.current = null;
            setDomainIdx(i);
          }}
          onRestart={handleRestart}
        />

        {/* Mobile controls toggle */}
        <button
          onClick={() => setMobileOpen((o) => !o)}
          aria-label="Toggle control panel"
          className="md:hidden absolute right-4 top-4 z-20 px-3 py-2 rounded-xl bg-black/70 border border-white/20 text-white text-sm"
        >
          ☰ Controls
        </button>

        {/* Legacy quick controls (right side) */}
        <aside
          className={`${mobileOpen ? 'flex' : 'hidden'} md:flex absolute right-4 top-16 md:top-4 bottom-4 w-52 flex-col gap-2 z-10 pointer-events-auto`}
        >
          <div className="bg-black/65 backdrop-blur rounded-xl p-3 border border-white/10">
            <div className="flex items-start justify-between">
              <h1 className="text-white font-bold text-sm">WebGPU LES Lab</h1>
              <button
                onClick={() => setShowHelp(true)}
                aria-label="Help and shortcuts (?)"
                className="text-slate-400 hover:text-white text-sm font-bold px-1"
              >
                ?
              </button>
            </div>
            <p className="text-slate-500 text-[11px] mt-0.5">
              {solverType === 'd3q27-trt' ? 'D3Q27 TRT' : 'D3Q19 BGK'} · Smagorinsky · AD
            </p>
            <div className="flex flex-wrap gap-1 mt-2 text-[11px] font-mono">
              <span className="text-slate-500">
                {preset.nx}×{preset.ny}×{preset.nz}
              </span>
              <span className="text-slate-400">{fps} fps</span>
              <span className="text-cyan-500">t={stepCount}</span>
            </div>
            {perfHud && (
              <p
                className="text-[10px] font-mono text-slate-500 mt-1"
                title="GPU pass times (timestamp queries)"
              >
                GPU solve {perfHud.solver.toFixed(1)}ms · part {perfHud.particles.toFixed(1)}ms ·
                draw {perfHud.render.toFixed(1)}ms
                {perfHud.mlups > 0 && <> · {perfHud.mlups.toFixed(1)} MLUPS</>}
              </p>
            )}
            {diag && (
              <p
                className="text-[10px] font-mono text-slate-500 mt-0.5"
                title="Diagnostics (strided GPU sample): max Mach, mass drift vs initial rho=1, mean kinetic energy, NaN cells, negative-population fraction"
              >
                Mach {diag.mach.toFixed(2)} · Δmass {diag.massDriftPct >= 0 ? '+' : ''}
                {diag.massDriftPct.toFixed(1)}% · KE {diag.keMean.toExponential(1)} · NaN{' '}
                {diag.nanCells}
              </p>
            )}
            {diagAlert && (
              <p className="text-[11px] font-semibold text-red-400 mt-1">{diagAlert}</p>
            )}
          </div>

          <button
            onClick={() => setRunning((r) => !r)}
            disabled={!ready}
            className={`py-2 rounded-xl text-sm font-semibold border transition-colors ${
              running
                ? 'bg-amber-500/20 border-amber-500/50 text-amber-300 hover:bg-amber-500/30'
                : 'bg-cyan-500/20  border-cyan-500/50  text-cyan-300  hover:bg-cyan-500/30'
            } disabled:opacity-40`}
          >
            {running ? '⏸ Pause' : '▶ Run'}
          </button>

          <div className="flex-1 overflow-y-auto space-y-2">
            <Section title="Wind">
              <Slider
                label="Speed"
                value={windSpeedMs}
                min={4}
                max={20}
                step={0.5}
                unit=" m/s"
                digits={1}
                onChange={setWindSpeedMs}
              />
              <Slider
                label="Dir"
                value={windDir}
                min={0}
                max={359}
                step={1}
                unit="°"
                digits={0}
                onChange={setWindDir}
              />
              <Slider
                label="TI"
                value={ti}
                min={0.01}
                max={0.25}
                step={0.01}
                digits={2}
                onChange={setTi}
              />
              <Slider
                label="Gust amp"
                value={gustAmp}
                min={0}
                max={30}
                step={1}
                unit=" %"
                digits={0}
                onChange={setGustAmp}
              />
              <Slider
                label="Gust period"
                value={gustPeriod}
                min={200}
                max={4000}
                step={100}
                unit=" steps"
                digits={0}
                onChange={setGustPeriod}
              />
              <Slider
                label="Geo force"
                value={geoForce * 10000}
                min={-10}
                max={10}
                step={0.5}
                unit="×10⁻⁴"
                digits={1}
                onChange={(v) => setGeoForce(v / 10000)}
              />
              <label className="flex items-center gap-2 text-[11px] text-slate-300 cursor-pointer">
                <input
                  type="checkbox"
                  checked={piEnabled}
                  onChange={(e) => setPiEnabled(e.target.checked)}
                  aria-label="PI hub-speed control"
                  className="accent-cyan-400"
                />
                PI hub-speed control (geostrophic)
              </label>
            </Section>
            <Section title="Farm">
              <Slider
                label="Wake str"
                value={wakeStrength}
                min={0.1}
                max={1.5}
                step={0.05}
                digits={2}
                onChange={setWakeStrength}
              />
              <Slider
                label="Cs"
                value={cs}
                min={0.05}
                max={0.28}
                step={0.01}
                digits={3}
                onChange={setCs}
              />
              <Slider
                label="Yaw off"
                value={yawOffset}
                min={-30}
                max={30}
                step={1}
                unit="°"
                digits={0}
                onChange={setYawOffset}
              />
            </Section>
            <Section title="Camera">
              <p className="text-[11px] text-slate-400 mb-2">
                Left-drag: orbit · Right-drag: pan · Scroll: zoom
              </p>
              <button
                onClick={resetCamera}
                className="w-full py-1.5 text-[11px] rounded-lg border bg-white/5 border-white/10 text-slate-300 hover:bg-white/15"
              >
                ↺ Reset camera
              </button>
            </Section>
            <Section title="Performance">
              <Slider
                label="Steps/frame"
                value={stepsPerFrame}
                min={1}
                max={32}
                step={1}
                digits={0}
                onChange={(n) => {
                  manualSpfRef.current = true;
                  stepsPFRef.current = n;
                  setStepsPerFrame(n);
                }}
              />
              <p className="text-[10px] text-slate-500 mt-1">
                Auto-tunes to maintain 50 fps until you set it manually
              </p>
            </Section>
            <Section title="Yaw Optimization">
              <button
                onClick={() => setYawOpt((v) => !v)}
                className={`w-full py-1 rounded text-[11px] border transition-colors ${
                  yawOpt
                    ? 'bg-green-500/20 border-green-500/50 text-green-300'
                    : 'bg-white/5 border-white/10 text-slate-400 hover:bg-white/10'
                }`}
              >
                {yawOpt ? '🟢 Auto-yaw ON' : '⚙ Enable auto-yaw'}
              </button>
              <p className="text-[10px] text-slate-500 mt-1">Gradient ascent on farm power</p>
            </Section>
            {ready && (
              <AblProfile
                windSpeedMs={windSpeedMs}
                hubHeightM={80}
                roughnessM={roughness * 0.5} // approx: 1 cell ≈ 0.5 m roughness
                stabilityL={stabilityL * 0.5}
                maxZ={150}
              />
            )}
            <div className="bg-black/50 backdrop-blur rounded-xl p-3 border border-white/10">
              <p className="text-[10px] text-slate-500 mb-1 uppercase tracking-wider">
                Visualisation
              </p>
              <div className="flex gap-1 mb-2">
                {[
                  ['Deficit', '#e60d0d'],
                  ['Vorticity', '#a78bfa'],
                  ['Q-crit', '#fbbf24'],
                ].map(([label, color], idx) => (
                  <button
                    key={idx}
                    onClick={() => setVizMode(idx)}
                    className={`flex-1 py-0.5 rounded text-[10px] border transition-colors ${
                      vizMode === idx
                        ? 'bg-white/15 border-white/30 text-white'
                        : 'bg-white/5 border-white/10 text-slate-400'
                    }`}
                    style={vizMode === idx ? { borderColor: color } : {}}
                  >
                    {label}
                  </button>
                ))}
              </div>
              <div
                className="h-2 rounded w-full mb-1"
                style={{
                  background:
                    vizMode === 0
                      ? 'linear-gradient(to right,#0d26f2,#00d9e5,#ffe60d,#e60d0d)'
                      : vizMode === 1
                        ? 'linear-gradient(to right,#000,#5b21b6,#e879f9,#fff)'
                        : 'linear-gradient(to right,#000,#ca8a04,#fbbf24,#fff)',
                }}
              />
              <div className="flex justify-between text-[10px] text-slate-500">
                <span>{vizMode === 0 ? '0%' : vizMode === 1 ? '0' : 'Q<0'}</span>
                <span>{vizMode === 0 ? '50%+' : vizMode === 1 ? 'high' : 'Q>0'}</span>
              </div>
              <label className="flex items-center gap-2 mt-2 text-[11px] text-slate-300 cursor-pointer">
                <input
                  type="checkbox"
                  checked={isoEnabled}
                  onChange={(e) => setIsoEnabled(e.target.checked)}
                  aria-label="Show wake iso-surface"
                  className="accent-cyan-400"
                />
                Wake iso-surface (deficit ≥ {(isoLevel * 100).toFixed(0)}%)
              </label>
              {isoEnabled && (
                <Slider
                  label="Iso level"
                  value={isoLevel}
                  min={0.02}
                  max={0.5}
                  step={0.01}
                  digits={2}
                  onChange={setIsoLevel}
                />
              )}
              <button
                onClick={() => setShowChart((v) => !v)}
                className="mt-2 w-full py-1 text-[11px] rounded border border-white/10 bg-white/5 text-slate-400 hover:bg-white/10"
              >
                {showChart ? 'Hide' : 'Show'} convergence charts
              </button>
            </div>
          </div>
        </aside>

        {/* Info badge + tools (bottom-left) */}
        <div className="absolute bottom-4 left-4 flex flex-col gap-2 z-10">
          <div className="bg-black/50 backdrop-blur rounded-xl p-2.5 border border-white/10 text-[11px] text-slate-400 font-mono">
            <p className="text-slate-200 font-semibold mb-0.5">Collision model</p>
            {solverType === 'd3q27-trt' ? (
              <>
                <p>D3Q27 TRT · Λ=3/16 (magic nr)</p>
                <p>ω+: Smagorinsky SGS · ω-: bulk</p>
                <p>27 velocities → fully isotropic</p>
              </>
            ) : (
              <>
                <p>D3Q19 BGK · single relaxation</p>
                <p>SGS: Smagorinsky Cs={cs.toFixed(2)}</p>
              </>
            )}
            <p className="mt-0.5 text-slate-500">BC: inflow/periodic-Y/BB/free-slip-top</p>
            {stabilityL !== 0 && (
              <p className="text-yellow-400 mt-0.5">
                ABL: {stabilityL > 0 ? 'stable' : 'unstable'} (L={stabilityL})
              </p>
            )}
            {coriolisF !== 0 && (
              <p className="text-purple-400">Coriolis: f={(coriolisF * 1e4).toFixed(1)}×10⁻⁴</p>
            )}
          </div>

          {/* Tool buttons */}
          <div className="flex flex-wrap gap-1.5">
            {ready && (
              <AepPanel
                history={metricsHistory}
                turbines={turbineLabels}
                windSpeedMs={windSpeedMs}
                windRecords={windRecords}
              />
            )}
            {ready && turbineGeom.length > 0 && (
              <WakeComparisonPanel
                turbines={turbineGeom}
                nx={preset.nx}
                ny={preset.ny}
                windSpeedMs={windSpeedMs}
                windDirDeg={windDir}
                history={metricsHistory}
              />
            )}
            {ready && (
              <ReportExporter
                canvasRef={canvasRef}
                history={metricsHistory}
                turbines={turbineLabels}
                windSpeedMs={windSpeedMs}
                windDirDeg={windDir}
                solverType={solverType}
                domainLabel={preset.label}
                roughness={roughness}
                stabilityL={stabilityL}
                coriolisF={coriolisF}
                stepCount={stepCount}
                fps={fps}
                onCaptureSnapshot={async () => {
                  const r = rend3DRef.current;
                  return r ? r.captureSnapshot() : '';
                }}
              />
            )}
            <Era5Importer
              onApply={(spd, dir) => {
                setWindSpeedMs(spd);
                setWindDir(dir);
              }}
              onRecords={setWindRecords}
            />
            {ready && turbineGeom.length > 0 && (
              <TurbineLayoutEditor
                nx={preset.nx}
                ny={preset.ny}
                nz={preset.nz}
                initialTurbines={turbineGeom}
                onApplyLayout={(newTurbines) => {
                  customTurbinesRef.current = newTurbines;
                  handleRestart();
                }}
              />
            )}
            {ready && (
              <DirectionSweep
                onStartSweep={startSweep}
                sweepResults={sweepResults}
                sweepProgress={sweepProgress}
                windRecords={windRecords}
                windSpeedMs={windSpeedMs}
              />
            )}
            {ready && (
              <SpeedSweepPanel
                onStartSpeedSweep={startSpeedSweep}
                sweepResults={speedSweepResults}
                sweepProgress={speedSweepProgress}
              />
            )}
            {ready && (
              <button
                onClick={toggleRecord}
                className={`text-xs border rounded px-3 py-1 backdrop-blur ${
                  recording
                    ? 'bg-red-500/30 border-red-400/60 text-red-200 animate-pulse'
                    : 'bg-black/50 border-white/10 text-white hover:bg-white/10'
                }`}
              >
                {recording ? '⏹ Stop & download WebM' : '⏺ Record WebM'}
              </button>
            )}
          </div>
        </div>
      </div>

      {/* Convergence charts (collapsible bottom strip) */}
      <MetricsChart
        history={metricsHistory}
        turbines={turbineLabels}
        uRef={windSpeedMs * PHYS_TO_LAT}
        visible={showChart && ready}
      />
    </div>
  );
}
