import React, {
  useCallback, useEffect, useRef, useState,
} from 'react';

import { LbmD3Q19Solver, PHYS_TO_LAT, type Turbine, type SolverParams } from '../solver/lbmD3Q19';
import { LbmD3Q27Solver }  from '../solver/lbmD3Q27';
import { SolverMetrics, type TurbineMetrics } from '../solver/SolverMetrics';
import { Renderer3D }      from '../render/renderer3D';
import { ParticleSystem }  from '../render/ParticleSystem';
import LbmConfig, { DOMAIN_PRESETS, type SolverType } from '../components/LbmConfig';
import MetricsChart, { type MetricsSample } from '../components/MetricsChart';
import AepPanel           from '../components/AepPanel';
import WakeComparisonPanel from '../components/WakeComparisonPanel';
import AblProfile          from '../components/AblProfile';
import ReportExporter      from '../components/ReportExporter';
import Era5Importer        from '../components/Era5Importer';
import TurbineLayoutEditor from '../components/TurbineLayoutEditor';
import DirectionSweep, { type SweepResult } from '../components/DirectionSweep';
import type { WindRecord } from '../components/WindRose';

// ── Turbine layout — scaled from domain size ────────────────────────────────
function makeTurbines(nx: number, ny: number, nz: number): Turbine[] {
  const r  = Math.max(4, Math.round(nx * 0.047));
  const h  = Math.round(nz * 0.50);
  const cols = [0.27, 0.55, 0.82].map(f => Math.round(f * nx));
  const rows = [0.21, 0.36, 0.50, 0.64, 0.79].map(f => Math.round(f * ny));
  const ts: Turbine[] = [];
  cols.forEach((x, ci) => {
    const ri = ci % 2 === 0 ? [0,2,4] : [1,3];
    ri.forEach(r2 => ts.push({ x, y: rows[r2], z:0, radius: r, hubHeight: h, ct:0.78, yawDeg:0 }));
  });
  return ts;
}

const METRICS_EVERY = 30;   // dispatch metrics every N simulation steps
const PARTICLE_EVERY = 2;   // dispatch particle advection every N frames

// Common interface for both solver types (duck-typed)
type AnyLbmSolver = {
  step:           (enc: GPUCommandEncoder) => void;
  updateParams:   (p: Partial<SolverParams>) => void;
  macro:          GPUBuffer;
  turbineBuffer:  GPUBuffer;
  paramsBuffer:   GPUBuffer;
  params:         SolverParams;
  turbines:       Turbine[];
  time:           number;
};

// ── UI helpers ───────────────────────────────────────────────────────────────
type SliderProps = {
  label:string; value:number; min:number; max:number; step:number;
  unit?:string; digits?:number; onChange:(v:number)=>void;
};
function Slider({label,value,min,max,step,unit='',digits=2,onChange}:SliderProps) {
  return (
    <div className="mb-3">
      <div className="flex justify-between text-xs mb-1 text-slate-300">
        <span>{label}</span>
        <span className="font-mono text-cyan-300">{value.toFixed(digits)}{unit}</span>
      </div>
      <input type="range" min={min} max={max} step={step} value={value}
        onChange={e=>onChange(Number(e.target.value))} className="w-full" />
    </div>
  );
}
function Section({title,children}:{title:string;children:React.ReactNode}) {
  return (
    <div className="bg-black/50 backdrop-blur rounded-xl p-3 border border-white/10">
      <h3 className="text-[10px] font-semibold text-slate-500 uppercase tracking-wider mb-2">{title}</h3>
      {children}
    </div>
  );
}

// ── Main component ────────────────────────────────────────────────────────────
export default function OffshoreWindFarmLab() {
  const canvasRef      = useRef<HTMLCanvasElement|null>(null);
  const solverRef      = useRef<AnyLbmSolver|null>(null);
  const metricsRef     = useRef<SolverMetrics|null>(null);
  const rend3DRef      = useRef<Renderer3D|null>(null);
  const particleRef    = useRef<ParticleSystem|null>(null);
  const deviceRef      = useRef<GPUDevice|null>(null);
  const ctxRef         = useRef<GPUCanvasContext|null>(null);
  const rafRef         = useRef<number>(0);
  const frameRef       = useRef<number>(0);
  const initDoneRef    = useRef(false);
  const runningRef     = useRef(false);
  const stepsPFRef     = useRef(8);
  const windDirRef     = useRef(270);
  const windSpdRef     = useRef(10);
  const metricsStepRef = useRef(0);
  const particleFrame  = useRef(0);
  const lastFrameMs    = useRef(performance.now());
  const pendingResizeRef = useRef<{w:number; h:number} | null>(null);

  const [ready,    setReady]    = useState(false);
  const [gpuError, setGpuError] = useState('');
  const [running,  setRunning]  = useState(false);
  const [fps,      setFps]      = useState(0);
  const [stepCount,setStepCount]= useState(0);
  const [showChart,setShowChart]= useState(true);
  const [vizMode,  setVizMode]  = useState(0);   // 0=deficit, 1=vorticity, 2=Q-criterion

  // LBM params (UI state)
  const [solverType,      setSolverType]      = useState<SolverType>('d3q27-trt');
  const [domainIdx,       setDomainIdx]       = useState(0);
  const [windSpeedMs,     setWindSpeedMs]     = useState(10);
  const [windDir,         setWindDir]         = useState(270);
  const [ti,              setTi]              = useState(0.08);
  const [cs,              setCs]              = useState(0.17);
  const [wakeStrength,    setWakeStrength]    = useState(0.72);
  const [yawOffset,       setYawOffset]       = useState(0);
  const [stepsPerFrame,   setStepsPerFrame]   = useState(8);
  // Physics add-ons
  const [coriolisF,    setCoriolisF]    = useState(0);
  const [roughness,    setRoughness]    = useState(0.5);
  const [stabilityL,   setStabilityL]   = useState(0);
  // Yaw optimization state
  const [yawOpt,    setYawOpt]    = useState(false);  // enable auto-yaw
  const [showAep,   setShowAep]   = useState(false);
  const yawOptRef   = useRef(false);
  const prevFarmPwr = useRef(0);
  const yawSweepDir = useRef(1);

  // ERA5 / metocean data
  const [windRecords, setWindRecords] = useState<WindRecord[]>([]);

  // Direction sweep state
  type SweepState = {
    active: boolean; dirs: number[]; currentIdx: number;
    totalSteps: number; stepsDone: number;
    powerAccum: number; powerCount: number;
    results: SweepResult[];
  };
  const sweepRef       = useRef<SweepState | null>(null);
  const lastMetricsRef = useRef<TurbineMetrics[]>([]);
  const [sweepResults,   setSweepResults]   = useState<SweepResult[] | null>(null);
  const [sweepProgress,  setSweepProgress]  = useState(0);

  // Custom turbine layout (null = use default makeTurbines)
  const customTurbinesRef = useRef<Turbine[] | null>(null);

  // Metrics state
  const [metricsHistory, setMetricsHistory]  = useState<MetricsSample[]>([]);
  const [turbineLabels,  setTurbineLabels]   = useState<{label:string}[]>([]);
  const [turbineGeom,    setTurbineGeom]     = useState<Turbine[]>([]);

  const mouseRef = useRef({ down:false, button:0, lastX:0, lastY:0 });

  useEffect(() => { runningRef.current  = running;      }, [running]);
  useEffect(() => { stepsPFRef.current  = stepsPerFrame;}, [stepsPerFrame]);
  useEffect(() => { windDirRef.current  = windDir;      }, [windDir]);
  useEffect(() => { windSpdRef.current  = windSpeedMs;  }, [windSpeedMs]);
  useEffect(() => { yawOptRef.current   = yawOpt;       }, [yawOpt]);

  // ── Build/rebuild the simulation ──────────────────────────────────────────
  const startSim = useCallback(async (
    device:     GPUDevice,
    ctx:        GPUCanvasContext,
    sType:      SolverType,
    dIdx:       number,
    initParams: Partial<SolverParams>,
  ) => {
    const preset  = DOMAIN_PRESETS[dIdx];
    const { nx, ny, nz } = preset;
    const turbines = customTurbinesRef.current ?? makeTurbines(nx, ny, nz);
    const spBase: SolverParams = {
      nx, ny, nz, dx: 1, dt: 1,
      windSpeed:           windSpdRef.current  * PHYS_TO_LAT,
      windDirectionDeg:    windDirRef.current,
      turbulenceIntensity: 0.08,
      smagorinskyCs:       0.17,
      wakeStrength:        0.72,
      yawOffset:           0,
      ...initParams,
    };

    // Create solver
    let solver: AnyLbmSolver;
    if (sType === 'd3q27-trt') {
      const s = new LbmD3Q27Solver(device, spBase, turbines);
      await s.initialise();
      solver = s as unknown as AnyLbmSolver;
    } else {
      const s = new LbmD3Q19Solver(device, spBase, turbines);
      await s.initialise();
      solver = s as unknown as AnyLbmSolver;
    }
    solverRef.current = solver;

    // Warm-up
    for (let i = 0; i < 16; i++) {
      const enc = device.createCommandEncoder();
      solver.step(enc);
      device.queue.submit([enc.finish()]);
    }

    // Metrics pipeline
    const met = new SolverMetrics(device, turbines);
    await met.initialise(solver.macro, solver.turbineBuffer, solver.paramsBuffer);
    metricsRef.current = met;
    setTurbineLabels(turbines.map((_,i) => ({ label: `T${i+1}` })));
    setTurbineGeom(turbines);
    setMetricsHistory([]);
    frameRef.current       = 0;
    metricsStepRef.current = 0;
    particleFrame.current  = 0;

    // Renderer
    const r3d = new Renderer3D(device, ctx, solver.macro, solver.turbineBuffer, nx, ny, nz, turbines.length);
    await r3d.initialise();
    rend3DRef.current = r3d;

    // Particle system — helical tip vortex seeding + uniform inflow grid
    const psys = new ParticleSystem(device, solver.macro, nx, ny, nz, windSpdRef.current * PHYS_TO_LAT, turbines);
    await psys.initialise();
    particleRef.current = psys;
    r3d.setParticleBuffer(psys.trailBuffer);

    // Reset camera to new domain size
    const CAM_TARGET = [nx/2, ny/2, nz*0.45] as [number,number,number];
    r3d.camera.resetTo(CAM_TARGET, Math.PI*1.1, 0.4, Math.max(nx,ny)*1.9);

    setReady(true);
    setRunning(true);
    runningRef.current = true;
  }, []);

  // ── Initial setup + RAF loop ──────────────────────────────────────────────
  useEffect(() => {
    if (initDoneRef.current) return;
    initDoneRef.current = true;

    (async () => {
      if (!navigator.gpu) { setGpuError('WebGPU unavailable. Use Chrome 113+.'); return; }
      const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
      if (!adapter) { setGpuError('No WebGPU adapter found.'); return; }
      const device = await adapter.requestDevice();
      device.lost.then(i => setGpuError(`GPU device lost: ${i.message}`));
      deviceRef.current = device;

      const canvas = canvasRef.current!;
      canvas.width  = (canvas.clientWidth  || window.innerWidth)  * window.devicePixelRatio;
      canvas.height = (canvas.clientHeight || window.innerHeight) * window.devicePixelRatio;
      const ctx = canvas.getContext('webgpu') as GPUCanvasContext;
      ctx.configure({ device, format: navigator.gpu.getPreferredCanvasFormat(), alphaMode:'opaque' });
      ctxRef.current = ctx;

      await startSim(device, ctx, 'd3q27-trt', 0, {});

      let lastFpsTime = performance.now(); let fpsFrames = 0;
      const HIST_MAX = 500;

      // Yaw optimization state (gradient ascent, one turbine at a time)
      let yawOptStep    = 0;
      let yawOptTurbine = 0;
      let yawOptBasePwr = 0;
      const YAW_WAIT    = 200;   // LBM steps before reading power

      function loop() {
        rafRef.current = requestAnimationFrame(loop);
        const now = performance.now();
        fpsFrames++;

        // ── Apply pending canvas resize at a safe frame boundary ──────────
        // (Never resize mid-frame; that invalidates the WebGPU swap texture)
        const pr = pendingResizeRef.current;
        if (pr) {
          pendingResizeRef.current = null;
          const canvas = canvasRef.current!;
          if (canvas.width !== pr.w || canvas.height !== pr.h) {
            canvas.width  = pr.w;
            canvas.height = pr.h;
            ctxRef.current?.configure({
              device: deviceRef.current!,
              format: navigator.gpu.getPreferredCanvasFormat(),
              alphaMode: 'opaque',
            });
          }
        }

        // ── Throttled UI state updates (every 500 ms) ─────────────────────
        // Calling setState every RAF frame triggers constant React re-renders
        // which cause layout recalculations and can re-trigger ResizeObserver.
        if (now - lastFpsTime >= 500) {
          setFps(Math.round(fpsFrames * 1000 / (now - lastFpsTime)));
          setStepCount(frameRef.current);
          setStepsPerFrame(stepsPFRef.current);
          fpsFrames = 0; lastFpsTime = now;
        }

        // ── Adaptive SPF (ref-only, no setState) ─────────────────────────
        const dt = now - lastFrameMs.current;
        lastFrameMs.current = now;
        if (dt > 22 && stepsPFRef.current > 1) {
          stepsPFRef.current = Math.max(1, stepsPFRef.current - 1);
        } else if (dt < 14 && stepsPFRef.current < 32) {
          stepsPFRef.current = Math.min(32, stepsPFRef.current + 1);
        }

        const solver = solverRef.current;
        const r3d    = rend3DRef.current;
        const met    = metricsRef.current;
        const psys   = particleRef.current;
        if (!solver || !r3d) return;

        const enc = deviceRef.current!.createCommandEncoder();

        if (runningRef.current) {
          const spf = stepsPFRef.current;
          for (let s = 0; s < spf; s++) solver.step(enc);
          frameRef.current += spf;

          // Dispatch metrics every N steps
          metricsStepRef.current += spf;
          if (met && metricsStepRef.current >= METRICS_EVERY) {
            metricsStepRef.current = 0;
            met.dispatch(enc);
            const snap = frameRef.current;
            met.read().then(res => {
              if (!res) return;
              lastMetricsRef.current = res;
              setMetricsHistory(h => {
                const next = [...h, { step: snap, metrics: res }];
                return next.length > HIST_MAX ? next.slice(next.length - HIST_MAX) : next;
              });
              // Accumulate power for direction sweep
              const sw = sweepRef.current;
              if (sw?.active) {
                sw.powerAccum += res.reduce((s, m) => s + m.power, 0);
                sw.powerCount++;
              }
              // ── Simple gradient-ascent yaw optimization ──────────
              if (yawOptRef.current && res.length > 0) {
                const farmPwr = res.reduce((s, m) => s + m.power, 0);
                yawOptStep++;
                if (yawOptStep === 1) {
                  yawOptBasePwr = farmPwr;
                } else if (yawOptStep >= 3) {
                  // Accept yaw change only if power improved > 1%
                  if (farmPwr < yawOptBasePwr * 0.99) {
                    // Revert and try other direction
                    yawSweepDir.current *= -1;
                    solver.updateParams({ yawOffset: solver.params.yawOffset + yawSweepDir.current * 2 });
                  } else {
                    yawOptBasePwr = farmPwr;
                    solver.updateParams({ yawOffset: solver.params.yawOffset + yawSweepDir.current });
                  }
                  yawOptTurbine = (yawOptTurbine + 1) % Math.max(res.length, 1);
                  yawOptStep = 0;
                }
              }
            });
          }

          // ── Direction sweep state machine ─────────────────────────────────
          const sw = sweepRef.current;
          if (sw?.active) {
            sw.stepsDone += spf;
            if (sw.stepsDone >= sw.totalSteps) {
              const avgPower = sw.powerCount > 0 ? sw.powerAccum / sw.powerCount : 0;
              sw.results.push({ dir: sw.dirs[sw.currentIdx], power: avgPower });
              sw.currentIdx++;
              sw.stepsDone  = 0;
              sw.powerAccum = 0;
              sw.powerCount = 0;
              const progress = sw.currentIdx / sw.dirs.length;
              setSweepProgress(progress);
              if (sw.currentIdx >= sw.dirs.length) {
                sw.active = false;
                setSweepResults([...sw.results]);
                solver.updateParams({ windDirectionDeg: windDirRef.current });
                sweepRef.current = null;
              } else {
                solver.updateParams({ windDirectionDeg: sw.dirs[sw.currentIdx] });
              }
            }
          }

          // Particle advection every PARTICLE_EVERY render frames
          if (psys) {
            particleFrame.current++;
            if (particleFrame.current >= PARTICLE_EVERY) {
              particleFrame.current = 0;
              psys.dispatch(enc);
            }
          }
        }

        r3d.render(enc, frameRef.current*0.016, windDirRef.current, windSpdRef.current*PHYS_TO_LAT, vizModeRef.current);
        deviceRef.current!.queue.submit([enc.finish()]);
        // (setStepCount is throttled above in the 500ms FPS timer block)
      }
      loop();
    })().catch(e => setGpuError(String(e)));

    return () => cancelAnimationFrame(rafRef.current);
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  // ── Restart handler ───────────────────────────────────────────────────────
  const handleRestart = useCallback(async () => {
    if (!deviceRef.current || !ctxRef.current) return;
    cancelAnimationFrame(rafRef.current);
    setReady(false); setRunning(false); runningRef.current = false;
    solverRef.current  = null; rend3DRef.current  = null;
    metricsRef.current = null; particleRef.current = null;

    const currentParams: Partial<SolverParams> = {
      windSpeed:           windSpeedMs * PHYS_TO_LAT,
      windDirectionDeg:    windDir,
      turbulenceIntensity: ti,
      smagorinskyCs:       cs,
      wakeStrength,
      yawOffset,
      coriolisF,
      roughness,
      stabilityL,
    };
    await startSim(deviceRef.current, ctxRef.current, solverType, domainIdx, currentParams);

    // Re-start RAF loop
    let lastFpsTime2 = performance.now(); let fpsFrames2 = 0;
    function loop2() {
      rafRef.current = requestAnimationFrame(loop2);
      const now2 = performance.now(); fpsFrames2++;

      // Apply pending canvas resize at frame boundary
      const pr2 = pendingResizeRef.current;
      if (pr2) {
        pendingResizeRef.current = null;
        const cv2 = canvasRef.current!;
        if (cv2.width !== pr2.w || cv2.height !== pr2.h) {
          cv2.width  = pr2.w;
          cv2.height = pr2.h;
          ctxRef.current?.configure({
            device: deviceRef.current!,
            format: navigator.gpu.getPreferredCanvasFormat(),
            alphaMode: 'opaque',
          });
        }
      }

      // Throttled UI state updates
      if (now2 - lastFpsTime2 >= 500) {
        setFps(Math.round(fpsFrames2*1000/(now2-lastFpsTime2)));
        setStepCount(frameRef.current);
        setStepsPerFrame(stepsPFRef.current);
        fpsFrames2=0; lastFpsTime2=now2;
      }

      const solver2 = solverRef.current; const r3d2 = rend3DRef.current;
      const met2 = metricsRef.current;   const psys2 = particleRef.current;
      if (!solver2 || !r3d2) return;
      const enc2 = deviceRef.current!.createCommandEncoder();
      if (runningRef.current) {
        const spf2 = stepsPFRef.current;
        for (let s=0;s<spf2;s++) solver2.step(enc2);
        frameRef.current += spf2;
        metricsStepRef.current += spf2;
        if (met2 && metricsStepRef.current >= METRICS_EVERY) {
          metricsStepRef.current = 0; met2.dispatch(enc2);
          const snap2 = frameRef.current;
          met2.read().then(res2 => {
            if (!res2) return;
            lastMetricsRef.current = res2;
            setMetricsHistory(h => { const n=[...h,{step:snap2,metrics:res2}]; return n.length>500?n.slice(n.length-500):n; });
            const sw2 = sweepRef.current;
            if (sw2?.active) {
              sw2.powerAccum += res2.reduce((s, m) => s + m.power, 0);
              sw2.powerCount++;
            }
          });
        }
        // ── Direction sweep (loop2) ──────────────────────────────────────────
        const sw2 = sweepRef.current;
        if (sw2?.active) {
          sw2.stepsDone += spf2;
          if (sw2.stepsDone >= sw2.totalSteps) {
            const avgPower = sw2.powerCount > 0 ? sw2.powerAccum / sw2.powerCount : 0;
            sw2.results.push({ dir: sw2.dirs[sw2.currentIdx], power: avgPower });
            sw2.currentIdx++;
            sw2.stepsDone  = 0;
            sw2.powerAccum = 0;
            sw2.powerCount = 0;
            setSweepProgress(sw2.currentIdx / sw2.dirs.length);
            if (sw2.currentIdx >= sw2.dirs.length) {
              sw2.active = false;
              setSweepResults([...sw2.results]);
              solver2.updateParams({ windDirectionDeg: windDirRef.current });
              sweepRef.current = null;
            } else {
              solver2.updateParams({ windDirectionDeg: sw2.dirs[sw2.currentIdx] });
            }
          }
        }
        if (psys2) {
          particleFrame.current++;
          if (particleFrame.current >= PARTICLE_EVERY) { particleFrame.current=0; psys2.dispatch(enc2); }
        }
      }
      r3d2.render(enc2,frameRef.current*0.016,windDirRef.current,windSpdRef.current*PHYS_TO_LAT,vizModeRef.current);
      deviceRef.current!.queue.submit([enc2.finish()]);
      // (setStepCount throttled above in 500ms block)
    }
    loop2();
  }, [solverType, domainIdx, windSpeedMs, windDir, ti, cs, wakeStrength, yawOffset,
      coriolisF, roughness, stabilityL, startSim]);

  const vizModeRef = useRef(vizMode);
  useEffect(() => { vizModeRef.current = vizMode; }, [vizMode]);

  // ── Direction sweep start callback ────────────────────────────────────────
  const startSweep = useCallback((nDirs: number, stepsPerDir: number) => {
    if (!solverRef.current) return;
    const dirs = Array.from({ length: nDirs }, (_, i) => Math.round(i * 360 / nDirs));
    setSweepResults(null);
    setSweepProgress(0);
    sweepRef.current = {
      active: true, dirs, currentIdx: 0,
      totalSteps: stepsPerDir, stepsDone: 0,
      powerAccum: 0, powerCount: 0, results: [],
    };
    solverRef.current.updateParams({ windDirectionDeg: dirs[0] });
  }, []);

  // ── Canvas resize observer ─────────────────────────────────────────────────
  // IMPORTANT: never mutate canvas.width/height here — it fires mid-frame and
  // invalidates the WebGPU swap-chain texture causing black flashes.
  // Instead, store the desired size in pendingResizeRef; the RAF loop applies
  // it at a safe frame boundary before any GPU work.
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ro = new ResizeObserver(() => {
      const dpr = window.devicePixelRatio || 1;
      const w   = Math.round(canvas.clientWidth  * dpr);
      const h   = Math.round(canvas.clientHeight * dpr);
      if (w > 0 && h > 0) pendingResizeRef.current = { w, h };
    });
    ro.observe(canvas);
    return () => ro.disconnect();
  }, []);
  // ── Reactive param updates ────────────────────────────────────────────────
  const upd = useCallback((p:Partial<SolverParams>)=>solverRef.current?.updateParams(p), []);
  useEffect(()=>{ upd({windSpeed:windSpeedMs*PHYS_TO_LAT}); }, [windSpeedMs, upd]);
  useEffect(()=>{ upd({windDirectionDeg:windDir});           }, [windDir, upd]);
  useEffect(()=>{ upd({turbulenceIntensity:ti});              }, [ti, upd]);
  useEffect(()=>{ upd({smagorinskyCs:cs});                    }, [cs, upd]);
  useEffect(()=>{ upd({wakeStrength});                        }, [wakeStrength, upd]);
  useEffect(()=>{ upd({yawOffset});                           }, [yawOffset, upd]);
  useEffect(()=>{ upd({coriolisF});                           }, [coriolisF, upd]);
  useEffect(()=>{ upd({roughness});                           }, [roughness, upd]);
  useEffect(()=>{ upd({stabilityL});                          }, [stabilityL, upd]);

  // ── Mouse handlers ────────────────────────────────────────────────────────
  const onMouseDown  = useCallback((e:React.MouseEvent)=>{
    e.preventDefault(); mouseRef.current={down:true,button:e.button,lastX:e.clientX,lastY:e.clientY};
  },[]);
  const onMouseMove  = useCallback((e:React.MouseEvent)=>{
    const m=mouseRef.current; if(!m.down||!rend3DRef.current) return;
    const dx=e.clientX-m.lastX; const dy=e.clientY-m.lastY;
    m.lastX=e.clientX; m.lastY=e.clientY;
    const cam=rend3DRef.current.camera;
    if(m.button===0) cam.handleMouseDelta(dx,dy);
    else if(m.button===2){ const sc=cam.radius*0.0015;
      for(let k=0;k<3;k++) cam.target[k]-=sc*(dx*cam.right[k]-dy*cam.up[k]);
      cam._recompute(); }
  },[]);
  const onMouseUp    = useCallback(()=>{ mouseRef.current.down=false; },[]);
  const onWheel      = useCallback((e:React.WheelEvent)=>{ rend3DRef.current?.camera.handleWheel(e.deltaY); },[]);
  const onContextMenu= useCallback((e:React.MouseEvent)=>e.preventDefault(),[]);
  const resetCamera  = useCallback(()=>{
    const preset=DOMAIN_PRESETS[domainIdx];
    rend3DRef.current?.camera.resetTo(
      [preset.nx/2,preset.ny/2,preset.nz*0.45],Math.PI*1.1,0.4,Math.max(preset.nx,preset.ny)*1.9);
  },[domainIdx]);

  const preset = DOMAIN_PRESETS[domainIdx];

  return (
    <div className="relative w-screen bg-[#020917] overflow-hidden select-none flex flex-col"
         style={{height:'100dvh'}}>

      {/* 3D canvas — fills remaining height above chart */}
      <div className="relative flex-1 min-h-0">
        <canvas ref={canvasRef}
          className="absolute inset-0 w-full h-full cursor-grab active:cursor-grabbing"
          onMouseDown={onMouseDown} onMouseMove={onMouseMove}
          onMouseUp={onMouseUp} onMouseLeave={onMouseUp}
          onWheel={onWheel} onContextMenu={onContextMenu}
        />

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
              <p className="text-cyan-300 text-sm">Initialising {solverType.toUpperCase()} solver…</p>
            </div>
          </div>
        )}

        {/* LBM Config panel (top-left, replaces old sliders for physics) */}
        <LbmConfig
          params={{ windSpeed: windSpeedMs*PHYS_TO_LAT, windDirectionDeg: windDir,
                    turbulenceIntensity: ti, smagorinskyCs: cs,
                    wakeStrength, yawOffset, coriolisF, roughness, stabilityL }}
          solverType={solverType}
          stepsPerFrame={stepsPerFrame}
          domainPresetIdx={domainIdx}
          onParamChange={(key, value) => {
            if      (key === 'windSpeed')            setWindSpeedMs(value / PHYS_TO_LAT);
            else if (key === 'windDirectionDeg')     setWindDir(value);
            else if (key === 'turbulenceIntensity')  setTi(value);
            else if (key === 'smagorinskyCs')        setCs(value);
            else if (key === 'wakeStrength')         setWakeStrength(value);
            else if (key === 'yawOffset')            setYawOffset(value);
            else if (key === 'coriolisF')            setCoriolisF(value);
            else if (key === 'roughness')            setRoughness(value);
            else if (key === 'stabilityL')           setStabilityL(value);
          }}
          onSolverChange={t => { setSolverType(t); }}
          onStepsChange={n => setStepsPerFrame(n)}
          onDomainChange={i => setDomainIdx(i)}
          onRestart={handleRestart}
        />

        {/* Legacy quick controls (right side) */}
        <aside className="absolute right-4 top-4 bottom-4 w-52 flex flex-col gap-2 z-10 pointer-events-auto">
          <div className="bg-black/65 backdrop-blur rounded-xl p-3 border border-white/10">
            <h1 className="text-white font-bold text-sm">WebGPU LES Lab</h1>
            <p className="text-slate-500 text-[11px] mt-0.5">{solverType === 'd3q27-trt' ? 'D3Q27 TRT' : 'D3Q19 BGK'} · Smagorinsky · AD</p>
            <div className="flex flex-wrap gap-1 mt-2 text-[11px] font-mono">
              <span className="text-slate-500">{preset.nx}×{preset.ny}×{preset.nz}</span>
              <span className="text-slate-400">{fps} fps</span>
              <span className="text-cyan-500">t={stepCount}</span>
            </div>
          </div>

          <button onClick={()=>setRunning(r=>!r)} disabled={!ready}
            className={`py-2 rounded-xl text-sm font-semibold border transition-colors ${
              running ? 'bg-amber-500/20 border-amber-500/50 text-amber-300 hover:bg-amber-500/30'
                      : 'bg-cyan-500/20  border-cyan-500/50  text-cyan-300  hover:bg-cyan-500/30'
            } disabled:opacity-40`}>
            {running ? '⏸ Pause' : '▶ Run'}
          </button>

          <div className="flex-1 overflow-y-auto space-y-2">
            <Section title="Wind">
              <Slider label="Speed" value={windSpeedMs} min={4} max={20} step={0.5} unit=" m/s" digits={1} onChange={setWindSpeedMs} />
              <Slider label="Dir" value={windDir} min={0} max={359} step={1} unit="°" digits={0} onChange={setWindDir} />
              <Slider label="TI" value={ti} min={0.01} max={0.25} step={0.01} digits={2} onChange={setTi} />
            </Section>
            <Section title="Farm">
              <Slider label="Wake str" value={wakeStrength} min={0.1} max={1.5} step={0.05} digits={2} onChange={setWakeStrength} />
              <Slider label="Cs" value={cs} min={0.05} max={0.28} step={0.01} digits={3} onChange={setCs} />
              <Slider label="Yaw off" value={yawOffset} min={-30} max={30} step={1} unit="°" digits={0} onChange={setYawOffset} />
            </Section>
            <Section title="Camera">
              <p className="text-[11px] text-slate-400 mb-2">Left-drag: orbit · Right-drag: pan · Scroll: zoom</p>
              <button onClick={resetCamera}
                className="w-full py-1.5 text-[11px] rounded-lg border bg-white/5 border-white/10 text-slate-300 hover:bg-white/15">
                ↺ Reset camera
              </button>
            </Section>
            <Section title="Performance">
              <Slider label="Steps/frame" value={stepsPerFrame} min={1} max={32} step={1} digits={0} onChange={setStepsPerFrame} />
              <p className="text-[10px] text-slate-500 mt-1">Auto-tunes to maintain 50 fps</p>
            </Section>
            <Section title="Yaw Optimization">
              <button
                onClick={() => setYawOpt(v => !v)}
                className={`w-full py-1 rounded text-[11px] border transition-colors ${
                  yawOpt ? 'bg-green-500/20 border-green-500/50 text-green-300'
                         : 'bg-white/5 border-white/10 text-slate-400 hover:bg-white/10'
                }`}>
                {yawOpt ? '🟢 Auto-yaw ON' : '⚙ Enable auto-yaw'}
              </button>
              <p className="text-[10px] text-slate-500 mt-1">Gradient ascent on farm power</p>
            </Section>
            {ready && (
              <AblProfile
                windSpeedMs={windSpeedMs}
                hubHeightM={80}
                roughnessM={roughness * 0.5}   // approx: 1 cell ≈ 0.5 m roughness
                stabilityL={stabilityL * 0.5}
                maxZ={150}
              />
            )}
            <div className="bg-black/50 backdrop-blur rounded-xl p-3 border border-white/10">
              <p className="text-[10px] text-slate-500 mb-1 uppercase tracking-wider">Visualisation</p>
              <div className="flex gap-1 mb-2">
                {[['Deficit','#e60d0d'],['Vorticity','#a78bfa'],['Q-crit','#fbbf24']].map(([label, color], idx) => (
                  <button key={idx} onClick={() => setVizMode(idx)}
                    className={`flex-1 py-0.5 rounded text-[10px] border transition-colors ${
                      vizMode === idx ? 'bg-white/15 border-white/30 text-white' : 'bg-white/5 border-white/10 text-slate-400'
                    }`}
                    style={vizMode===idx?{borderColor:color}:{}}>
                    {label}
                  </button>
                ))}
              </div>
              <div className="h-2 rounded w-full mb-1" style={{
                background: vizMode===0 ? 'linear-gradient(to right,#0d26f2,#00d9e5,#ffe60d,#e60d0d)'
                          : vizMode===1 ? 'linear-gradient(to right,#000,#5b21b6,#e879f9,#fff)'
                                        : 'linear-gradient(to right,#000,#ca8a04,#fbbf24,#fff)',
              }} />
              <div className="flex justify-between text-[10px] text-slate-500">
                <span>{vizMode===0?'0%':vizMode===1?'0':'Q<0'}</span>
                <span>{vizMode===0?'50%+':vizMode===1?'high':'Q>0'}</span>
              </div>
              <button onClick={()=>setShowChart(v=>!v)}
                className="mt-2 w-full py-1 text-[11px] rounded border border-white/10 bg-white/5 text-slate-400 hover:bg-white/10">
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
                <p>D3Q27 TRT  ·  Λ=3/16 (magic nr)</p>
                <p>ω+: Smagorinsky SGS  ·  ω-: bulk</p>
                <p>27 velocities → fully isotropic</p>
              </>
            ) : (
              <>
                <p>D3Q19 BGK  ·  single relaxation</p>
                <p>SGS: Smagorinsky  Cs={cs.toFixed(2)}</p>
              </>
            )}
            <p className="mt-0.5 text-slate-500">BC: inflow/periodic-Y/BB/free-slip-top</p>
            {stabilityL !== 0 && (
              <p className="text-yellow-400 mt-0.5">ABL: {stabilityL > 0 ? 'stable' : 'unstable'} (L={stabilityL})</p>
            )}
            {coriolisF !== 0 && (
              <p className="text-purple-400">Coriolis: f={(coriolisF*1e4).toFixed(1)}×10⁻⁴</p>
            )}
          </div>

          {/* Tool buttons */}
          <div className="flex flex-wrap gap-1.5">
            {ready && (
              <AepPanel history={metricsHistory} turbines={turbineLabels}
                windSpeedMs={windSpeedMs} windRecords={windRecords} />
            )}
            {ready && turbineGeom.length > 0 && (
              <WakeComparisonPanel
                turbines={turbineGeom} nx={preset.nx} ny={preset.ny}
                windSpeedMs={windSpeedMs} windDirDeg={windDir} history={metricsHistory}
              />
            )}
            {ready && (
              <ReportExporter
                canvasRef={canvasRef} history={metricsHistory} turbines={turbineLabels}
                windSpeedMs={windSpeedMs} windDirDeg={windDir} solverType={solverType}
                domainLabel={preset.label} roughness={roughness} stabilityL={stabilityL}
                coriolisF={coriolisF} stepCount={stepCount} fps={fps}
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
                nx={preset.nx} ny={preset.ny} nz={preset.nz}
                initialTurbines={turbineGeom}
                onApplyLayout={newTurbines => {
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
