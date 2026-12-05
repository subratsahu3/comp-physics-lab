import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Crosshair,
  Download,
  Eraser,
  FileJson,
  Image as ImageIcon,
  Paintbrush,
  Pause,
  Play,
  RotateCcw,
} from 'lucide-react';
import {
  DEFAULT_FLUID_PARAMS,
  FftSpectrumResult,
  FluidBoundaryMode,
  FluidParams,
  FluidSimulation,
  FluidVizMode,
  ObstaclePreset,
  ProbeSample,
  createFluidSimulation,
  paintObstacleCircle,
  setFluidProbe,
  stepFluidSimulation,
} from '../physics/fluid';
import { MiniChart } from '../components/MiniChart';
import {
  exportCanvasPNG,
  exportTelemetryCSV,
  exportTelemetryJSON,
  syncCanvasDPR,
} from '../utils/exportUtils';
import { NotebookSnapshotDraft } from '../utils/notebook';

interface FluidDynamicsModuleProps {
  onRegisterSnapshot?: (provider: () => NotebookSnapshotDraft) => void;
}

type ToolMode = 'probe' | 'draw' | 'erase';

const RE_PRESETS: { label: string; re: number }[] = [
  { label: 'Creeping (12)', re: 12 },
  { label: 'Steady Sep (32)', re: 32 },
  { label: 'Kármán (140)', re: 140 },
  { label: 'Unsteady (260)', re: 260 },
];

function colormapVorticity(v: number): [number, number, number] {
  const t = Math.max(-1, Math.min(1, v * 12));
  if (t >= 0) {
    return [
      Math.round(14 + 240 * Math.pow(t, 0.75)),
      Math.round(20 + 130 * t * (1 - t * 0.4)),
      Math.round(45 - 30 * t),
    ];
  }
  const n = -t;
  return [
    Math.round(14 + 35 * n * (1 - n)),
    Math.round(20 + 170 * n),
    Math.round(45 + 210 * Math.pow(n, 0.75)),
  ];
}

function colormapVelocity(speed: number, maxRef: number): [number, number, number] {
  const t = Math.max(0, Math.min(1, speed / Math.max(maxRef, 0.05)));
  const r = Math.round(12 + 240 * Math.pow(t, 1.5));
  const g = Math.round(22 + 210 * Math.sin(t * Math.PI * 0.88));
  const b = Math.round(58 + 195 * Math.sin(t * Math.PI * 0.55));
  return [r, g, b];
}

function colormapPressure(rho: number): [number, number, number] {
  const t = Math.max(-1, Math.min(1, (rho - 1.0) * 35));
  if (t >= 0) {
    return [Math.round(16 + 225 * t), Math.round(30 + 185 * t), Math.round(60 - 20 * t)];
  }
  const n = -t;
  return [Math.round(16 + 20 * n), Math.round(30 + 110 * n), Math.round(60 + 195 * n)];
}

export const FluidDynamicsModule: React.FC<FluidDynamicsModuleProps> = ({
  onRegisterSnapshot,
}) => {
  const [params, setParams] = useState<FluidParams>(DEFAULT_FLUID_PARAMS);
  const [vizMode, setVizMode] = useState<FluidVizMode>('vorticity');
  const [showStreamlines, setShowStreamlines] = useState(true);
  const [running, setRunning] = useState(true);
  const [toolMode, setToolMode] = useState<ToolMode>('probe');

  const simRef = useRef<FluidSimulation>(
    createFluidSimulation(DEFAULT_FLUID_PARAMS, 160, 80),
  );
  const paramsRef = useRef<FluidParams>(params);
  paramsRef.current = params;
  const vizModeRef = useRef<FluidVizMode>(vizMode);
  vizModeRef.current = vizMode;
  const showStreamlinesRef = useRef<boolean>(showStreamlines);
  showStreamlinesRef.current = showStreamlines;

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const frameBoxRef = useRef<HTMLDivElement | null>(null);
  const offscreenRef = useRef<HTMLCanvasElement | null>(null);
  const imgDataRef = useRef<ImageData | null>(null);
  const pointerDragRef = useRef(false);

  const [metrics, setMetrics] = useState<{
    stepCount: number;
    effectiveRe: number;
    tau: number;
    dragProxy: number;
    liftProxy: number;
    strouhalFreq: number;
    totalMass: number;
    probeX: number;
    probeY: number;
    probeUx: number;
    probeUy: number;
    probeSpeed: number;
    probeHistory: ProbeSample[];
    wakeSpectrum: FftSpectrumResult;
    telemetry: FluidSimulation['telemetry'];
  }>({
    stepCount: 0,
    effectiveRe: simRef.current.effectiveRe,
    tau: simRef.current.tau,
    dragProxy: 0,
    liftProxy: 0,
    strouhalFreq: 0,
    totalMass: simRef.current.totalMass,
    probeX: simRef.current.probeX,
    probeY: simRef.current.probeY,
    probeUx: simRef.current.probeUx,
    probeUy: simRef.current.probeUy,
    probeSpeed: simRef.current.probeSpeed,
    probeHistory: [],
    wakeSpectrum: simRef.current.wakeSpectrum,
    telemetry: simRef.current.telemetry,
  });

  useEffect(() => {
    if (!onRegisterSnapshot) return;
    onRegisterSnapshot(() => {
      const s = simRef.current;
      const p = paramsRef.current;
      return {
        module: 'fluid',
        title: `2D CFD (${p.boundaryMode} / ${p.obstacle}, Re=${s.effectiveRe.toFixed(0)})`,
        subtitle: `u0=${p.inflowU.toFixed(3)}, tau=${s.tau.toFixed(3)}, step=${s.stepCount}`,
        parameters: {
          boundaryMode: p.boundaryMode,
          obstacle: p.obstacle,
          targetRe: p.reynolds,
          inflowU: p.inflowU,
          aoaDeg: p.aoaDeg,
        },
        metrics: {
          effectiveRe: s.effectiveRe,
          tau: s.tau,
          dragProxy: s.dragProxy,
          liftProxy: s.liftProxy,
          strouhalSt: s.strouhalFreq,
          fftPeakFreq: s.wakeSpectrum.dominantFreq,
          probeUx: s.probeUx,
          probeUy: s.probeUy,
          totalMass: s.totalMass,
        },
      };
    });
  }, [onRegisterSnapshot]);

  const syncMetricsFromSim = useCallback(() => {
    const s = simRef.current;
    setMetrics({
      stepCount: s.stepCount,
      effectiveRe: s.effectiveRe,
      tau: s.tau,
      dragProxy: s.dragProxy,
      liftProxy: s.liftProxy,
      strouhalFreq: s.strouhalFreq,
      totalMass: s.totalMass,
      probeX: s.probeX,
      probeY: s.probeY,
      probeUx: s.probeUx,
      probeUy: s.probeUy,
      probeSpeed: s.probeSpeed,
      probeHistory: s.probeHistory.slice(),
      wakeSpectrum: s.wakeSpectrum,
      telemetry: s.telemetry.slice(),
    });
  }, []);

  const resetSim = useCallback(
    (nextParams?: FluidParams, clearCustom = false) => {
      const p = nextParams ?? paramsRef.current;
      const prevMask =
        p.obstacle === 'custom' && !clearCustom
          ? simRef.current.solid
          : undefined;
      simRef.current = createFluidSimulation(p, 160, 80, prevMask);
      syncMetricsFromSim();
    },
    [syncMetricsFromSim],
  );

  const switchObstacle = (obstacle: ObstaclePreset) => {
    const next = { ...params, obstacle };
    setParams(next);
    if (obstacle === 'custom') {
      simRef.current = createFluidSimulation(next, 160, 80, simRef.current.solid);
      syncMetricsFromSim();
    } else {
      resetSim(next);
    }
  };

  const switchBoundaryMode = (boundaryMode: FluidBoundaryMode) => {
    let nextObstacle = params.obstacle;
    if (boundaryMode === 'cavity') {
      nextObstacle = 'none';
    } else if (params.obstacle === 'none') {
      nextObstacle = 'cylinder';
    }
    const next: FluidParams = {
      ...params,
      boundaryMode,
      obstacle: nextObstacle,
    };
    setParams(next);
    resetSim(next);
  };

  const renderFluid = useCallback(
    (sim: FluidSimulation, mode: FluidVizMode, overlayStreamlines: boolean) => {
      const canvas = canvasRef.current;
      const box = frameBoxRef.current;
      if (!canvas || !box) return;

      const w = box.clientWidth || 800;
      const h = Math.round((w * sim.ny) / sim.nx);
      const ctx = syncCanvasDPR(canvas, w, h);
      if (!ctx) return;

      if (!offscreenRef.current) {
        offscreenRef.current = document.createElement('canvas');
        offscreenRef.current.width = sim.nx;
        offscreenRef.current.height = sim.ny;
      }
      const offCtx = offscreenRef.current.getContext('2d');
      if (!offCtx) return;

      if (
        !imgDataRef.current ||
        imgDataRef.current.width !== sim.nx ||
        imgDataRef.current.height !== sim.ny
      ) {
        imgDataRef.current = offCtx.createImageData(sim.nx, sim.ny);
      }
      const img = imgDataRef.current;
      const data = img.data;
      const maxRef = Math.max(0.06, paramsRef.current.inflowU * 1.7);

      for (let y = 0; y < sim.ny; y++) {
        for (let x = 0; x < sim.nx; x++) {
          const idx = y * sim.nx + x;
          const pIdx = idx * 4;
          if (sim.solid[idx]) {
            data[pIdx] = 203;
            data[pIdx + 1] = 213;
            data[pIdx + 2] = 225;
            data[pIdx + 3] = 255;
            continue;
          }

          let rgb: [number, number, number];
          if (mode === 'vorticity') {
            rgb = colormapVorticity(sim.curl[idx]);
          } else if (mode === 'pressure') {
            rgb = colormapPressure(sim.rho[idx]);
          } else {
            const speed = Math.hypot(sim.ux[idx], sim.uy[idx]);
            rgb = colormapVelocity(speed, maxRef);
          }
          data[pIdx] = rgb[0];
          data[pIdx + 1] = rgb[1];
          data[pIdx + 2] = rgb[2];
          data[pIdx + 3] = 255;
        }
      }

      offCtx.putImageData(img, 0, 0);
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(offscreenRef.current, 0, 0, w, h);

      const sx = w / sim.nx;
      const sy = h / sim.ny;

      // Streamline / tracer particle overlay
      if (overlayStreamlines || mode === 'streamlines') {
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.55)';
        ctx.fillStyle = 'rgba(255, 255, 255, 0.85)';
        ctx.lineWidth = 1.1;
        for (let i = 0; i < sim.particles.length; i++) {
          const p = sim.particles[i];
          const xi = Math.max(0, Math.min(sim.nx - 1, Math.floor(p.x)));
          const yi = Math.max(0, Math.min(sim.ny - 1, Math.floor(p.y)));
          const idx = yi * sim.nx + xi;
          const vx = sim.ux[idx] * 45 * sx;
          const vy = sim.uy[idx] * 45 * sy;
          ctx.beginPath();
          ctx.moveTo(p.x * sx, p.y * sy);
          ctx.lineTo(p.x * sx - vx, p.y * sy - vy);
          ctx.stroke();

          ctx.beginPath();
          ctx.arc(p.x * sx, p.y * sy, 1.4, 0, Math.PI * 2);
          ctx.fill();
        }
      }

      // Moving lid indicator in Cavity mode
      if (paramsRef.current.boundaryMode === 'cavity') {
        ctx.fillStyle = '#22d3ee';
        ctx.fillRect(0, 0, w, 3);
      }

      // Interactive Pitot / Anemometer Probe crosshair
      const px = sim.probeX * sx;
      const py = sim.probeY * sy;
      ctx.save();
      ctx.strokeStyle = '#f59e0b';
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.arc(px, py, 7, 0, Math.PI * 2);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(px - 11, py);
      ctx.lineTo(px + 11, py);
      ctx.moveTo(px, py - 11);
      ctx.lineTo(px, py + 11);
      ctx.stroke();

      ctx.fillStyle = '#f59e0b';
      ctx.beginPath();
      ctx.arc(px, py, 2.4, 0, Math.PI * 2);
      ctx.fill();

      const label = `Pitot (${sim.probeUx.toFixed(3)}, ${sim.probeUy.toFixed(3)})`;
      ctx.font = '600 10px ui-monospace, monospace';
      const textW = ctx.measureText(label).width + 10;
      const boxX = Math.min(w - textW - 4, px + 10);
      const boxY = Math.max(16, py - 10);
      ctx.fillStyle = 'rgba(7, 11, 20, 0.82)';
      ctx.fillRect(boxX, boxY - 12, textW, 16);
      ctx.strokeStyle = 'rgba(245, 158, 11, 0.6)';
      ctx.lineWidth = 1;
      ctx.strokeRect(boxX, boxY - 12, textW, 16);
      ctx.fillStyle = '#fde68a';
      ctx.fillText(label, boxX + 5, boxY - 1);
      ctx.restore();
    },
    [],
  );

  useEffect(() => {
    let rafId = 0;
    let frame = 0;
    const loop = () => {
      if (running) {
        stepFluidSimulation(simRef.current, paramsRef.current, 6);
      }
      renderFluid(simRef.current, vizModeRef.current, showStreamlinesRef.current);

      frame += 1;
      if (frame % 4 === 0 || !running) {
        syncMetricsFromSim();
      }
      rafId = requestAnimationFrame(loop);
    };
    rafId = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(rafId);
  }, [running, renderFluid, syncMetricsFromSim]);

  const handleCanvasPointer = (e: React.PointerEvent<HTMLDivElement>) => {
    const box = frameBoxRef.current;
    if (!box) return;
    const rect = box.getBoundingClientRect();
    const sim = simRef.current;
    const gx = ((e.clientX - rect.left) / rect.width) * sim.nx;
    const gy = ((e.clientY - rect.top) / rect.height) * sim.ny;

    if (toolMode === 'probe' && !e.shiftKey) {
      setFluidProbe(sim, gx, gy);
      syncMetricsFromSim();
      return;
    }

    const isErasing = toolMode === 'erase' || e.shiftKey;
    paintObstacleCircle(sim, gx, gy, 3.2, isErasing);
    if (params.obstacle !== 'custom') {
      setParams((p) => ({ ...p, obstacle: 'custom' }));
    }
  };

  const forceSeries = useMemo(
    () => [
      {
        label: 'Drag F_D',
        color: '#22d3ee',
        data: metrics.telemetry.map((t) => ({ x: t.step, y: t.drag })),
      },
      {
        label: 'Lift F_L',
        color: '#f59e0b',
        data: metrics.telemetry.map((t) => ({ x: t.step, y: t.lift })),
      },
    ],
    [metrics.telemetry],
  );

  const probeTimeSeries = useMemo(
    () => [
      {
        label: 'Probe u_y(t)',
        color: '#f59e0b',
        data: metrics.probeHistory.map((h) => ({ x: h.step, y: h.uy })),
      },
      {
        label: 'Probe u_x(t)',
        color: '#22d3ee',
        data: metrics.probeHistory.map((h) => ({ x: h.step, y: h.ux })),
      },
    ],
    [metrics.probeHistory],
  );

  const fftSeries = useMemo(() => {
    const spec = metrics.wakeSpectrum;
    const pts: { x: number; y: number }[] = [];
    for (let i = 0; i < spec.strouhalBins.length; i++) {
      const st = spec.strouhalBins[i];
      if (st <= 0.85) {
        pts.push({ x: st, y: spec.magnitudes[i] });
      }
    }
    return [
      {
        label: `FFT |U_y(St)| (Peak St=${spec.strouhal > 0 ? spec.strouhal.toFixed(3) : '—'})`,
        color: '#a78bfa',
        data: pts,
      },
    ];
  }, [metrics.wakeSpectrum]);

  const machNumber = (params.inflowU * Math.sqrt(3)).toFixed(3);

  return (
    <div className="module-grid">
      <aside className="panel control-stack">
        <div className="panel-title">
          <span>D2Q9 Lattice Boltzmann CFD</span>
        </div>

        <div className="btn-row">
          <button
            type="button"
            className="btn btn-primary"
            onClick={() => setRunning((r) => !r)}
          >
            {running ? <Pause size={15} /> : <Play size={15} />}
            {running ? 'Pause' : 'Play'}
          </button>
          <button type="button" className="btn" onClick={() => resetSim()}>
            <RotateCcw size={15} />
            Reset Flow
          </button>
        </div>

        <div>
          <div className="slider-label" style={{ marginBottom: 6 }}>
            <span>Flow / Boundary Mode</span>
          </div>
          <div className="segmented">
            <button
              type="button"
              className={`seg-btn ${params.boundaryMode === 'channel' ? 'active' : ''}`}
              onClick={() => switchBoundaryMode('channel')}
            >
              Wind Tunnel
            </button>
            <button
              type="button"
              className={`seg-btn ${params.boundaryMode === 'poiseuille' ? 'active' : ''}`}
              onClick={() => switchBoundaryMode('poiseuille')}
            >
              Poiseuille
            </button>
            <button
              type="button"
              className={`seg-btn ${params.boundaryMode === 'cavity' ? 'active' : ''}`}
              onClick={() => switchBoundaryMode('cavity')}
            >
              Lid Cavity
            </button>
            <button
              type="button"
              className={`seg-btn ${params.boundaryMode === 'periodic' ? 'active' : ''}`}
              onClick={() => switchBoundaryMode('periodic')}
            >
              Periodic
            </button>
          </div>
        </div>

        <div>
          <div className="slider-label" style={{ marginBottom: 6 }}>
            <span>Obstacle Geometry</span>
          </div>
          <div className="segmented">
            <button
              type="button"
              className={`seg-btn ${params.obstacle === 'cylinder' ? 'active' : ''}`}
              onClick={() => switchObstacle('cylinder')}
            >
              Cylinder
            </button>
            <button
              type="button"
              className={`seg-btn ${params.obstacle === 'airfoil' ? 'active' : ''}`}
              onClick={() => switchObstacle('airfoil')}
            >
              NACA Airfoil
            </button>
            <button
              type="button"
              className={`seg-btn ${params.obstacle === 'dual_cylinders' ? 'active' : ''}`}
              onClick={() => switchObstacle('dual_cylinders')}
            >
              Dual Cyl
            </button>
            <button
              type="button"
              className={`seg-btn ${params.obstacle === 'none' ? 'active' : ''}`}
              onClick={() => switchObstacle('none')}
            >
              Empty
            </button>
          </div>
        </div>

        <div>
          <div className="slider-label" style={{ marginBottom: 6 }}>
            <span>Visualization Field</span>
          </div>
          <div className="segmented">
            <button
              type="button"
              className={`seg-btn ${vizMode === 'vorticity' ? 'active' : ''}`}
              onClick={() => setVizMode('vorticity')}
            >
              Vorticity ∇×u
            </button>
            <button
              type="button"
              className={`seg-btn ${vizMode === 'velocity' ? 'active' : ''}`}
              onClick={() => setVizMode('velocity')}
            >
              Speed |u|
            </button>
            <button
              type="button"
              className={`seg-btn ${vizMode === 'pressure' ? 'active' : ''}`}
              onClick={() => setVizMode('pressure')}
            >
              Pressure δρ
            </button>
          </div>
        </div>

        <label className="toggle-row">
          <span>Streamline Tracer Overlay</span>
          <input
            type="checkbox"
            checked={showStreamlines}
            onChange={(e) => setShowStreamlines(e.target.checked)}
          />
        </label>

        <div className="divider" />

        <div>
          <div className="slider-label" style={{ marginBottom: 6 }}>
            <span>Reynolds Regime Presets</span>
          </div>
          <div className="btn-row">
            {RE_PRESETS.map((preset) => (
              <button
                key={preset.re}
                type="button"
                className={`btn btn-sm ${Math.round(params.reynolds) === preset.re ? 'btn-primary' : ''}`}
                onClick={() =>
                  setParams((p) => ({ ...p, reynolds: preset.re }))
                }
              >
                {preset.label}
              </button>
            ))}
          </div>
        </div>

        <div className="slider-field">
          <div className="slider-label">
            <span>Target Reynolds Re</span>
            <span className="slider-val">{params.reynolds.toFixed(0)}</span>
          </div>
          <input
            type="range"
            min={10}
            max={420}
            step={2}
            value={params.reynolds}
            onChange={(e) =>
              setParams((p) => ({ ...p, reynolds: Number(e.target.value) }))
            }
          />
        </div>

        <div className="slider-field">
          <div className="slider-label">
            <span>
              {params.boundaryMode === 'cavity'
                ? `Top Lid Speed u_lid (Ma = ${machNumber})`
                : `Inflow Velocity u₀ (Ma = ${machNumber})`}
            </span>
            <span className="slider-val">{params.inflowU.toFixed(3)}</span>
          </div>
          <input
            type="range"
            min={0.03}
            max={0.125}
            step={0.005}
            value={params.inflowU}
            onChange={(e) =>
              setParams((p) => ({ ...p, inflowU: Number(e.target.value) }))
            }
          />
        </div>

        {params.obstacle === 'airfoil' && (
          <div className="slider-field">
            <div className="slider-label">
              <span>Airfoil Angle of Attack</span>
              <span className="slider-val">{params.aoaDeg.toFixed(0)}°</span>
            </div>
            <input
              type="range"
              min={-20}
              max={20}
              step={1}
              value={params.aoaDeg}
              onChange={(e) => {
                const next = { ...params, aoaDeg: Number(e.target.value) };
                setParams(next);
                resetSim(next);
              }}
            />
          </div>
        )}

        <div>
          <div className="slider-label" style={{ marginBottom: 6 }}>
            <span>Canvas Pointer Tool</span>
          </div>
          <div className="btn-row">
            <button
              type="button"
              className={`btn btn-sm ${toolMode === 'probe' ? 'btn-amber' : ''}`}
              onClick={() => setToolMode('probe')}
            >
              <Crosshair size={13} />
              Pitot Probe
            </button>
            <button
              type="button"
              className={`btn btn-sm ${toolMode === 'draw' ? 'btn-primary' : ''}`}
              onClick={() => setToolMode('draw')}
            >
              <Paintbrush size={13} />
              Draw Solid
            </button>
            <button
              type="button"
              className={`btn btn-sm ${toolMode === 'erase' ? 'btn-amber' : ''}`}
              onClick={() => setToolMode('erase')}
            >
              <Eraser size={13} />
              Erase
            </button>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => {
                const blank = new Uint8Array(160 * 80);
                const next = { ...params, obstacle: 'custom' as ObstaclePreset };
                setParams(next);
                simRef.current = createFluidSimulation(next, 160, 80, blank);
                syncMetricsFromSim();
              }}
            >
              Clear Solid
            </button>
          </div>
        </div>

        <p className="hint-text" style={{ margin: 0 }}>
          {toolMode === 'probe'
            ? 'Click or drag on the tunnel to move the Pitot anemometer probe and compute live FFT Strouhal shedding.'
            : 'Click & drag to sculpt custom obstacles (hold Shift to erase). BGK τ is clamped ≥ 0.525.'}
        </p>

        <div className="divider" />

        <div className="btn-row">
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => exportCanvasPNG(canvasRef.current, 'lbm-cfd.png')}
          >
            <ImageIcon size={13} />
            PNG
          </button>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() =>
              exportTelemetryCSV(
                'lbm-cfd-forces.csv',
                metrics.telemetry.map((t) => ({ ...t })),
              )
            }
          >
            <Download size={13} />
            CSV
          </button>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() =>
              exportTelemetryJSON('lbm-cfd-forces.json', {
                params,
                effectiveRe: metrics.effectiveRe,
                tau: metrics.tau,
                strouhalFreq: metrics.strouhalFreq,
                wakeSpectrum: metrics.wakeSpectrum,
                telemetry: metrics.telemetry,
              })
            }
          >
            <FileJson size={13} />
            JSON
          </button>
        </div>
      </aside>

      <div className="viz-column">
        <div className="metrics-grid">
          <div className="metric-card">
            <div className="metric-label">Effective Re / BGK τ</div>
            <div className="metric-value">
              {metrics.effectiveRe.toFixed(0)} /{' '}
              <span style={{ color: '#10b981' }}>{metrics.tau.toFixed(3)}</span>
            </div>
          </div>
          <div className="metric-card">
            <div className="metric-label">Pitot (u_x, u_y)</div>
            <div className="metric-value" style={{ color: '#fde68a', fontSize: '0.92rem' }}>
              ({metrics.probeUx.toFixed(3)}, {metrics.probeUy.toFixed(3)})
            </div>
          </div>
          <div className="metric-card">
            <div className="metric-label">Strouhal St (FFT)</div>
            <div className="metric-value" style={{ color: '#a78bfa' }}>
              {metrics.strouhalFreq > 0 ? metrics.strouhalFreq.toFixed(3) : '—'}
            </div>
          </div>
          <div className="metric-card">
            <div className="metric-label">Drag F_D / Lift F_L</div>
            <div className="metric-value" style={{ fontSize: '0.92rem' }}>
              <span style={{ color: '#22d3ee' }}>{metrics.dragProxy.toFixed(3)}</span> /{' '}
              <span style={{ color: '#f59e0b' }}>{metrics.liftProxy.toFixed(3)}</span>
            </div>
          </div>
          <div className="metric-card">
            <div className="metric-label">Fluid Mass Σρ</div>
            <div className="metric-value">{metrics.totalMass.toFixed(1)}</div>
          </div>
        </div>

        <div
          ref={frameBoxRef}
          className="canvas-frame"
          style={{ aspectRatio: '2 / 1', cursor: 'crosshair' }}
          onPointerDown={(e) => {
            pointerDragRef.current = true;
            handleCanvasPointer(e);
          }}
          onPointerMove={(e) => {
            if (pointerDragRef.current) handleCanvasPointer(e);
          }}
          onPointerUp={() => {
            pointerDragRef.current = false;
          }}
          onPointerLeave={() => {
            pointerDragRef.current = false;
          }}
        >
          <canvas ref={canvasRef} className="sim-canvas" />
        </div>

        <div className="charts-split">
          <MiniChart
            title="Pitot Wake Velocity Probe u_x(t), u_y(t)"
            series={probeTimeSeries}
            xLabel="LBM step"
            zeroLine
            height={175}
          />
          <MiniChart
            title="Real-Time Wake FFT Spectrum (St = f·D / U₀)"
            series={fftSeries}
            xLabel="Strouhal St"
            height={175}
          />
        </div>

        <MiniChart
          title="Momentum-Exchange Drag & Lift Strip-Chart"
          series={forceSeries}
          xLabel="LBM step"
          zeroLine
          height={165}
        />
      </div>
    </div>
  );
};
