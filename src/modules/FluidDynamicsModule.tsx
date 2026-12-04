import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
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
  FluidParams,
  FluidSimulation,
  FluidVizMode,
  ObstaclePreset,
  createFluidSimulation,
  paintObstacleCircle,
  stepFluidSimulation,
} from '../physics/fluid';
import { MiniChart } from '../components/MiniChart';
import {
  exportCanvasPNG,
  exportTelemetryCSV,
  exportTelemetryJSON,
  syncCanvasDPR,
} from '../utils/exportUtils';

function colormapVorticity(v: number): [number, number, number] {
  // Diverging blue -> dark navy -> amber/red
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

export const FluidDynamicsModule: React.FC = () => {
  const [params, setParams] = useState<FluidParams>(DEFAULT_FLUID_PARAMS);
  const [vizMode, setVizMode] = useState<FluidVizMode>('vorticity');
  const [running, setRunning] = useState(true);
  const [eraseBrush, setEraseBrush] = useState(false);

  const simRef = useRef<FluidSimulation>(
    createFluidSimulation(DEFAULT_FLUID_PARAMS, 160, 80),
  );
  const paramsRef = useRef<FluidParams>(params);
  paramsRef.current = params;
  const vizModeRef = useRef<FluidVizMode>(vizMode);
  vizModeRef.current = vizMode;

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const frameBoxRef = useRef<HTMLDivElement | null>(null);
  const offscreenRef = useRef<HTMLCanvasElement | null>(null);
  const imgDataRef = useRef<ImageData | null>(null);
  const paintDragRef = useRef(false);

  const [metrics, setMetrics] = useState({
    stepCount: 0,
    effectiveRe: simRef.current.effectiveRe,
    tau: simRef.current.tau,
    dragProxy: 0,
    liftProxy: 0,
    strouhalFreq: 0,
    totalMass: simRef.current.totalMass,
    telemetry: simRef.current.telemetry,
  });

  const resetSim = useCallback((nextParams?: FluidParams, clearCustom = false) => {
    const p = nextParams ?? paramsRef.current;
    const prevMask =
      p.obstacle === 'custom' && !clearCustom
        ? simRef.current.solid
        : undefined;
    simRef.current = createFluidSimulation(p, 160, 80, prevMask);
    setMetrics({
      stepCount: simRef.current.stepCount,
      effectiveRe: simRef.current.effectiveRe,
      tau: simRef.current.tau,
      dragProxy: 0,
      liftProxy: 0,
      strouhalFreq: 0,
      totalMass: simRef.current.totalMass,
      telemetry: simRef.current.telemetry,
    });
  }, []);

  const switchObstacle = (obstacle: ObstaclePreset) => {
    const next = { ...params, obstacle };
    setParams(next);
    if (obstacle === 'custom') {
      // Keep current mask or start clean? Keep current mask so user can modify or clear
      simRef.current = createFluidSimulation(next, 160, 80, simRef.current.solid);
    } else {
      resetSim(next);
    }
  };

  const renderFluid = useCallback((sim: FluidSimulation, mode: FluidVizMode) => {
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

    // Streamline / tracer particle overlay
    if (mode === 'streamlines' || mode === 'velocity') {
      const sx = w / sim.nx;
      const sy = h / sim.ny;
      ctx.fillStyle = 'rgba(255, 255, 255, 0.85)';
      for (let i = 0; i < sim.particles.length; i++) {
        const p = sim.particles[i];
        ctx.beginPath();
        ctx.arc(p.x * sx, p.y * sy, 1.8, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }, []);

  useEffect(() => {
    let rafId = 0;
    let frame = 0;
    const loop = () => {
      if (running) {
        stepFluidSimulation(simRef.current, paramsRef.current, 6);
      }
      renderFluid(simRef.current, vizModeRef.current);

      frame += 1;
      if (frame % 4 === 0 || !running) {
        const s = simRef.current;
        setMetrics({
          stepCount: s.stepCount,
          effectiveRe: s.effectiveRe,
          tau: s.tau,
          dragProxy: s.dragProxy,
          liftProxy: s.liftProxy,
          strouhalFreq: s.strouhalFreq,
          totalMass: s.totalMass,
          telemetry: s.telemetry.slice(),
        });
      }
      rafId = requestAnimationFrame(loop);
    };
    rafId = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(rafId);
  }, [running, renderFluid]);

  const paintAtPointer = (e: React.PointerEvent<HTMLDivElement>) => {
    const box = frameBoxRef.current;
    if (!box) return;
    const rect = box.getBoundingClientRect();
    const sim = simRef.current;
    const gx = ((e.clientX - rect.left) / rect.width) * sim.nx;
    const gy = ((e.clientY - rect.top) / rect.height) * sim.ny;
    const isErasing = eraseBrush || e.shiftKey;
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
              className={`seg-btn ${params.obstacle === 'custom' ? 'active' : ''}`}
              onClick={() => switchObstacle('custom')}
            >
              Draw Custom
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
            <button
              type="button"
              className={`seg-btn ${vizMode === 'streamlines' ? 'active' : ''}`}
              onClick={() => setVizMode('streamlines')}
            >
              Streamlines
            </button>
          </div>
        </div>

        <div className="divider" />

        <div className="slider-field">
          <div className="slider-label">
            <span>Target Reynolds Re</span>
            <span className="slider-val">{params.reynolds.toFixed(0)}</span>
          </div>
          <input
            type="range"
            min={25}
            max={420}
            step={5}
            value={params.reynolds}
            onChange={(e) =>
              setParams((p) => ({ ...p, reynolds: Number(e.target.value) }))
            }
          />
        </div>

        <div className="slider-field">
          <div className="slider-label">
            <span>Inflow Velocity u₀ (Ma = {machNumber})</span>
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

        <div className="btn-row">
          <button
            type="button"
            className={`btn btn-sm ${!eraseBrush ? 'btn-primary' : ''}`}
            onClick={() => setEraseBrush(false)}
          >
            <Paintbrush size={13} />
            Draw Solid
          </button>
          <button
            type="button"
            className={`btn btn-sm ${eraseBrush ? 'btn-amber' : ''}`}
            onClick={() => setEraseBrush(true)}
          >
            <Eraser size={13} />
            Erase Solid
          </button>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => {
              const blank = new Uint8Array(160 * 80);
              const next = { ...params, obstacle: 'custom' as ObstaclePreset };
              setParams(next);
              simRef.current = createFluidSimulation(next, 160, 80, blank);
            }}
          >
            Clear All
          </button>
        </div>

        <p className="hint-text" style={{ margin: 0 }}>
          Click & drag directly on the fluid tunnel to sculpt obstacles (hold Shift to erase). BGK relaxation τ is safely clamped ≥ 0.525.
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
            <div className="metric-label">Drag Proxy F_D</div>
            <div className="metric-value" style={{ color: '#22d3ee' }}>
              {metrics.dragProxy.toFixed(4)}
            </div>
          </div>
          <div className="metric-card">
            <div className="metric-label">Lift Proxy F_L</div>
            <div className="metric-value" style={{ color: '#f59e0b' }}>
              {metrics.liftProxy.toFixed(4)}
            </div>
          </div>
          <div className="metric-card">
            <div className="metric-label">Strouhal St</div>
            <div className="metric-value">
              {metrics.strouhalFreq > 0 ? metrics.strouhalFreq.toFixed(3) : '—'}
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
            paintDragRef.current = true;
            paintAtPointer(e);
          }}
          onPointerMove={(e) => {
            if (paintDragRef.current) paintAtPointer(e);
          }}
          onPointerUp={() => {
            paintDragRef.current = false;
          }}
          onPointerLeave={() => {
            paintDragRef.current = false;
          }}
        >
          <canvas ref={canvasRef} className="sim-canvas" />
        </div>

        <MiniChart
          title="Momentum-Exchange Drag & Lift Strip-Chart"
          series={forceSeries}
          xLabel="LBM step"
          zeroLine
          height={185}
        />
      </div>
    </div>
  );
};
