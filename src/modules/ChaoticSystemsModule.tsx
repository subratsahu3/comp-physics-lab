import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Crosshair,
  Download,
  FileJson,
  Image as ImageIcon,
  Pause,
  Play,
  RotateCcw,
  ZoomOut,
} from 'lucide-react';
import {
  ChaosParams,
  ChaosPoint3D,
  ChaosState,
  ChaosSystemType,
  DEFAULT_CHAOS_PARAMS,
  computeDoublePendulumEnergy,
  computeLogisticBifurcation,
  createInitialChaosState,
  stepChaosState,
} from '../physics/chaos';
import { MiniChart } from '../components/MiniChart';
import {
  exportCanvasPNG,
  exportTelemetryCSV,
  exportTelemetryJSON,
  syncCanvasDPR,
} from '../utils/exportUtils';
import { NotebookSnapshotDraft } from '../utils/notebook';

interface ChaoticSystemsModuleProps {
  onRegisterSnapshot?: (provider: () => NotebookSnapshotDraft) => void;
}

export const ChaoticSystemsModule: React.FC<ChaoticSystemsModuleProps> = ({
  onRegisterSnapshot,
}) => {
  const [params, setParams] = useState<ChaosParams>(DEFAULT_CHAOS_PARAMS);
  const [running, setRunning] = useState(true);
  const [autoOrbit, setAutoOrbit] = useState(true);
  const [showBifurcation, setShowBifurcation] = useState(false);
  const [rRange, setRRange] = useState<[number, number]>([2.5, 4.0]);
  const [xRange, setXRange] = useState<[number, number]>([0, 1]);
  const [bifSelBox, setBifSelBox] = useState<{
    x0: number;
    y0: number;
    x1: number;
    y1: number;
  } | null>(null);

  const simRef = useRef<ChaosState>(createInitialChaosState(DEFAULT_CHAOS_PARAMS));
  const paramsRef = useRef<ChaosParams>(params);
  paramsRef.current = params;

  const viewAnglesRef = useRef({ yaw: 0.65, pitch: 0.35, zoom: 1.0 });
  const dragRef = useRef<{ active: boolean; x: number; y: number }>({
    active: false,
    x: 0,
    y: 0,
  });

  const mainCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const frameBoxRef = useRef<HTMLDivElement | null>(null);
  const poincareCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const poincareBoxRef = useRef<HTMLDivElement | null>(null);
  const bifCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const bifBoxRef = useRef<HTMLDivElement | null>(null);
  const bifDragRef = useRef<{
    active: boolean;
    startX: number;
    startY: number;
  }>({ active: false, startX: 0, startY: 0 });

  const [snapshot, setSnapshot] = useState<ChaosState>(simRef.current);

  useEffect(() => {
    if (!onRegisterSnapshot) return;
    onRegisterSnapshot(() => {
      const s = simRef.current;
      const p = paramsRef.current;
      const latest = s.telemetry[s.telemetry.length - 1];
      const sysParams: Record<string, number | string> =
        p.system === 'lorenz'
          ? { sigma: p.lorenz.sigma, rho: p.lorenz.rho, beta: Number(p.lorenz.beta.toFixed(3)), dt: p.dt }
          : p.system === 'rossler'
            ? { a: p.rossler.a, b: p.rossler.b, c: p.rossler.c, dt: p.dt }
            : {
                m1: p.doublePendulum.m1,
                m2: p.doublePendulum.m2,
                l1: p.doublePendulum.l1,
                l2: p.doublePendulum.l2,
                dt: p.dt,
              };

      return {
        module: 'chaos',
        title: `${p.system === 'lorenz' ? 'Lorenz-63' : p.system === 'rossler' ? 'Rössler' : 'Double Pendulum'} Run (t=${s.time.toFixed(1)}s)`,
        subtitle: Object.entries(sysParams)
          .map(([k, v]) => `${k}=${v}`)
          .join(', '),
        parameters: sysParams,
        metrics: {
          lyapunovMax: s.lyapunovMax,
          separation: latest?.rawSeparation ?? p.delta0,
          simTime: s.time,
          poincareCrossings: s.poincarePoints.length,
        },
      };
    });
  }, [onRegisterSnapshot]);

  const handleReset = useCallback((nextParams?: ChaosParams) => {
    const p = nextParams ?? paramsRef.current;
    const fresh = createInitialChaosState(p);
    simRef.current = fresh;
    setSnapshot(fresh);
  }, []);

  const switchSystem = (system: ChaosSystemType) => {
    const next = { ...params, system };
    setParams(next);
    handleReset(next);
  };

  // Bifurcation data memoized cleanly
  const bifurcationData = useMemo(
    () =>
      showBifurcation
        ? computeLogisticBifurcation(
            rRange[0],
            rRange[1],
            rRange[1] - rRange[0] < 0.4 ? 560 : 380,
            rRange[1] - rRange[0] < 0.4 ? 360 : 220,
            rRange[1] - rRange[0] < 0.4 ? 80 : 56,
          )
        : null,
    [showBifurcation, rRange],
  );

  // Draw Logistic Map Bifurcation Explorer + drag selection overlay
  useEffect(() => {
    if (!showBifurcation || !bifurcationData) return;
    const canvas = bifCanvasRef.current;
    const box = bifBoxRef.current;
    if (!canvas || !box) return;

    const w = box.clientWidth || 640;
    const h = 340;
    const ctx = syncCanvasDPR(canvas, w, h);
    if (!ctx) return;

    ctx.fillStyle = '#050811';
    ctx.fillRect(0, 0, w, h);

    const padL = 52;
    const padR = 16;
    const padT = 26;
    const padB = 34;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;
    const [rMin, rMax] = rRange;
    const [xMin, xMax] = xRange;
    const xSpan = Math.max(1e-4, xMax - xMin);

    // Grid
    ctx.strokeStyle = '#141e33';
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const gy = padT + (plotH * i) / 4;
      ctx.beginPath();
      ctx.moveTo(padL, gy);
      ctx.lineTo(padL + plotW, gy);
      ctx.stroke();

      const xTick = xMax - (xSpan * i) / 4;
      ctx.fillStyle = '#647999';
      ctx.font = '10px ui-monospace, monospace';
      ctx.textAlign = 'right';
      ctx.fillText(xTick.toFixed(xSpan < 0.2 ? 3 : 2), padL - 6, gy + 3);
    }

    // Bifurcation scatter points
    ctx.fillStyle = 'rgba(34, 211, 238, 0.48)';
    const { rValues, xValues, count, lyapunovR, lyapunovValues, rCount } =
      bifurcationData;
    for (let i = 0; i < count; i++) {
      const xv = xValues[i];
      if (xv < xMin || xv > xMax) continue;
      const px = padL + ((rValues[i] - rMin) / (rMax - rMin)) * plotW;
      const py = padT + ((xMax - xv) / xSpan) * plotH;
      ctx.fillRect(px, py, 1.5, 1.5);
    }

    // Overlay Lyapunov exponent zero line & curve at bottom band
    const lyapZeroY = padT + plotH * 0.85;
    ctx.strokeStyle = 'rgba(244, 63, 94, 0.45)';
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(padL, lyapZeroY);
    ctx.lineTo(padL + plotW, lyapZeroY);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.strokeStyle = '#f59e0b';
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    for (let i = 0; i < rCount; i++) {
      const px = padL + ((lyapunovR[i] - rMin) / (rMax - rMin)) * plotW;
      const py = Math.max(padT, Math.min(padT + plotH, lyapZeroY - lyapunovValues[i] * 28));
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();

    // Drag selection rectangle
    if (bifSelBox) {
      const sx = Math.min(bifSelBox.x0, bifSelBox.x1);
      const sy = Math.min(bifSelBox.y0, bifSelBox.y1);
      const sw = Math.abs(bifSelBox.x1 - bifSelBox.x0);
      const sh = Math.abs(bifSelBox.y1 - bifSelBox.y0);
      ctx.fillStyle = 'rgba(34, 211, 238, 0.14)';
      ctx.fillRect(sx, sy, sw, sh);
      ctx.strokeStyle = '#22d3ee';
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 3]);
      ctx.strokeRect(sx, sy, sw, sh);
      ctx.setLineDash([]);
    }

    // Labels
    ctx.fillStyle = '#e6edf7';
    ctx.font = '600 12px Inter, sans-serif';
    ctx.textAlign = 'left';
    ctx.fillText(
      `Logistic Map Bifurcation x_{n+1} = r·x_n(1 - x_n)  &  λ(r) (amber)  ·  Drag box to zoom`,
      padL,
      16,
    );

    ctx.fillStyle = '#94a8c7';
    ctx.font = '10px ui-monospace, monospace';
    ctx.textAlign = 'center';
    const rDigits = rMax - rMin < 0.08 ? 4 : rMax - rMin < 0.4 ? 3 : 2;
    for (let i = 0; i <= 5; i++) {
      const rTick = rMin + ((rMax - rMin) * i) / 5;
      const px = padL + (plotW * i) / 5;
      ctx.fillText(rTick.toFixed(rDigits), px, h - 10);
    }
  }, [showBifurcation, bifurcationData, rRange, xRange, bifSelBox]);

  // Draw Poincaré Section Plotter
  useEffect(() => {
    const canvas = poincareCanvasRef.current;
    const box = poincareBoxRef.current;
    if (!canvas || !box) return;

    const w = box.clientWidth || 360;
    const h = 210;
    const ctx = syncCanvasDPR(canvas, w, h);
    if (!ctx) return;

    ctx.fillStyle = '#070c17';
    ctx.fillRect(0, 0, w, h);

    const padL = 44;
    const padR = 14;
    const padT = 26;
    const padB = 26;
    const plotW = Math.max(20, w - padL - padR);
    const plotH = Math.max(20, h - padT - padB);

    const pts = snapshot.poincarePoints;
    let uMin = params.system === 'double_pendulum' ? -Math.PI : -20;
    let uMax = params.system === 'double_pendulum' ? Math.PI : 20;
    let vMin = params.system === 'rossler' ? 0 : -20;
    let vMax = params.system === 'rossler' ? 22 : 20;

    if (pts.length >= 2) {
      let minU = Infinity;
      let maxU = -Infinity;
      let minV = Infinity;
      let maxV = -Infinity;
      for (const pt of pts) {
        if (pt.u < minU) minU = pt.u;
        if (pt.u > maxU) maxU = pt.u;
        if (pt.v < minV) minV = pt.v;
        if (pt.v > maxV) maxV = pt.v;
      }
      const padU = Math.max(0.5, (maxU - minU) * 0.12);
      const padV = Math.max(0.5, (maxV - minV) * 0.12);
      uMin = minU - padU;
      uMax = maxU + padU;
      vMin = minV - padV;
      vMax = maxV + padV;
    }

    // Grid
    ctx.strokeStyle = '#162138';
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const gy = padT + (plotH * i) / 4;
      ctx.beginPath();
      ctx.moveTo(padL, gy);
      ctx.lineTo(padL + plotW, gy);
      ctx.stroke();

      const vVal = vMax - ((vMax - vMin) * i) / 4;
      ctx.fillStyle = '#647999';
      ctx.font = '10px ui-monospace, monospace';
      ctx.textAlign = 'right';
      ctx.fillText(vVal.toFixed(1), padL - 5, gy + 3);
    }

    // Scatter points
    const uSpan = Math.max(1e-6, uMax - uMin);
    const vSpan = Math.max(1e-6, vMax - vMin);
    for (let i = 0; i < pts.length; i++) {
      const pt = pts[i];
      const px = padL + ((pt.u - uMin) / uSpan) * plotW;
      const py = padT + (1 - (pt.v - vMin) / vSpan) * plotH;
      const ageFrac = (i + 1) / pts.length;
      ctx.fillStyle =
        i === pts.length - 1
          ? '#f59e0b'
          : `rgba(34, 211, 238, ${(0.25 + 0.7 * ageFrac).toFixed(2)})`;
      ctx.beginPath();
      ctx.arc(px, py, i === pts.length - 1 ? 3.2 : 2.1, 0, Math.PI * 2);
      ctx.fill();
    }

    const sectionTitle =
      params.system === 'lorenz'
        ? `Poincaré Section (z = ${(params.lorenz.rho - 1).toFixed(1)}, ż > 0) · ${pts.length} pts`
        : params.system === 'rossler'
          ? `Poincaré Section (y = 0, ẏ > 0) · ${pts.length} pts`
          : `Poincaré Section (θ₂ = 0, ω₂ > 0) · ${pts.length} pts`;

    ctx.fillStyle = '#e6edf7';
    ctx.font = '600 11px Inter, sans-serif';
    ctx.textAlign = 'left';
    ctx.fillText(sectionTitle, padL, 15);

    ctx.fillStyle = '#647999';
    ctx.font = '10px Inter, sans-serif';
    ctx.textAlign = 'right';
    const axisLabel =
      params.system === 'lorenz'
        ? 'x (horiz) vs y (vert)'
        : params.system === 'rossler'
          ? 'x (horiz) vs z (vert)'
          : 'θ₁ (rad) vs ω₁ (rad/s)';
    ctx.fillText(axisLabel, padL + plotW, h - 7);
  }, [snapshot.poincarePoints, params.system, params.lorenz.rho]);

  const drawMainCanvas = useCallback((state: ChaosState, p: ChaosParams) => {
    const canvas = mainCanvasRef.current;
    const box = frameBoxRef.current;
    if (!canvas || !box) return;

    const w = box.clientWidth || 720;
    const h = 420;
    const ctx = syncCanvasDPR(canvas, w, h);
    if (!ctx) return;

    ctx.fillStyle = '#050811';
    ctx.fillRect(0, 0, w, h);

    if (p.system === 'double_pendulum') {
      // Split canvas: Left = real-time dual pendulum kinematics, Right = phase portrait (theta2, omega2)
      const leftW = w * 0.54;
      const rightX = leftW + 10;
      const rightW = w - rightX - 14;

      // Left backdrop
      ctx.strokeStyle = '#141e33';
      ctx.strokeRect(10, 10, leftW - 14, h - 20);

      const cx = leftW * 0.5;
      const cy = h * 0.42;
      const { l1, l2 } = p.doublePendulum;
      const scale = Math.min(leftW, h) * 0.34 / Math.max(l1 + l2, 0.5);

      const drawPendulum = (
        s: readonly number[],
        rodColor: string,
        bobColor: string,
        alpha: number,
      ) => {
        const x1 = cx + l1 * Math.sin(s[0]) * scale;
        const y1 = cy + l1 * Math.cos(s[0]) * scale;
        const x2 = x1 + l2 * Math.sin(s[2]) * scale;
        const y2 = y1 + l2 * Math.cos(s[2]) * scale;

        ctx.save();
        ctx.globalAlpha = alpha;
        ctx.strokeStyle = rodColor;
        ctx.lineWidth = 2.6;
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(x1, y1);
        ctx.lineTo(x2, y2);
        ctx.stroke();

        ctx.fillStyle = bobColor;
        ctx.beginPath();
        ctx.arc(x1, y1, 6 + p.doublePendulum.m1 * 1.6, 0, Math.PI * 2);
        ctx.fill();
        ctx.beginPath();
        ctx.arc(x2, y2, 6 + p.doublePendulum.m2 * 1.6, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      };

      // Draw trails of secondary then primary
      const drawPendulumTrail = (trail: readonly ChaosPoint3D[], color: string) => {
        if (trail.length < 2) return;
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.3;
        ctx.beginPath();
        for (let i = 0; i < trail.length; i++) {
          const px = cx + trail[i].x * scale;
          const py = cy - trail[i].y * scale;
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();
      };

      drawPendulumTrail(state.trailSecondary, 'rgba(244, 63, 94, 0.35)');
      drawPendulumTrail(state.trailPrimary, 'rgba(34, 211, 238, 0.45)');
      drawPendulum(state.secondary, '#f43f5e', '#fb7185', 0.72);
      drawPendulum(state.primary, '#22d3ee', '#67e8f9', 1.0);

      // Pivot
      ctx.fillStyle = '#e6edf7';
      ctx.beginPath();
      ctx.arc(cx, cy, 4, 0, Math.PI * 2);
      ctx.fill();

      // Right panel: phase portrait (x2 vs omega1)
      ctx.strokeStyle = '#141e33';
      ctx.strokeRect(rightX, 10, rightW, h - 20);
      ctx.fillStyle = '#94a8c7';
      ctx.font = '600 11px Inter, sans-serif';
      ctx.fillText('Phase Portrait (x₂ vs ω₁)', rightX + 10, 28);

      const pCx = rightX + rightW * 0.5;
      const pCy = h * 0.52;
      const pScaleX = (rightW * 0.38) / Math.max(l1 + l2, 1);
      const pScaleY = (h * 0.36) / 14;

      const drawPhase = (trail: readonly ChaosPoint3D[], color: string) => {
        if (trail.length < 2) return;
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        for (let i = 0; i < trail.length; i++) {
          const px = pCx + trail[i].x * pScaleX;
          const py = pCy - trail[i].z * pScaleY;
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();
      };

      drawPhase(state.trailSecondary, 'rgba(244, 63, 94, 0.65)');
      drawPhase(state.trailPrimary, 'rgba(34, 211, 238, 0.9)');
    } else {
      // 3D rotatable projection for Lorenz-63 / Rössler
      const { yaw, pitch, zoom } = viewAnglesRef.current;
      const cosY = Math.cos(yaw);
      const sinY = Math.sin(yaw);
      const cosP = Math.cos(pitch);
      const sinP = Math.sin(pitch);

      const isLorenz = p.system === 'lorenz';
      const centerZ = isLorenz ? 24 : 4;
      const scale = (isLorenz ? Math.min(w, h) / 62 : Math.min(w, h) / 36) * zoom;
      const cx = w * 0.5;
      const cy = h * 0.53;

      const project = (pt: ChaosPoint3D): [number, number] => {
        const x0 = pt.x;
        const y0 = pt.y;
        const z0 = pt.z - centerZ;
        // Rotate around Z (yaw), then X (pitch)
        const xr = x0 * cosY - y0 * sinY;
        const yr = x0 * sinY + y0 * cosY;
        const yrr = yr * cosP - z0 * sinP;
        const zrr = yr * sinP + z0 * cosP;
        const persp = 1 / (1 + zrr * 0.004);
        return [cx + xr * scale * persp, cy - yrr * scale * persp];
      };

      // Poincaré plane visual reference in 3D for Lorenz
      if (isLorenz) {
        const zp = p.lorenz.rho - 1;
        const b = 18;
        const corners = [
          project({ x: -b, y: -b, z: zp }),
          project({ x: b, y: -b, z: zp }),
          project({ x: b, y: b, z: zp }),
          project({ x: -b, y: b, z: zp }),
        ];
        ctx.strokeStyle = 'rgba(245, 158, 11, 0.25)';
        ctx.fillStyle = 'rgba(245, 158, 11, 0.04)';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(corners[0][0], corners[0][1]);
        for (let i = 1; i < 4; i++) ctx.lineTo(corners[i][0], corners[i][1]);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
      }

      // Subtle 3D axes triad in corner
      const axisLen = isLorenz ? 12 : 6;
      const origin = project({ x: 0, y: 0, z: centerZ });
      const axes: [ChaosPoint3D, string, string][] = [
        [{ x: axisLen, y: 0, z: centerZ }, '#475569', 'X'],
        [{ x: 0, y: axisLen, z: centerZ }, '#475569', 'Y'],
        [{ x: 0, y: 0, z: centerZ + axisLen }, '#475569', 'Z'],
      ];
      ctx.font = '10px ui-monospace, monospace';
      for (const [endPt, col, lbl] of axes) {
        const [ex, ey] = project(endPt);
        ctx.strokeStyle = col;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(origin[0], origin[1]);
        ctx.lineTo(ex, ey);
        ctx.stroke();
        ctx.fillStyle = '#647999';
        ctx.fillText(lbl, ex + 4, ey);
      }

      const drawTrail = (trail: readonly ChaosPoint3D[], color: string, headColor: string) => {
        if (trail.length < 2) return;
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.65;
        ctx.beginPath();
        for (let i = 0; i < trail.length; i++) {
          const [px, py] = project(trail[i]);
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();

        const last = trail[trail.length - 1];
        const [hx, hy] = project(last);
        ctx.fillStyle = headColor;
        ctx.beginPath();
        ctx.arc(hx, hy, 4.2, 0, Math.PI * 2);
        ctx.fill();
      };

      drawTrail(state.trailSecondary, 'rgba(244, 63, 94, 0.72)', '#fb7185');
      drawTrail(state.trailPrimary, 'rgba(34, 211, 238, 0.92)', '#67e8f9');
    }

    // Legend overlay
    ctx.font = '600 11px Inter, sans-serif';
    ctx.textAlign = 'left';
    ctx.fillStyle = '#22d3ee';
    ctx.fillText('● Primary x₁(t)', 16, 24);
    ctx.fillStyle = '#f43f5e';
    ctx.fillText(`● Perturbed x₂(t)  (δ₀ = ${p.delta0.toExponential(0)})`, 132, 24);
  }, []);

  // Animation loop
  useEffect(() => {
    let rafId = 0;
    let tickCount = 0;

    const loop = () => {
      if (running) {
        const substeps = paramsRef.current.system === 'double_pendulum' ? 3 : 2;
        simRef.current = stepChaosState(simRef.current, paramsRef.current, substeps);
        if (autoOrbit && paramsRef.current.system !== 'double_pendulum') {
          viewAnglesRef.current.yaw += 0.0045;
        }
      }

      drawMainCanvas(simRef.current, paramsRef.current);

      tickCount += 1;
      if (tickCount % 4 === 0 || !running) {
        setSnapshot(simRef.current);
      }

      rafId = requestAnimationFrame(loop);
    };

    rafId = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(rafId);
  }, [running, autoOrbit, drawMainCanvas]);

  const dpEnergy =
    params.system === 'double_pendulum'
      ? computeDoublePendulumEnergy(
          snapshot.primary,
          params.doublePendulum,
          snapshot.initialEnergy,
        )
      : null;

  const latestTelemetry = snapshot.telemetry[snapshot.telemetry.length - 1];

  const logSepSeries = useMemo(
    () => [
      {
        label: 'ln ||Δx(t)||',
        color: '#f59e0b',
        data: snapshot.telemetry.map((t) => ({ x: t.time, y: t.logSeparation })),
      },
    ],
    [snapshot],
  );

  const lyapSeries = useMemo(
    () => [
      {
        label: 'λ_max(t)',
        color: '#22d3ee',
        data: snapshot.telemetry.map((t) => ({ x: t.time, y: t.lyapunovMax })),
      },
    ],
    [snapshot],
  );

  return (
    <div className="module-grid">
      {/* Left Control Panel */}
      <aside className="panel control-stack">
        <div className="panel-title">
          <span>Chaotic System & Controls</span>
        </div>

        <div className="segmented">
          <button
            type="button"
            className={`seg-btn ${params.system === 'lorenz' ? 'active' : ''}`}
            onClick={() => switchSystem('lorenz')}
          >
            Lorenz-63
          </button>
          <button
            type="button"
            className={`seg-btn ${params.system === 'rossler' ? 'active' : ''}`}
            onClick={() => switchSystem('rossler')}
          >
            Rössler
          </button>
          <button
            type="button"
            className={`seg-btn ${params.system === 'double_pendulum' ? 'active' : ''}`}
            onClick={() => switchSystem('double_pendulum')}
          >
            2x Pendulum
          </button>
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
          <button type="button" className="btn" onClick={() => handleReset()}>
            <RotateCcw size={15} />
            Reset
          </button>
          <button
            type="button"
            className={`btn ${showBifurcation ? 'btn-amber' : ''}`}
            onClick={() => setShowBifurcation((v) => !v)}
          >
            {showBifurcation ? 'Hide Bifurcation' : 'Logistic Map'}
          </button>
        </div>

        <div className="divider" />

        {params.system === 'lorenz' && (
          <>
            <div className="slider-field">
              <div className="slider-label">
                <span>Prandtl σ</span>
                <span className="slider-val">{params.lorenz.sigma.toFixed(1)}</span>
              </div>
              <input
                type="range"
                min={2}
                max={25}
                step={0.5}
                value={params.lorenz.sigma}
                onChange={(e) =>
                  setParams((p) => ({
                    ...p,
                    lorenz: { ...p.lorenz, sigma: Number(e.target.value) },
                  }))
                }
              />
            </div>
            <div className="slider-field">
              <div className="slider-label">
                <span>Rayleigh ρ (Chaos ≥ 24.74)</span>
                <span className="slider-val">{params.lorenz.rho.toFixed(1)}</span>
              </div>
              <input
                type="range"
                min={2}
                max={55}
                step={0.5}
                value={params.lorenz.rho}
                onChange={(e) =>
                  setParams((p) => ({
                    ...p,
                    lorenz: { ...p.lorenz, rho: Number(e.target.value) },
                  }))
                }
              />
            </div>
            <div className="slider-field">
              <div className="slider-label">
                <span>Geometry β</span>
                <span className="slider-val">{params.lorenz.beta.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0.5}
                max={6}
                step={0.05}
                value={params.lorenz.beta}
                onChange={(e) =>
                  setParams((p) => ({
                    ...p,
                    lorenz: { ...p.lorenz, beta: Number(e.target.value) },
                  }))
                }
              />
            </div>
          </>
        )}

        {params.system === 'rossler' && (
          <>
            <div className="slider-field">
              <div className="slider-label">
                <span>Parameter a</span>
                <span className="slider-val">{params.rossler.a.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0.05}
                max={0.45}
                step={0.01}
                value={params.rossler.a}
                onChange={(e) =>
                  setParams((p) => ({
                    ...p,
                    rossler: { ...p.rossler, a: Number(e.target.value) },
                  }))
                }
              />
            </div>
            <div className="slider-field">
              <div className="slider-label">
                <span>Parameter b</span>
                <span className="slider-val">{params.rossler.b.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0.05}
                max={1.0}
                step={0.01}
                value={params.rossler.b}
                onChange={(e) =>
                  setParams((p) => ({
                    ...p,
                    rossler: { ...p.rossler, b: Number(e.target.value) },
                  }))
                }
              />
            </div>
            <div className="slider-field">
              <div className="slider-label">
                <span>Parameter c</span>
                <span className="slider-val">{params.rossler.c.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={1.5}
                max={14.0}
                step={0.1}
                value={params.rossler.c}
                onChange={(e) =>
                  setParams((p) => ({
                    ...p,
                    rossler: { ...p.rossler, c: Number(e.target.value) },
                  }))
                }
              />
            </div>
          </>
        )}

        {params.system === 'double_pendulum' && (
          <>
            <div className="slider-field">
              <div className="slider-label">
                <span>Mass m₁ (kg)</span>
                <span className="slider-val">{params.doublePendulum.m1.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0.3}
                max={3.0}
                step={0.1}
                value={params.doublePendulum.m1}
                onChange={(e) => {
                  const next = {
                    ...params,
                    doublePendulum: {
                      ...params.doublePendulum,
                      m1: Number(e.target.value),
                    },
                  };
                  setParams(next);
                  handleReset(next);
                }}
              />
            </div>
            <div className="slider-field">
              <div className="slider-label">
                <span>Mass m₂ (kg)</span>
                <span className="slider-val">{params.doublePendulum.m2.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0.3}
                max={3.0}
                step={0.1}
                value={params.doublePendulum.m2}
                onChange={(e) => {
                  const next = {
                    ...params,
                    doublePendulum: {
                      ...params.doublePendulum,
                      m2: Number(e.target.value),
                    },
                  };
                  setParams(next);
                  handleReset(next);
                }}
              />
            </div>
            <div className="slider-field">
              <div className="slider-label">
                <span>Length L₁ (m)</span>
                <span className="slider-val">{params.doublePendulum.l1.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0.4}
                max={2.0}
                step={0.05}
                value={params.doublePendulum.l1}
                onChange={(e) => {
                  const next = {
                    ...params,
                    doublePendulum: {
                      ...params.doublePendulum,
                      l1: Number(e.target.value),
                    },
                  };
                  setParams(next);
                  handleReset(next);
                }}
              />
            </div>
            <div className="slider-field">
              <div className="slider-label">
                <span>Length L₂ (m)</span>
                <span className="slider-val">{params.doublePendulum.l2.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0.4}
                max={2.0}
                step={0.05}
                value={params.doublePendulum.l2}
                onChange={(e) => {
                  const next = {
                    ...params,
                    doublePendulum: {
                      ...params.doublePendulum,
                      l2: Number(e.target.value),
                    },
                  };
                  setParams(next);
                  handleReset(next);
                }}
              />
            </div>
          </>
        )}

        {params.system !== 'double_pendulum' && (
          <>
            <label className="toggle-row">
              <span>Auto-rotate 3D projection</span>
              <input
                type="checkbox"
                checked={autoOrbit}
                onChange={(e) => setAutoOrbit(e.target.checked)}
              />
            </label>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => {
                viewAnglesRef.current = { yaw: 0.65, pitch: 0.35, zoom: 1.0 };
              }}
            >
              Reset 3D View Angle
            </button>
          </>
        )}

        <p className="hint-text" style={{ margin: 0 }}>
          {params.system === 'double_pendulum'
            ? 'RK4 integrates exact Euler-Lagrange equations for both trajectories with δ₀ = 10⁻⁶.'
            : 'Drag on the 3D canvas to orbit view angle. Dual trajectories diverge exponentially in chaotic regimes.'}
        </p>

        <div className="divider" />

        <div className="btn-row">
          <button
            type="button"
            className="btn btn-sm"
            onClick={() =>
              exportCanvasPNG(
                mainCanvasRef.current,
                `chaos-${params.system}.png`,
              )
            }
          >
            <ImageIcon size={13} />
            PNG
          </button>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() =>
              exportTelemetryCSV(
                `chaos-${params.system}.csv`,
                snapshot.telemetry.map((t) => ({ ...t })),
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
              exportTelemetryJSON(`chaos-${params.system}.json`, {
                params,
                lyapunovMax: snapshot.lyapunovMax,
                telemetry: snapshot.telemetry,
              })
            }
          >
            <FileJson size={13} />
            JSON
          </button>
        </div>
      </aside>

      {/* Right Visualization Column */}
      <div className="viz-column">
        <div className="metrics-grid">
          <div className="metric-card">
            <div className="metric-label">Max Lyapunov λ_max</div>
            <div
              className="metric-value"
              style={{
                color:
                  snapshot.lyapunovMax > 0.05 ? '#f43f5e' : '#10b981',
              }}
            >
              {snapshot.lyapunovMax.toFixed(4)} s⁻¹
            </div>
          </div>
          <div className="metric-card">
            <div className="metric-label">Separation ||Δx(t)||</div>
            <div className="metric-value">
              {(latestTelemetry?.rawSeparation ?? params.delta0).toExponential(2)}
            </div>
          </div>
          <div className="metric-card">
            <div className="metric-label">Simulation Time</div>
            <div className="metric-value">{snapshot.time.toFixed(2)} s</div>
          </div>
          {dpEnergy ? (
            <div className="metric-card">
              <div className="metric-label">Energy E(t) & Drift</div>
              <div className="metric-value" style={{ color: '#10b981' }}>
                {dpEnergy.total.toFixed(3)} J (
                {(dpEnergy.relativeDrift * 100).toExponential(1)}%)
              </div>
            </div>
          ) : (
            <div className="metric-card">
              <div className="metric-label">Regime</div>
              <div className="metric-value">
                {snapshot.lyapunovMax > 0.05 ? 'Chaotic' : 'Periodic / Fixed'}
              </div>
            </div>
          )}
        </div>

        <div
          ref={frameBoxRef}
          className="canvas-frame"
          style={{ height: 420, cursor: params.system !== 'double_pendulum' ? 'grab' : 'default' }}
          onPointerDown={(e) => {
            dragRef.current = { active: true, x: e.clientX, y: e.clientY };
            if (params.system !== 'double_pendulum' && autoOrbit) {
              setAutoOrbit(false);
            }
          }}
          onPointerMove={(e) => {
            if (!dragRef.current.active) return;
            const dx = e.clientX - dragRef.current.x;
            const dy = e.clientY - dragRef.current.y;
            dragRef.current.x = e.clientX;
            dragRef.current.y = e.clientY;
            viewAnglesRef.current.yaw += dx * 0.009;
            viewAnglesRef.current.pitch = Math.max(
              -1.45,
              Math.min(1.45, viewAnglesRef.current.pitch + dy * 0.009),
            );
          }}
          onPointerUp={() => {
            dragRef.current.active = false;
          }}
          onPointerLeave={() => {
            dragRef.current.active = false;
          }}
          onWheel={(e) => {
            if (params.system === 'double_pendulum') return;
            const factor = e.deltaY > 0 ? 0.92 : 1.08;
            viewAnglesRef.current.zoom = Math.max(
              0.45,
              Math.min(2.6, viewAnglesRef.current.zoom * factor),
            );
          }}
        >
          <canvas ref={mainCanvasRef} className="sim-canvas" />
        </div>

        {dpEnergy && (
          <div className="panel" style={{ padding: '12px 14px' }}>
            <div className="slider-label" style={{ marginBottom: 6 }}>
              <span>Mechanical Energy Conservation Meter (E = K + V)</span>
              <span className="slider-val">
                K = {dpEnergy.kinetic.toFixed(3)} J | V ={' '}
                {dpEnergy.potential.toFixed(3)} J | E₀ ={' '}
                {dpEnergy.initialTotal.toFixed(3)} J
              </span>
            </div>
            <div
              style={{
                display: 'flex',
                height: 10,
                borderRadius: 999,
                overflow: 'hidden',
                background: '#131d31',
              }}
            >
              <div
                style={{
                  width: `${Math.min(100, (dpEnergy.kinetic / Math.max(dpEnergy.total, 1e-6)) * 100)}%`,
                  background: '#22d3ee',
                }}
              />
              <div
                style={{
                  width: `${Math.min(100, (dpEnergy.potential / Math.max(dpEnergy.total, 1e-6)) * 100)}%`,
                  background: '#a78bfa',
                }}
              />
            </div>
          </div>
        )}

        <div className="charts-split">
          <MiniChart
            title="Butterfly Divergence: ln ||Δx(t)||"
            series={logSepSeries}
            xLabel="t (s)"
            zeroLine
          />
          <MiniChart
            title="Running Maximal Lyapunov Exponent λ_max(t)"
            series={lyapSeries}
            xLabel="t (s)"
            zeroLine
          />
        </div>

        <div className="panel control-stack" style={{ padding: '12px 14px' }}>
          <div className="panel-title" style={{ marginBottom: 4 }}>
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
              <Crosshair size={15} style={{ color: 'var(--accent-cyan)' }} />
              Poincaré Section Plotter
            </span>
            <span className="hint-text">
              {snapshot.poincarePoints.length} crossings recorded
            </span>
          </div>
          <div ref={poincareBoxRef} className="canvas-frame" style={{ height: 210 }}>
            <canvas ref={poincareCanvasRef} className="sim-canvas" />
          </div>
        </div>

        {showBifurcation && (
          <div className="panel control-stack">
            <div className="panel-title">
              <span>
                Logistic Map Bifurcation Explorer [r: {rRange[0].toFixed(3)}..{rRange[1].toFixed(3)}]
              </span>
              <div className="btn-row">
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => {
                    setRRange([2.5, 4.0]);
                    setXRange([0, 1]);
                  }}
                >
                  <ZoomOut size={13} />
                  Reset Zoom
                </button>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => {
                    setRRange([3.4, 4.0]);
                    setXRange([0, 1]);
                  }}
                >
                  Chaos [3.4, 4.0]
                </button>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => {
                    setRRange([3.54, 3.60]);
                    setXRange([0.3, 0.92]);
                  }}
                >
                  Feigenbaum
                </button>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => {
                    setRRange([3.82, 3.86]);
                    setXRange([0, 1]);
                  }}
                >
                  Period-3
                </button>
              </div>
            </div>
            <div
              ref={bifBoxRef}
              className="canvas-frame"
              style={{ height: 340, cursor: 'crosshair' }}
              onPointerDown={(e) => {
                const box = bifBoxRef.current;
                if (!box) return;
                const rect = box.getBoundingClientRect();
                const x = e.clientX - rect.left;
                const y = e.clientY - rect.top;
                bifDragRef.current = { active: true, startX: x, startY: y };
                setBifSelBox({ x0: x, y0: y, x1: x, y1: y });
              }}
              onPointerMove={(e) => {
                if (!bifDragRef.current.active) return;
                const box = bifBoxRef.current;
                if (!box) return;
                const rect = box.getBoundingClientRect();
                const x = e.clientX - rect.left;
                const y = e.clientY - rect.top;
                setBifSelBox({
                  x0: bifDragRef.current.startX,
                  y0: bifDragRef.current.startY,
                  x1: x,
                  y1: y,
                });
              }}
              onPointerUp={() => {
                if (!bifDragRef.current.active) return;
                bifDragRef.current.active = false;
                const box = bifBoxRef.current;
                if (box && bifSelBox) {
                  const w = box.clientWidth || 640;
                  const h = 340;
                  const padL = 52;
                  const padR = 16;
                  const padT = 26;
                  const padB = 34;
                  const plotW = w - padL - padR;
                  const plotH = h - padT - padB;
                  const sx0 = Math.min(bifSelBox.x0, bifSelBox.x1);
                  const sx1 = Math.max(bifSelBox.x0, bifSelBox.x1);
                  const sy0 = Math.min(bifSelBox.y0, bifSelBox.y1);
                  const sy1 = Math.max(bifSelBox.y0, bifSelBox.y1);
                  if (sx1 - sx0 > 12 && sy1 - sy0 > 12) {
                    const [rMin, rMax] = rRange;
                    const [xMin, xMax] = xRange;
                    const fR0 = Math.max(0, Math.min(1, (sx0 - padL) / plotW));
                    const fR1 = Math.max(0, Math.min(1, (sx1 - padL) / plotW));
                    const fX1 = Math.max(0, Math.min(1, 1 - (sy0 - padT) / plotH));
                    const fX0 = Math.max(0, Math.min(1, 1 - (sy1 - padT) / plotH));
                    const nextR0 = rMin + fR0 * (rMax - rMin);
                    const nextR1 = rMin + fR1 * (rMax - rMin);
                    const nextX0 = xMin + fX0 * (xMax - xMin);
                    const nextX1 = xMin + fX1 * (xMax - xMin);
                    if (nextR1 - nextR0 > 1e-4 && nextX1 - nextX0 > 1e-3) {
                      setRRange([nextR0, nextR1]);
                      setXRange([nextX0, nextX1]);
                    }
                  }
                }
                setBifSelBox(null);
              }}
              onPointerLeave={() => {
                if (bifDragRef.current.active) {
                  bifDragRef.current.active = false;
                  setBifSelBox(null);
                }
              }}
            >
              <canvas ref={bifCanvasRef} className="sim-canvas" />
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
