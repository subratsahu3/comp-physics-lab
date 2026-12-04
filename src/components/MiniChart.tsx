import React, { useEffect, useRef } from 'react';
import { syncCanvasDPR } from '../utils/exportUtils';

export interface ChartSeries {
  label: string;
  color: string;
  data: { x: number; y: number }[];
  dashed?: boolean;
}

interface MiniChartProps {
  title: string;
  series: ChartSeries[];
  height?: number;
  xLabel?: string;
  yLabel?: string;
  logY?: boolean;
  zeroLine?: boolean;
}

export const MiniChart: React.FC<MiniChartProps> = ({
  title,
  series,
  height = 170,
  xLabel,
  yLabel,
  logY = false,
  zeroLine = false,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    const container = containerRef.current;
    if (!canvas || !container) return;

    const width = container.clientWidth || 340;
    const ctx = syncCanvasDPR(canvas, width, height);
    if (!ctx) return;

    ctx.fillStyle = '#070c17';
    ctx.fillRect(0, 0, width, height);

    const padL = 48;
    const padR = 14;
    const padT = 24;
    const padB = 24;
    const plotW = Math.max(10, width - padL - padR);
    const plotH = Math.max(10, height - padT - padB);

    // Gather bounds
    let xMin = Infinity;
    let xMax = -Infinity;
    let yMin = Infinity;
    let yMax = -Infinity;

    const mapYVal = (val: number) => {
      if (!logY) return val;
      return Math.log10(Math.max(1e-7, Math.abs(val)));
    };

    for (const s of series) {
      for (const pt of s.data) {
        if (!Number.isFinite(pt.x) || !Number.isFinite(pt.y)) continue;
        if (pt.x < xMin) xMin = pt.x;
        if (pt.x > xMax) xMax = pt.x;
        const yv = mapYVal(pt.y);
        if (yv < yMin) yMin = yv;
        if (yv > yMax) yMax = yv;
      }
    }

    if (!Number.isFinite(xMin) || xMin === xMax) {
      xMin = 0;
      xMax = 1;
    }
    if (!Number.isFinite(yMin) || !Number.isFinite(yMax)) {
      yMin = -1;
      yMax = 1;
    }
    if (Math.abs(yMax - yMin) < 1e-6) {
      yMin -= 0.5;
      yMax += 0.5;
    } else {
      const pad = (yMax - yMin) * 0.08;
      yMin -= pad;
      yMax += pad;
    }

    const toPxX = (x: number) => padL + ((x - xMin) / (xMax - xMin)) * plotW;
    const toPxY = (yRaw: number) => {
      const y = mapYVal(yRaw);
      return padT + plotH - ((y - yMin) / (yMax - yMin)) * plotH;
    };

    // Grid lines
    ctx.strokeStyle = '#162138';
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const gy = padT + (plotH * i) / 4;
      ctx.beginPath();
      ctx.moveTo(padL, gy);
      ctx.lineTo(padL + plotW, gy);
      ctx.stroke();

      const val = yMax - ((yMax - yMin) * i) / 4;
      ctx.fillStyle = '#647999';
      ctx.font = '10px ui-monospace, monospace';
      ctx.textAlign = 'right';
      ctx.fillText(
        logY ? `1e${val.toFixed(1)}` : val.toFixed(Math.abs(val) < 10 ? 2 : 0),
        padL - 5,
        gy + 3,
      );
    }

    if (zeroLine && !logY && yMin < 0 && yMax > 0) {
      const zy = toPxY(0);
      ctx.strokeStyle = '#334155';
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(padL, zy);
      ctx.lineTo(padL + plotW, zy);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Plot series
    for (const s of series) {
      if (s.data.length === 0) continue;
      ctx.strokeStyle = s.color;
      ctx.lineWidth = 1.8;
      ctx.setLineDash(s.dashed ? [5, 4] : []);
      ctx.beginPath();
      let started = false;
      for (const pt of s.data) {
        if (!Number.isFinite(pt.x) || !Number.isFinite(pt.y)) continue;
        const px = toPxX(pt.x);
        const py = toPxY(pt.y);
        if (!started) {
          ctx.moveTo(px, py);
          started = true;
        } else {
          ctx.lineTo(px, py);
        }
      }
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Header title + legend
    ctx.fillStyle = '#e6edf7';
    ctx.font = '600 11px Inter, sans-serif';
    ctx.textAlign = 'left';
    ctx.fillText(title, padL, 14);

    let lx = width - padR;
    ctx.font = '10px Inter, sans-serif';
    ctx.textAlign = 'right';
    for (let i = series.length - 1; i >= 0; i--) {
      const s = series[i];
      ctx.fillStyle = s.color;
      ctx.fillText(`● ${s.label}`, lx, 14);
      lx -= ctx.measureText(`● ${s.label}`).width + 12;
    }

    // Axis labels
    ctx.fillStyle = '#647999';
    ctx.font = '10px Inter, sans-serif';
    if (xLabel) {
      ctx.textAlign = 'right';
      ctx.fillText(xLabel, padL + plotW, height - 6);
    }
    if (yLabel) {
      ctx.textAlign = 'left';
      ctx.fillText(yLabel, 4, 14);
    }
  }, [title, series, height, xLabel, yLabel, logY, zeroLine]);

  return (
    <div ref={containerRef} className="canvas-frame" style={{ height }}>
      <canvas ref={canvasRef} className="sim-canvas" />
    </div>
  );
};
