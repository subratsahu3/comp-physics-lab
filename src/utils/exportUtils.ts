/**
 * Self-contained browser export and HiDPI canvas utilities.
 * Zero external network calls.
 */

export function syncCanvasDPR(
  canvas: HTMLCanvasElement,
  cssWidth: number,
  cssHeight: number,
): CanvasRenderingContext2D | null {
  const dpr = Math.max(1, Math.min(window.devicePixelRatio || 1, 3));
  const w = Math.max(1, Math.floor(cssWidth));
  const h = Math.max(1, Math.floor(cssHeight));
  const targetW = Math.floor(w * dpr);
  const targetH = Math.floor(h * dpr);

  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }

  const ctx = canvas.getContext('2d');
  if (!ctx) return null;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return ctx;
}

function triggerDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function exportTelemetryCSV<T extends Record<string, unknown>>(
  filename: string,
  rows: readonly T[],
): void {
  if (rows.length === 0) return;
  const headers = Object.keys(rows[0]);
  const lines = [headers.join(',')];
  for (const row of rows) {
    const vals = headers.map((h) => {
      const v = row[h];
      if (v === undefined || v === null) return '';
      if (typeof v === 'number') return Number.isFinite(v) ? v.toString() : '0';
      const s = String(v).replace(/"/g, '""');
      return s.includes(',') ? `"${s}"` : s;
    });
    lines.push(vals.join(','));
  }
  const blob = new Blob([lines.join('\n')], {
    type: 'text/csv;charset=utf-8;',
  });
  triggerDownload(blob, filename);
}

export function exportTelemetryJSON(filename: string, data: unknown): void {
  const blob = new Blob([JSON.stringify(data, null, 2)], {
    type: 'application/json;charset=utf-8;',
  });
  triggerDownload(blob, filename);
}

export function exportMarkdown(filename: string, markdown: string): void {
  const blob = new Blob([markdown], {
    type: 'text/markdown;charset=utf-8;',
  });
  triggerDownload(blob, filename);
}

export function exportCanvasPNG(
  canvas: HTMLCanvasElement | null,
  filename: string,
): void {
  if (!canvas) return;
  canvas.toBlob((blob) => {
    if (blob) triggerDownload(blob, filename);
  }, 'image/png');
}
