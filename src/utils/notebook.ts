export type LabModuleId = 'chaos' | 'fluid' | 'ai_materials';

export type MetricValue = number | string | boolean;

export interface NotebookSnapshot {
  id: string;
  createdAt: string;
  module: LabModuleId;
  title: string;
  subtitle: string;
  parameters: Record<string, MetricValue>;
  metrics: Record<string, MetricValue>;
  notes: string;
}

export interface NotebookSnapshotDraft {
  module: LabModuleId;
  title: string;
  subtitle: string;
  parameters: Record<string, MetricValue>;
  metrics: Record<string, MetricValue>;
  notes?: string;
}

const STORAGE_KEY = 'comp_physics_lab_notebook_v2';
const MAX_ENTRIES = 60;

export function moduleDisplayName(module: LabModuleId): string {
  if (module === 'chaos') return 'Chaotic Systems';
  if (module === 'fluid') return 'Fluid Dynamics (2D CFD)';
  return 'AI Energy & Materials';
}

export function loadNotebookEntries(): NotebookSnapshot[] {
  try {
    if (typeof window === 'undefined' || !window.localStorage) return [];
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed.filter(
      (item): item is NotebookSnapshot =>
        Boolean(item) &&
        typeof item.id === 'string' &&
        typeof item.title === 'string' &&
        typeof item.module === 'string',
    );
  } catch {
    return [];
  }
}

export function saveNotebookEntries(entries: readonly NotebookSnapshot[]): void {
  try {
    if (typeof window === 'undefined' || !window.localStorage) return;
    const trimmed = entries.slice(0, MAX_ENTRIES);
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(trimmed));
  } catch {
    // Ignore storage quota / privacy mode errors gracefully
  }
}

export function createSnapshotFromDraft(
  draft: NotebookSnapshotDraft,
): NotebookSnapshot {
  const id = `run-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
  return {
    id,
    createdAt: new Date().toISOString(),
    module: draft.module,
    title: draft.title,
    subtitle: draft.subtitle,
    parameters: draft.parameters,
    metrics: draft.metrics,
    notes: draft.notes ?? '',
  };
}

function formatValue(val: MetricValue | undefined): string {
  if (val === undefined) return '—';
  if (typeof val === 'number') {
    if (!Number.isFinite(val)) return '—';
    if (Math.abs(val) !== 0 && (Math.abs(val) < 1e-3 || Math.abs(val) >= 1e5)) {
      return val.toExponential(3);
    }
    return Number.isInteger(val) ? String(val) : val.toFixed(4);
  }
  if (typeof val === 'boolean') return val ? 'Enabled' : 'Disabled';
  return val;
}

export function buildLabReportMarkdown(
  entries: readonly NotebookSnapshot[],
  comparePair?: [NotebookSnapshot, NotebookSnapshot] | null,
): string {
  const lines: string[] = [
    '# Computational Physics Lab — Experiment Report',
    '',
    `Generated: ${new Date().toISOString()}`,
    `Total Recorded Runs: ${entries.length}`,
    '',
  ];

  if (comparePair) {
    const [a, b] = comparePair;
    lines.push('## Side-by-Side Run Comparison');
    lines.push('');
    lines.push(`- **Run A**: ${a.title} (${moduleDisplayName(a.module)}, ${a.createdAt})`);
    lines.push(`- **Run B**: ${b.title} (${moduleDisplayName(b.module)}, ${b.createdAt})`);
    lines.push('');
    lines.push('| Metric / Parameter | Run A | Run B | Δ (B - A) |');
    lines.push('| --- | --- | --- | --- |');

    const keys = Array.from(
      new Set([
        ...Object.keys(a.metrics),
        ...Object.keys(b.metrics),
        ...Object.keys(a.parameters),
        ...Object.keys(b.parameters),
      ]),
    );
    for (const k of keys) {
      const va = a.metrics[k] ?? a.parameters[k];
      const vb = b.metrics[k] ?? b.parameters[k];
      let deltaStr = '—';
      if (typeof va === 'number' && typeof vb === 'number' && Number.isFinite(va) && Number.isFinite(vb)) {
        const d = vb - va;
        deltaStr = (d >= 0 ? '+' : '') + formatValue(d);
      }
      lines.push(`| ${k} | ${formatValue(va)} | ${formatValue(vb)} | ${deltaStr} |`);
    }
    lines.push('');
  }

  lines.push('## Recorded Snapshots');
  lines.push('');

  for (const entry of entries) {
    lines.push(`### ${entry.title}`);
    lines.push(`- **Module**: ${moduleDisplayName(entry.module)}`);
    lines.push(`- **Timestamp**: ${entry.createdAt}`);
    if (entry.subtitle) {
      lines.push(`- **Configuration**: ${entry.subtitle}`);
    }
    if (entry.notes.trim()) {
      lines.push(`- **Lab Notes**: ${entry.notes.trim()}`);
    }
    lines.push('');
    lines.push('#### Parameters');
    for (const [k, v] of Object.entries(entry.parameters)) {
      lines.push(`- **${k}**: ${formatValue(v)}`);
    }
    lines.push('');
    lines.push('#### Observed Metrics');
    for (const [k, v] of Object.entries(entry.metrics)) {
      lines.push(`- **${k}**: ${formatValue(v)}`);
    }
    lines.push('');
    lines.push('---');
    lines.push('');
  }

  return lines.join('\n');
}
