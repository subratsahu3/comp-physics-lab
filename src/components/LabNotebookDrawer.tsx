import React, { useMemo, useState } from 'react';
import {
  BookOpen,
  Camera,
  CheckSquare,
  FileText,
  GitCompare,
  Square,
  Trash2,
  X,
} from 'lucide-react';
import {
  MetricValue,
  NotebookSnapshot,
  buildLabReportMarkdown,
  moduleDisplayName,
} from '../utils/notebook';
import { exportMarkdown } from '../utils/exportUtils';

interface LabNotebookDrawerProps {
  open: boolean;
  onClose: () => void;
  entries: NotebookSnapshot[];
  onCaptureCurrent: (note: string) => void;
  onDeleteEntry: (id: string) => void;
  onUpdateNote: (id: string, note: string) => void;
  onClearAll: () => void;
}

function formatMetric(v: MetricValue | undefined): string {
  if (v === undefined) return '—';
  if (typeof v === 'number') {
    if (!Number.isFinite(v)) return '—';
    if (Math.abs(v) !== 0 && (Math.abs(v) < 1e-3 || Math.abs(v) >= 1e5)) {
      return v.toExponential(3);
    }
    return Number.isInteger(v) ? String(v) : v.toFixed(4);
  }
  if (typeof v === 'boolean') return v ? 'Yes' : 'No';
  return v;
}

export const LabNotebookDrawer: React.FC<LabNotebookDrawerProps> = ({
  open,
  onClose,
  entries,
  onCaptureCurrent,
  onDeleteEntry,
  onUpdateNote,
  onClearAll,
}) => {
  const [draftNote, setDraftNote] = useState('');
  const [compareIds, setCompareIds] = useState<string[]>([]);

  const toggleCompare = (id: string) => {
    setCompareIds((prev) => {
      if (prev.includes(id)) return prev.filter((x) => x !== id);
      if (prev.length >= 2) return [prev[1], id];
      return [...prev, id];
    });
  };

  const comparePair = useMemo<[NotebookSnapshot, NotebookSnapshot] | null>(() => {
    if (compareIds.length !== 2) return null;
    const a = entries.find((e) => e.id === compareIds[0]);
    const b = entries.find((e) => e.id === compareIds[1]);
    return a && b ? [a, b] : null;
  }, [compareIds, entries]);

  const comparisonRows = useMemo(() => {
    if (!comparePair) return [];
    const [a, b] = comparePair;
    const keys = Array.from(
      new Set([
        ...Object.keys(a.metrics),
        ...Object.keys(b.metrics),
        ...Object.keys(a.parameters),
        ...Object.keys(b.parameters),
      ]),
    );
    return keys.map((key) => {
      const va = a.metrics[key] ?? a.parameters[key];
      const vb = b.metrics[key] ?? b.parameters[key];
      let delta: string | null = null;
      if (
        typeof va === 'number' &&
        typeof vb === 'number' &&
        Number.isFinite(va) &&
        Number.isFinite(vb)
      ) {
        const diff = vb - va;
        delta = (diff >= 0 ? '+' : '') + formatMetric(diff);
      }
      return { key, va, vb, delta };
    });
  }, [comparePair]);

  if (!open) return null;

  return (
    <div className="drawer-backdrop" onClick={onClose} role="presentation">
      <aside
        className="notebook-drawer"
        onClick={(e) => e.stopPropagation()}
        aria-label="Lab Notebook"
      >
        <div className="drawer-header">
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <BookOpen size={18} style={{ color: 'var(--accent-cyan)' }} />
            <div>
              <h2 style={{ margin: 0, fontSize: '1rem' }}>Lab Notebook</h2>
              <span className="hint-text">
                {entries.length} saved run{entries.length === 1 ? '' : 's'} · localStorage
              </span>
            </div>
          </div>
          <button type="button" className="btn btn-sm" onClick={onClose} aria-label="Close notebook">
            <X size={15} />
          </button>
        </div>

        <div className="drawer-capture">
          <textarea
            className="notebook-input"
            rows={2}
            placeholder="Optional observation note for this snapshot (e.g. 'Lorenz ρ=28 onset, St=0.21')..."
            value={draftNote}
            onChange={(e) => setDraftNote(e.target.value)}
          />
          <div className="btn-row" style={{ justifyContent: 'space-between' }}>
            <button
              type="button"
              className="btn btn-primary btn-sm"
              onClick={() => {
                onCaptureCurrent(draftNote.trim());
                setDraftNote('');
              }}
            >
              <Camera size={14} />
              Save Snapshot
            </button>
            <div className="btn-row">
              <button
                type="button"
                className="btn btn-sm"
                disabled={entries.length === 0}
                onClick={() => {
                  const md = buildLabReportMarkdown(entries, comparePair);
                  exportMarkdown(
                    `comp-physics-report-${new Date().toISOString().slice(0, 10)}.md`,
                    md,
                  );
                }}
              >
                <FileText size={14} />
                Export .MD Report
              </button>
              {entries.length > 0 && (
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => {
                    setCompareIds([]);
                    onClearAll();
                  }}
                >
                  Clear
                </button>
              )}
            </div>
          </div>
        </div>

        {comparePair && (
          <div className="compare-box">
            <div className="panel-title" style={{ marginBottom: 8 }}>
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                <GitCompare size={14} style={{ color: 'var(--accent-amber)' }} />
                Run Comparison (A vs B)
              </span>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => setCompareIds([])}
              >
                Clear Compare
              </button>
            </div>
            <div className="compare-table-wrap">
              <table className="compare-table">
                <thead>
                  <tr>
                    <th>Field</th>
                    <th>A: {comparePair[0].title.slice(0, 16)}</th>
                    <th>B: {comparePair[1].title.slice(0, 16)}</th>
                    <th>Δ (B−A)</th>
                  </tr>
                </thead>
                <tbody>
                  {comparisonRows.map((row) => (
                    <tr key={row.key}>
                      <td>{row.key}</td>
                      <td>{formatMetric(row.va)}</td>
                      <td>{formatMetric(row.vb)}</td>
                      <td style={{ color: row.delta ? 'var(--accent-cyan)' : 'var(--text-muted)' }}>
                        {row.delta ?? '—'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        <div className="drawer-list">
          {entries.length === 0 ? (
            <div className="empty-notebook">
              <p>No snapshots recorded yet.</p>
              <p className="hint-text">
                Run any simulation (Chaos, CFD, PINN, or LJ MD) and click <strong>Save Snapshot</strong> to log parameters, compare runs, and export Markdown reports.
              </p>
            </div>
          ) : (
            entries.map((entry) => {
              const selected = compareIds.includes(entry.id);
              return (
                <div
                  key={entry.id}
                  className={`notebook-card ${selected ? 'selected' : ''}`}
                >
                  <div className="notebook-card-head">
                    <div>
                      <span className="module-badge">{moduleDisplayName(entry.module)}</span>
                      <div className="notebook-card-title">{entry.title}</div>
                      <div className="hint-text">
                        {new Date(entry.createdAt).toLocaleString()} · {entry.subtitle}
                      </div>
                    </div>
                    <div className="btn-row">
                      <button
                        type="button"
                        className={`btn btn-sm ${selected ? 'btn-amber' : ''}`}
                        onClick={() => toggleCompare(entry.id)}
                        title="Select for 2-run comparison"
                      >
                        {selected ? <CheckSquare size={13} /> : <Square size={13} />}
                        Compare
                      </button>
                      <button
                        type="button"
                        className="btn btn-sm"
                        onClick={() => {
                          const md = buildLabReportMarkdown([entry], null);
                          exportMarkdown(`${entry.id}.md`, md);
                        }}
                        title="Export single run as Markdown"
                      >
                        <FileText size={13} />
                      </button>
                      <button
                        type="button"
                        className="btn btn-sm"
                        onClick={() => {
                          setCompareIds((prev) => prev.filter((x) => x !== entry.id));
                          onDeleteEntry(entry.id);
                        }}
                        title="Delete snapshot"
                      >
                        <Trash2 size={13} />
                      </button>
                    </div>
                  </div>

                  <div className="notebook-metrics-grid">
                    {Object.entries(entry.metrics).map(([k, v]) => (
                      <div key={k} className="notebook-kv">
                        <span className="notebook-k">{k}</span>
                        <span className="notebook-v">{formatMetric(v)}</span>
                      </div>
                    ))}
                  </div>

                  <input
                    type="text"
                    className="notebook-note-edit"
                    value={entry.notes}
                    placeholder="Add lab note..."
                    onChange={(e) => onUpdateNote(entry.id, e.target.value)}
                  />
                </div>
              );
            })
          )}
        </div>
      </aside>
    </div>
  );
};
