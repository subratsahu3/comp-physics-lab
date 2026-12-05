import { describe, expect, it } from 'vitest';
import {
  buildLabReportMarkdown,
  createSnapshotFromDraft,
} from './notebook';

describe('Lab Notebook Utilities (src/utils/notebook.ts)', () => {
  it('builds Markdown lab report with side-by-side run comparison deltas', () => {
    const runA = createSnapshotFromDraft({
      module: 'chaos',
      title: 'Lorenz ρ=28',
      subtitle: 'sigma=10, rho=28',
      parameters: { rho: 28 },
      metrics: { lyapunovMax: 0.89 },
      notes: 'Baseline strange attractor',
    });
    const runB = createSnapshotFromDraft({
      module: 'chaos',
      title: 'Lorenz ρ=35',
      subtitle: 'sigma=10, rho=35',
      parameters: { rho: 35 },
      metrics: { lyapunovMax: 1.05 },
      notes: 'Higher Rayleigh number',
    });

    const md = buildLabReportMarkdown([runB, runA], [runA, runB]);
    expect(md).toContain('# Computational Physics Lab — Experiment Report');
    expect(md).toContain('## Side-by-Side Run Comparison');
    expect(md).toContain('Lorenz ρ=28');
    expect(md).toContain('Lorenz ρ=35');
    expect(md).toContain('Baseline strange attractor');
  });
});
