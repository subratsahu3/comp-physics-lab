import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Activity,
  BookOpen,
  Camera,
  Cpu,
  ExternalLink,
  ShieldCheck,
  Waves,
  Wind,
} from 'lucide-react';
import { ErrorBoundary } from './components/ErrorBoundary';
import { LabNotebookDrawer } from './components/LabNotebookDrawer';
import { ChaoticSystemsModule } from './modules/ChaoticSystemsModule';
import { FluidDynamicsModule } from './modules/FluidDynamicsModule';
import { AiMaterialsModule } from './modules/AiMaterialsModule';
import {
  LabModuleId,
  NotebookSnapshot,
  NotebookSnapshotDraft,
  createSnapshotFromDraft,
  loadNotebookEntries,
  saveNotebookEntries,
} from './utils/notebook';

const SISTER_LABS = [
  {
    id: 'quantum',
    label: 'Quantum',
    url: 'https://subratsahu3.github.io/quantum-matter-lab/',
    active: false,
  },
  {
    id: 'astro',
    label: 'Astro',
    url: 'https://subratsahu3.github.io/astro-gravity-lab/',
    active: false,
  },
  {
    id: 'applied',
    label: 'Applied',
    url: 'https://subratsahu3.github.io/applied-physics-lab/',
    active: false,
  },
  {
    id: 'computational',
    label: 'Computational',
    url: 'https://subratsahu3.github.io/comp-physics-lab/',
    active: true,
  },
];

function parseModuleFromUrl(): LabModuleId {
  try {
    const params = new URLSearchParams(window.location.search);
    const raw = (params.get('module') || '').toLowerCase().trim();
    if (raw === 'fluid' || raw === 'cfd') return 'fluid';
    if (raw === 'ai_materials' || raw === 'ai' || raw === 'materials' || raw === 'pinn') {
      return 'ai_materials';
    }
    return 'chaos';
  } catch {
    return 'chaos';
  }
}

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<LabModuleId>(() => parseModuleFromUrl());
  const [resetKey, setResetKey] = useState(0);
  const [notebookOpen, setNotebookOpen] = useState(false);
  const [entries, setEntries] = useState<NotebookSnapshot[]>(() => loadNotebookEntries());
  const [captureFlash, setCaptureFlash] = useState(false);

  const snapshotProviderRef = useRef<(() => NotebookSnapshotDraft) | null>(null);

  const registerSnapshotProvider = useCallback(
    (provider: () => NotebookSnapshotDraft) => {
      snapshotProviderRef.current = provider;
    },
    [],
  );

  // Sync ?module= URL deep-link when tab changes
  useEffect(() => {
    try {
      const url = new URL(window.location.href);
      if (url.searchParams.get('module') !== activeTab) {
        url.searchParams.set('module', activeTab);
        window.history.replaceState({}, '', url.toString());
      }
    } catch {
      // Ignore history errors in restricted frames
    }
  }, [activeTab]);

  // Persist notebook entries to localStorage
  useEffect(() => {
    saveNotebookEntries(entries);
  }, [entries]);

  const handleCaptureSnapshot = useCallback((note = '') => {
    const provider = snapshotProviderRef.current;
    if (!provider) return;
    const draft = provider();
    const snap = createSnapshotFromDraft({
      ...draft,
      notes: note || draft.notes || '',
    });
    setEntries((prev) => [snap, ...prev].slice(0, 60));
    setCaptureFlash(true);
    setTimeout(() => setCaptureFlash(false), 900);
  }, []);

  return (
    <div className="app-shell">
      <div className="suite-bar" aria-label="Physics Lab Suite">
        <span className="suite-brand">PHYSICS LAB SUITE</span>
        <div className="suite-links">
          {SISTER_LABS.map((lab) => (
            <a
              key={lab.id}
              href={lab.url}
              className={`suite-pill ${lab.active ? 'active' : ''}`}
              target={lab.active ? undefined : '_blank'}
              rel={lab.active ? undefined : 'noopener noreferrer'}
              aria-current={lab.active ? 'page' : undefined}
            >
              <span>{lab.label}</span>
              {!lab.active && <ExternalLink size={11} />}
            </a>
          ))}
        </div>
        <div className="status-pill" title="Zero external runtime APIs · NaN/Inf guarded">
          <ShieldCheck size={13} />
          Zero-Dep Local Runtime
        </div>
      </div>

      <header className="app-header">
        <div className="brand">
          <div className="brand-icon">
            <Activity size={22} />
          </div>
          <div>
            <h1>Computational Physics Lab v2</h1>
            <p>
              Offline Numerical Solvers · Chaos, Lattice Boltzmann CFD &amp; PINN/MD Materials
            </p>
          </div>
        </div>

        <nav className="nav-tabs" aria-label="Simulation modules">
          <button
            type="button"
            className={`nav-tab ${activeTab === 'chaos' ? 'active' : ''}`}
            onClick={() => setActiveTab('chaos')}
          >
            <Waves size={16} />
            Chaotic Systems
          </button>
          <button
            type="button"
            className={`nav-tab ${activeTab === 'fluid' ? 'active' : ''}`}
            onClick={() => setActiveTab('fluid')}
          >
            <Wind size={16} />
            Fluid Dynamics (2D CFD)
          </button>
          <button
            type="button"
            className={`nav-tab ${activeTab === 'ai_materials' ? 'active' : ''}`}
            onClick={() => setActiveTab('ai_materials')}
          >
            <Cpu size={16} />
            AI Energy &amp; Materials
          </button>
        </nav>

        <div className="btn-row">
          <button
            type="button"
            className={`btn btn-sm ${captureFlash ? 'btn-primary' : ''}`}
            onClick={() => handleCaptureSnapshot('')}
            title="Save current solver state to Lab Notebook"
          >
            <Camera size={14} />
            {captureFlash ? 'Saved!' : 'Snapshot'}
          </button>
          <button
            type="button"
            className="btn btn-primary btn-sm"
            onClick={() => setNotebookOpen(true)}
          >
            <BookOpen size={14} />
            Notebook ({entries.length})
          </button>
        </div>
      </header>

      <main>
        <ErrorBoundary
          key={`${activeTab}-${resetKey}`}
          onReset={() => setResetKey((k) => k + 1)}
        >
          {activeTab === 'chaos' && (
            <ChaoticSystemsModule onRegisterSnapshot={registerSnapshotProvider} />
          )}
          {activeTab === 'fluid' && (
            <FluidDynamicsModule onRegisterSnapshot={registerSnapshotProvider} />
          )}
          {activeTab === 'ai_materials' && (
            <AiMaterialsModule onRegisterSnapshot={registerSnapshotProvider} />
          )}
        </ErrorBoundary>
      </main>

      <LabNotebookDrawer
        open={notebookOpen}
        onClose={() => setNotebookOpen(false)}
        entries={entries}
        onCaptureCurrent={handleCaptureSnapshot}
        onDeleteEntry={(id) =>
          setEntries((prev) => prev.filter((item) => item.id !== id))
        }
        onUpdateNote={(id, note) =>
          setEntries((prev) =>
            prev.map((item) => (item.id === id ? { ...item, notes: note } : item)),
          )
        }
        onClearAll={() => setEntries([])}
      />
    </div>
  );
};

export default App;
