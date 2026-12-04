import React, { useState } from 'react';
import { Activity, Cpu, ShieldCheck, Waves, Wind } from 'lucide-react';
import { ErrorBoundary } from './components/ErrorBoundary';
import { ChaoticSystemsModule } from './modules/ChaoticSystemsModule';
import { FluidDynamicsModule } from './modules/FluidDynamicsModule';
import { AiMaterialsModule } from './modules/AiMaterialsModule';

type LabTab = 'chaos' | 'fluid' | 'ai_materials';

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<LabTab>('chaos');
  const [resetKey, setResetKey] = useState(0);

  return (
    <div className="app-shell">
      <header className="app-header">
        <div className="brand">
          <div className="brand-icon">
            <Activity size={22} />
          </div>
          <div>
            <h1>Computational Physics Lab</h1>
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

        <div className="status-pill" title="Zero external runtime APIs · NaN/Inf guarded">
          <ShieldCheck size={14} />
          24/7 Local Runtime
        </div>
      </header>

      <main>
        <ErrorBoundary
          key={`${activeTab}-${resetKey}`}
          onReset={() => setResetKey((k) => k + 1)}
        >
          {activeTab === 'chaos' && <ChaoticSystemsModule />}
          {activeTab === 'fluid' && <FluidDynamicsModule />}
          {activeTab === 'ai_materials' && <AiMaterialsModule />}
        </ErrorBoundary>
      </main>
    </div>
  );
};

export default App;
