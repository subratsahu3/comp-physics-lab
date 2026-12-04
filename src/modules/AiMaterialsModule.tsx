import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Atom,
  BrainCircuit,
  Download,
  FileJson,
  Image as ImageIcon,
  Pause,
  Play,
  RotateCcw,
} from 'lucide-react';
import {
  CRYSTAL_PRESETS,
  DEFAULT_MD_PARAMS,
  DEFAULT_PINN_PARAMS,
  MdParams,
  MdSimulation,
  PinnParams,
  PinnProblemType,
  PinnState,
  createMdSimulation,
  createPinnState,
  evaluatePinnCurve,
  predictCrystalProperties,
  stepMdSimulation,
  stepPinnTraining,
} from '../physics/aiMaterials';
import { MiniChart } from '../components/MiniChart';
import {
  exportCanvasPNG,
  exportTelemetryCSV,
  exportTelemetryJSON,
  syncCanvasDPR,
} from '../utils/exportUtils';

type AiSubView = 'pinn' | 'md_crystal';

export const AiMaterialsModule: React.FC = () => {
  const [subView, setSubView] = useState<AiSubView>('pinn');

  // --- PART A: PINN State ---
  const [pinnParams, setPinnParams] = useState<PinnParams>(DEFAULT_PINN_PARAMS);
  const [pinnRunning, setPinnRunning] = useState(true);
  const pinnRef = useRef<PinnState>(createPinnState(DEFAULT_PINN_PARAMS));
  const pinnParamsRef = useRef<PinnParams>(pinnParams);
  pinnParamsRef.current = pinnParams;
  const [pinnSnap, setPinnSnap] = useState({
    epoch: 0,
    totalLoss: 1.0,
    pdeLoss: 0.5,
    bcDataLoss: 0.5,
    lossHistory: pinnRef.current.lossHistory,
    evalCurve: evaluatePinnCurve(pinnRef.current, DEFAULT_PINN_PARAMS, 80),
  });

  const resetPinn = useCallback((next?: PinnParams) => {
    const p = next ?? pinnParamsRef.current;
    pinnRef.current = createPinnState(p);
    setPinnSnap({
      epoch: 0,
      totalLoss: pinnRef.current.lastTotalLoss,
      pdeLoss: pinnRef.current.lastPdeLoss,
      bcDataLoss: pinnRef.current.lastBcDataLoss,
      lossHistory: [],
      evalCurve: evaluatePinnCurve(pinnRef.current, p, 80),
    });
  }, []);

  // --- PART B: 2D LJ MD + Crystal Predictor State ---
  const [mdParams, setMdParams] = useState<MdParams>(DEFAULT_MD_PARAMS);
  const [mdRunning, setMdRunning] = useState(true);
  const mdRef = useRef<MdSimulation>(createMdSimulation(DEFAULT_MD_PARAMS, 8, 8));
  const mdParamsRef = useRef<MdParams>(mdParams);
  mdParamsRef.current = mdParams;
  const mdCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const mdBoxRef = useRef<HTMLDivElement | null>(null);

  const [mdSnap, setMdSnap] = useState({
    stepCount: 0,
    time: 0,
    kinetic: mdRef.current.kinetic,
    potential: mdRef.current.potential,
    totalEnergy: mdRef.current.totalEnergy,
    initialTotalEnergy: mdRef.current.initialTotalEnergy,
    temperature: mdRef.current.temperature,
    msd: mdRef.current.msd,
    telemetry: mdRef.current.telemetry,
    rdfCenters: Array.from(mdRef.current.rdfCenters),
    rdfBins: Array.from(mdRef.current.rdfBins),
  });

  const [presetId, setPresetId] = useState<string>('GaN');
  const [latticeA, setLatticeA] = useState<number>(3.19);
  const [deltaChi, setDeltaChi] = useState<number>(1.23);
  const [avgMass, setAvgMass] = useState<number>(41.86);

  const selectCrystalPreset = (id: string) => {
    const found = CRYSTAL_PRESETS.find((c) => c.id === id) ?? CRYSTAL_PRESETS[0];
    setPresetId(found.id);
    setLatticeA(found.eqLatticeA);
    setDeltaChi(found.deltaChi);
    setAvgMass(found.avgMass);
  };

  const crystalPred = useMemo(
    () =>
      predictCrystalProperties({
        presetId,
        latticeA,
        deltaChi,
        avgMass,
      }),
    [presetId, latticeA, deltaChi, avgMass],
  );

  const resetMd = useCallback((next?: MdParams) => {
    const p = next ?? mdParamsRef.current;
    mdRef.current = createMdSimulation(p, 8, 8);
    setMdSnap({
      stepCount: 0,
      time: 0,
      kinetic: mdRef.current.kinetic,
      potential: mdRef.current.potential,
      totalEnergy: mdRef.current.totalEnergy,
      initialTotalEnergy: mdRef.current.initialTotalEnergy,
      temperature: mdRef.current.temperature,
      msd: mdRef.current.msd,
      telemetry: mdRef.current.telemetry.slice(),
      rdfCenters: Array.from(mdRef.current.rdfCenters),
      rdfBins: Array.from(mdRef.current.rdfBins),
    });
  }, []);

  const drawMdBox = useCallback((sim: MdSimulation) => {
    const canvas = mdCanvasRef.current;
    const box = mdBoxRef.current;
    if (!canvas || !box) return;

    const w = box.clientWidth || 540;
    const h = 340;
    const ctx = syncCanvasDPR(canvas, w, h);
    if (!ctx) return;

    ctx.fillStyle = '#050811';
    ctx.fillRect(0, 0, w, h);

    const pad = 18;
    const drawW = w - pad * 2;
    const drawH = h - pad * 2;
    const scale = Math.min(drawW / sim.lx, drawH / sim.ly);
    const ox = (w - sim.lx * scale) * 0.5;
    const oy = (h - sim.ly * scale) * 0.5;

    ctx.strokeStyle = '#1e2d4a';
    ctx.lineWidth = 1.5;
    ctx.strokeRect(ox, oy, sim.lx * scale, sim.ly * scale);

    // Draw subtle nearest-neighbor bonds (crystal lattice visual cue)
    const bondCut2 = 1.45 * 1.45;
    const halfLx = sim.lx * 0.5;
    const halfLy = sim.ly * 0.5;
    ctx.strokeStyle = 'rgba(59, 130, 246, 0.24)';
    ctx.lineWidth = 1;
    for (let i = 0; i < sim.nAtoms; i++) {
      for (let j = i + 1; j < sim.nAtoms; j++) {
        const dx = sim.x[i] - sim.x[j];
        const dy = sim.y[i] - sim.y[j];
        if (Math.abs(dx) > halfLx || Math.abs(dy) > halfLy) continue;
        if (dx * dx + dy * dy < bondCut2) {
          ctx.beginPath();
          ctx.moveTo(ox + sim.x[i] * scale, oy + sim.y[i] * scale);
          ctx.lineTo(ox + sim.x[j] * scale, oy + sim.y[j] * scale);
          ctx.stroke();
        }
      }
    }

    // Draw atoms colored by kinetic speed
    const radius = Math.max(5, Math.min(11, 0.36 * scale));
    for (let i = 0; i < sim.nAtoms; i++) {
      const px = ox + sim.x[i] * scale;
      const py = oy + sim.y[i] * scale;
      const speed = Math.hypot(sim.vx[i], sim.vy[i]);
      const hot = Math.min(1, speed / 1.8);
      const r = Math.round(34 + 215 * hot);
      const g = Math.round(211 - 125 * hot * hot);
      const b = Math.round(238 - 180 * hot);

      ctx.fillStyle = `rgb(${r},${g},${b})`;
      ctx.beginPath();
      ctx.arc(px, py, radius, 0, Math.PI * 2);
      ctx.fill();

      ctx.strokeStyle = 'rgba(255,255,255,0.28)';
      ctx.lineWidth = 1;
      ctx.stroke();
    }
  }, []);

  // Animation loop for whichever subView is active
  useEffect(() => {
    let rafId = 0;
    let tick = 0;
    const loop = () => {
      if (subView === 'pinn') {
        if (pinnRunning && pinnRef.current.epoch < 20000) {
          stepPinnTraining(pinnRef.current, pinnParamsRef.current, 4);
        }
        tick += 1;
        if (tick % 3 === 0 || !pinnRunning) {
          const st = pinnRef.current;
          setPinnSnap({
            epoch: st.epoch,
            totalLoss: st.lastTotalLoss,
            pdeLoss: st.lastPdeLoss,
            bcDataLoss: st.lastBcDataLoss,
            lossHistory: st.lossHistory.slice(),
            evalCurve: evaluatePinnCurve(st, pinnParamsRef.current, 80),
          });
        }
      } else {
        if (mdRunning) {
          stepMdSimulation(mdRef.current, mdParamsRef.current, 5);
        }
        drawMdBox(mdRef.current);
        tick += 1;
        if (tick % 4 === 0 || !mdRunning) {
          const s = mdRef.current;
          setMdSnap({
            stepCount: s.stepCount,
            time: s.time,
            kinetic: s.kinetic,
            potential: s.potential,
            totalEnergy: s.totalEnergy,
            initialTotalEnergy: s.initialTotalEnergy,
            temperature: s.temperature,
            msd: s.msd,
            telemetry: s.telemetry.slice(),
            rdfCenters: Array.from(s.rdfCenters),
            rdfBins: Array.from(s.rdfBins),
          });
        }
      }
      rafId = requestAnimationFrame(loop);
    };
    rafId = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(rafId);
  }, [subView, pinnRunning, mdRunning, drawMdBox]);

  const pinnCurveSeries = useMemo(() => {
    const { x, predicted, exact } = pinnSnap.evalCurve;
    const predPts: { x: number; y: number }[] = [];
    const exactPts: { x: number; y: number }[] = [];
    for (let i = 0; i < x.length; i++) {
      predPts.push({ x: x[i], y: predicted[i] });
      exactPts.push({ x: x[i], y: exact[i] });
    }
    return [
      { label: 'Exact Solution', color: '#10b981', data: exactPts, dashed: true },
      { label: 'PINN Surrogate', color: '#22d3ee', data: predPts },
    ];
  }, [pinnSnap.evalCurve]);

  const pinnLossSeries = useMemo(
    () => [
      {
        label: 'Total Loss',
        color: '#f59e0b',
        data: pinnSnap.lossHistory.map((h) => ({ x: h.epoch, y: h.totalLoss })),
      },
      {
        label: 'PDE / Force Loss',
        color: '#a78bfa',
        data: pinnSnap.lossHistory.map((h) => ({ x: h.epoch, y: h.pdeLoss })),
      },
    ],
    [pinnSnap.lossHistory],
  );

  const mdEnergySeries = useMemo(
    () => [
      {
        label: 'Total E',
        color: '#10b981',
        data: mdSnap.telemetry.map((t) => ({ x: t.time, y: t.total })),
      },
      {
        label: 'Potential U',
        color: '#3b82f6',
        data: mdSnap.telemetry.map((t) => ({ x: t.time, y: t.potential })),
      },
      {
        label: 'Kinetic K',
        color: '#f59e0b',
        data: mdSnap.telemetry.map((t) => ({ x: t.time, y: t.kinetic })),
      },
    ],
    [mdSnap.telemetry],
  );

  const rdfSeries = useMemo(
    () => [
      {
        label: 'g(r)',
        color: '#22d3ee',
        data: mdSnap.rdfCenters.map((r, i) => ({ x: r, y: mdSnap.rdfBins[i] })),
      },
    ],
    [mdSnap.rdfCenters, mdSnap.rdfBins],
  );

  const strainSweepSeries = useMemo(
    () => [
      {
        label: 'Bandgap Eg (eV)',
        color: '#22d3ee',
        data: crystalPred.sweepLattice.map((a, i) => ({
          x: a,
          y: crystalPred.sweepBandgap[i],
        })),
      },
      {
        label: 'Formation ΔHf (eV/at)',
        color: '#f43f5e',
        data: crystalPred.sweepLattice.map((a, i) => ({
          x: a,
          y: crystalPred.sweepFormationE[i],
        })),
      },
    ],
    [crystalPred],
  );

  const mdEnergyDrift =
    Math.abs(mdSnap.totalEnergy - mdSnap.initialTotalEnergy) /
    Math.max(Math.abs(mdSnap.initialTotalEnergy), 1e-6);

  return (
    <div className="control-stack">
      {/* Sub-mode switcher */}
      <div className="panel" style={{ padding: '10px 14px' }}>
        <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', justifyContent: 'space-between', gap: 10 }}>
          <div className="btn-row">
            <button
              type="button"
              className={`nav-tab ${subView === 'pinn' ? 'active' : ''}`}
              onClick={() => setSubView('pinn')}
            >
              <BrainCircuit size={16} />
              Part A: Live Browser PINN / MLP Surrogate
            </button>
            <button
              type="button"
              className={`nav-tab ${subView === 'md_crystal' ? 'active' : ''}`}
              onClick={() => setSubView('md_crystal')}
            >
              <Atom size={16} />
              Part B: 2D LJ Crystal MD & Material Predictor
            </button>
          </div>
          <span className="hint-text">
            100% client-side analytical backpropagation + Adam & Velocity-Verlet MD
          </span>
        </div>
      </div>

      {subView === 'pinn' ? (
        <div className="module-grid">
          <aside className="panel control-stack">
            <div className="panel-title">
              <span>PINN Architecture (1 → 24 → 24 → 1)</span>
            </div>

            <div className="segmented">
              <button
                type="button"
                className={`seg-btn ${pinnParams.problem === 'heat_conduction' ? 'active' : ''}`}
                onClick={() => {
                  const next: PinnParams = {
                    ...pinnParams,
                    problem: 'heat_conduction' as PinnProblemType,
                  };
                  setPinnParams(next);
                  resetPinn(next);
                }}
              >
                Nonlinear Heat PDE
              </button>
              <button
                type="button"
                className={`seg-btn ${pinnParams.problem === 'morse_potential' ? 'active' : ''}`}
                onClick={() => {
                  const next: PinnParams = {
                    ...pinnParams,
                    problem: 'morse_potential' as PinnProblemType,
                  };
                  setPinnParams(next);
                  resetPinn(next);
                }}
              >
                Morse PES + Force
              </button>
            </div>

            <div className="btn-row">
              <button
                type="button"
                className="btn btn-primary"
                onClick={() => setPinnRunning((r) => !r)}
              >
                {pinnRunning ? <Pause size={15} /> : <Play size={15} />}
                {pinnRunning ? 'Pause Training' : 'Resume Training'}
              </button>
              <button type="button" className="btn" onClick={() => resetPinn()}>
                <RotateCcw size={15} />
                Re-init Weights
              </button>
            </div>

            <div className="divider" />

            <div className="slider-field">
              <div className="slider-label">
                <span>Adam Learning Rate η</span>
                <span className="slider-val">{pinnParams.learningRate.toFixed(4)}</span>
              </div>
              <input
                type="range"
                min={0.001}
                max={0.02}
                step={0.001}
                value={pinnParams.learningRate}
                onChange={(e) =>
                  setPinnParams((p) => ({
                    ...p,
                    learningRate: Number(e.target.value),
                  }))
                }
              />
            </div>

            <div className="slider-field">
              <div className="slider-label">
                <span>
                  {pinnParams.problem === 'heat_conduction'
                    ? 'Conductivity Nonlinearity α'
                    : 'Morse Stiffness a'}
                </span>
                <span className="slider-val">{pinnParams.nonlinearity.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0.1}
                max={2.5}
                step={0.1}
                value={pinnParams.nonlinearity}
                onChange={(e) =>
                  setPinnParams((p) => ({
                    ...p,
                    nonlinearity: Number(e.target.value),
                  }))
                }
              />
            </div>

            <div className="slider-field">
              <div className="slider-label">
                <span>
                  {pinnParams.problem === 'heat_conduction'
                    ? 'Heat Source Q₀'
                    : 'Well Depth D_e'}
                </span>
                <span className="slider-val">{pinnParams.sourceStrength.toFixed(1)}</span>
              </div>
              <input
                type="range"
                min={1.0}
                max={10.0}
                step={0.5}
                value={pinnParams.sourceStrength}
                onChange={(e) =>
                  setPinnParams((p) => ({
                    ...p,
                    sourceStrength: Number(e.target.value),
                  }))
                }
              />
            </div>

            <div className="slider-field">
              <div className="slider-label">
                <span>Physics Loss Weight λ_PDE</span>
                <span className="slider-val">{pinnParams.pdeWeight.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0.05}
                max={1.5}
                step={0.05}
                value={pinnParams.pdeWeight}
                onChange={(e) =>
                  setPinnParams((p) => ({
                    ...p,
                    pdeWeight: Number(e.target.value),
                  }))
                }
              />
            </div>

            <p className="hint-text" style={{ margin: 0 }}>
              {pinnParams.problem === 'heat_conduction'
                ? 'Solves −d/dx((1 + αu) du/dx) = Q₀ sin(πx) with u(0)=0.2, u(1)=0.8 via collocation PDE residual + Kirchhoff exact comparison.'
                : 'Learns anharmonic Morse potential V(r) simultaneously matching energy and analytical atomic force F = −dV/dr.'}
            </p>

            <div className="divider" />

            <div className="btn-row">
              <button
                type="button"
                className="btn btn-sm"
                onClick={() =>
                  exportTelemetryCSV(
                    `pinn-${pinnParams.problem}-loss.csv`,
                    pinnSnap.lossHistory.map((h) => ({ ...h })),
                  )
                }
              >
                <Download size={13} />
                Loss CSV
              </button>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() =>
                  exportTelemetryJSON(`pinn-${pinnParams.problem}.json`, {
                    params: pinnParams,
                    epoch: pinnSnap.epoch,
                    lossHistory: pinnSnap.lossHistory,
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
                <div className="metric-label">Adam Epoch</div>
                <div className="metric-value">{pinnSnap.epoch}</div>
              </div>
              <div className="metric-card">
                <div className="metric-label">Total Loss</div>
                <div className="metric-value" style={{ color: '#f59e0b' }}>
                  {pinnSnap.totalLoss.toExponential(3)}
                </div>
              </div>
              <div className="metric-card">
                <div className="metric-label">PDE / Force Residual</div>
                <div className="metric-value" style={{ color: '#a78bfa' }}>
                  {pinnSnap.pdeLoss.toExponential(3)}
                </div>
              </div>
              <div className="metric-card">
                <div className="metric-label">BC / Energy MSE</div>
                <div className="metric-value" style={{ color: '#22d3ee' }}>
                  {pinnSnap.bcDataLoss.toExponential(3)}
                </div>
              </div>
            </div>

            <MiniChart
              title={
                pinnParams.problem === 'heat_conduction'
                  ? 'Temperature Profile u(x): PINN Neural Surrogate vs Exact Kirchhoff Solution'
                  : 'Anharmonic Morse Potential V(r): Force-Matched Surrogate vs Exact'
              }
              series={pinnCurveSeries}
              xLabel={pinnParams.problem === 'heat_conduction' ? 'x' : 'r (σ)'}
              height={290}
            />

            <MiniChart
              title="Live Adam Optimizer Convergence (Log₁₀ MSE Loss)"
              series={pinnLossSeries}
              xLabel="Epoch"
              logY
              height={200}
            />
          </div>
        </div>
      ) : (
        <div className="module-grid">
          <aside className="panel control-stack">
            <div className="panel-title">
              <span>2D Lennard-Jones Crystal MD</span>
            </div>

            <div className="btn-row">
              <button
                type="button"
                className="btn btn-primary"
                onClick={() => setMdRunning((r) => !r)}
              >
                {mdRunning ? <Pause size={15} /> : <Play size={15} />}
                {mdRunning ? 'Pause' : 'Play'}
              </button>
              <button type="button" className="btn" onClick={() => resetMd()}>
                <RotateCcw size={15} />
                Reset Lattice
              </button>
            </div>

            <label className="toggle-row">
              <span>Berendsen Thermostat (NVT)</span>
              <input
                type="checkbox"
                checked={mdParams.thermostatEnabled}
                onChange={(e) =>
                  setMdParams((p) => ({
                    ...p,
                    thermostatEnabled: e.target.checked,
                  }))
                }
              />
            </label>

            <div className="slider-field">
              <div className="slider-label">
                <span>Target Temperature T*</span>
                <span className="slider-val">{mdParams.targetTemp.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0.04}
                max={1.8}
                step={0.02}
                value={mdParams.targetTemp}
                onChange={(e) =>
                  setMdParams((p) => ({
                    ...p,
                    targetTemp: Number(e.target.value),
                  }))
                }
              />
            </div>

            <div className="slider-field">
              <div className="slider-label">
                <span>Lattice Spacing Scale</span>
                <span className="slider-val">{mdParams.latticeScale.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0.96}
                max={1.25}
                step={0.01}
                value={mdParams.latticeScale}
                onChange={(e) => {
                  const next = { ...mdParams, latticeScale: Number(e.target.value) };
                  setMdParams(next);
                  resetMd(next);
                }}
              />
            </div>

            <div className="divider" />
            <div className="panel-title" style={{ marginBottom: 4 }}>
              <span>Crystal Material Property Predictor</span>
            </div>

            <select
              value={presetId}
              onChange={(e) => selectCrystalPreset(e.target.value)}
            >
              {CRYSTAL_PRESETS.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.formula} — {c.structure}
                </option>
              ))}
            </select>

            <div className="slider-field">
              <div className="slider-label">
                <span>Lattice Constant a (Å)</span>
                <span className="slider-val">{latticeA.toFixed(2)} Å</span>
              </div>
              <input
                type="range"
                min={2.8}
                max={6.9}
                step={0.02}
                value={latticeA}
                onChange={(e) => setLatticeA(Number(e.target.value))}
              />
            </div>

            <div className="slider-field">
              <div className="slider-label">
                <span>Electronegativity Contrast Δχ</span>
                <span className="slider-val">{deltaChi.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0}
                max={2.4}
                step={0.05}
                value={deltaChi}
                onChange={(e) => setDeltaChi(Number(e.target.value))}
              />
            </div>

            <div className="slider-field">
              <div className="slider-label">
                <span>Mean Atomic Mass M̄ (amu)</span>
                <span className="slider-val">{avgMass.toFixed(1)}</span>
              </div>
              <input
                type="range"
                min={14}
                max={160}
                step={1}
                value={avgMass}
                onChange={(e) => setAvgMass(Number(e.target.value))}
              />
            </div>

            <div className="btn-row">
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => exportCanvasPNG(mdCanvasRef.current, 'lj-crystal-md.png')}
              >
                <ImageIcon size={13} />
                PNG
              </button>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() =>
                  exportTelemetryCSV(
                    'lj-md-telemetry.csv',
                    mdSnap.telemetry.map((t) => ({ ...t })),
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
                  exportTelemetryJSON('lj-md-crystal.json', {
                    mdParams,
                    mdTelemetry: mdSnap.telemetry,
                    crystalInput: { presetId, latticeA, deltaChi, avgMass },
                    crystalPrediction: crystalPred,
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
                <div className="metric-label">MD Temp T* / Ensemble</div>
                <div className="metric-value">
                  {mdSnap.temperature.toFixed(3)} (
                  {mdParams.thermostatEnabled ? 'NVT' : 'NVE'})
                </div>
              </div>
              <div className="metric-card">
                <div className="metric-label">Total Energy & Drift</div>
                <div className="metric-value" style={{ color: '#10b981' }}>
                  {mdSnap.totalEnergy.toFixed(2)} (
                  {(mdEnergyDrift * 100).toExponential(1)}%)
                </div>
              </div>
              <div className="metric-card">
                <div className="metric-label">MSD ⟨Δr²⟩</div>
                <div className="metric-value">{mdSnap.msd.toFixed(3)} σ²</div>
              </div>
              <div className="metric-card">
                <div className="metric-label">Predicted ΔH_f</div>
                <div className="metric-value" style={{ color: '#22d3ee' }}>
                  {crystalPred.formationEnergyEv.toFixed(2)} eV/at
                </div>
              </div>
              <div className="metric-card">
                <div className="metric-label">Predicted E_g / κ_L</div>
                <div className="metric-value" style={{ color: '#f59e0b' }}>
                  {crystalPred.bandgapEv.toFixed(2)} eV |{' '}
                  {crystalPred.thermalConductivityWmk.toFixed(1)} W/m·K
                </div>
              </div>
            </div>

            <div className="charts-split">
              <div ref={mdBoxRef} className="canvas-frame" style={{ height: 340 }}>
                <canvas ref={mdCanvasRef} className="sim-canvas" />
              </div>
              <MiniChart
                title="Radial Distribution Function g(r) — Crystal Peaks vs Melt"
                series={rdfSeries}
                xLabel="r (σ)"
                height={340}
              />
            </div>

            <div className="charts-split">
              <MiniChart
                title="MD Energy Partition (Kinetic, Potential, Total)"
                series={mdEnergySeries}
                xLabel="Time (LJ)"
                zeroLine
                height={185}
              />
              <MiniChart
                title={`Lattice Strain Sweep (${presetId}, ε = ${crystalPred.strainPct.toFixed(1)}%)`}
                series={strainSweepSeries}
                xLabel="Lattice a (Å)"
                zeroLine
                height={185}
              />
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
