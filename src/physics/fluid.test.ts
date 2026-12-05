import { describe, expect, it } from 'vitest';
import {
  DEFAULT_FLUID_PARAMS,
  computeRelaxationTau,
  computeWakeSpectrumFFT,
  createFluidSimulation,
  paintObstacleCircle,
  sampleProbeVelocity,
  setFluidProbe,
  stepFluidSimulation,
} from './fluid';
import { hasNonFinite } from './guards';

describe('2D D2Q9 Lattice Boltzmann Solver (src/physics/fluid.ts)', () => {
  it('conserves total mass to machine precision in periodic domain with obstacle over 200 steps', () => {
    const params = {
      ...DEFAULT_FLUID_PARAMS,
      boundaryMode: 'periodic' as const,
      obstacle: 'cylinder' as const,
      reynolds: 120,
    };
    const sim = createFluidSimulation(params, 80, 40);
    const initialMass = sim.totalMass;
    expect(initialMass).toBeGreaterThan(2000);

    stepFluidSimulation(sim, params, 20);
    for (let i = 0; i < 9; i++) {
      stepFluidSimulation(sim, params, 20);
    }

    expect(sim.stepCount).toBe(200);
    expect(hasNonFinite(sim.f)).toBe(false);
    expect(hasNonFinite(sim.ux)).toBe(false);
    expect(hasNonFinite(sim.uy)).toBe(false);

    const relMassError = Math.abs(sim.totalMass - initialMass) / initialMass;
    expect(relMassError).toBeLessThan(1e-10);
    expect(sim.repairedCount).toBe(0);
  });

  it('remains stable without NaN over 200 steps in open channel mode for cylinder and airfoil', () => {
    for (const obstacle of ['cylinder', 'airfoil', 'dual_cylinders'] as const) {
      const params = {
        ...DEFAULT_FLUID_PARAMS,
        obstacle,
        reynolds: 200,
        inflowU: 0.1,
      };
      const sim = createFluidSimulation(params, 120, 60);
      for (let k = 0; k < 20; k++) {
        stepFluidSimulation(sim, params, 10);
      }
      expect(sim.stepCount).toBe(200);
      expect(hasNonFinite(sim.f)).toBe(false);
      expect(hasNonFinite(sim.curl)).toBe(false);
      expect(sim.repairedCount).toBe(0);
      expect(Number.isFinite(sim.dragProxy)).toBe(true);
      expect(Number.isFinite(sim.liftProxy)).toBe(true);
    }
  });

  it('clamps BGK relaxation time tau >= 0.525 for numerical stability', () => {
    const extreme = computeRelaxationTau(100000, 0.02);
    expect(extreme.tau).toBeGreaterThanOrEqual(0.525);
    expect(extreme.viscosity).toBeGreaterThan(0);
  });

  it('enforces zero velocity inside painted custom obstacles', () => {
    const sim = createFluidSimulation(DEFAULT_FLUID_PARAMS, 80, 40);
    paintObstacleCircle(sim, 40, 20, 4, false);
    stepFluidSimulation(sim, DEFAULT_FLUID_PARAMS, 10);

    const idx = 20 * 80 + 40;
    expect(sim.solid[idx]).toBe(1);
    expect(sim.ux[idx]).toBe(0);
    expect(sim.uy[idx]).toBe(0);
  });

  it('samples Pitot probe velocity readout and recovers exact Strouhal frequency via wake FFT', () => {
    const sim = createFluidSimulation(DEFAULT_FLUID_PARAMS, 120, 60);
    setFluidProbe(sim, 62.5, 33.5);
    for (let i = 0; i < 12; i++) {
      stepFluidSimulation(sim, DEFAULT_FLUID_PARAMS, 6);
    }
    expect(sim.probeHistory.length).toBe(12);
    expect(Number.isFinite(sim.probeUx)).toBe(true);
    expect(Number.isFinite(sim.probeUy)).toBe(true);
    expect(sim.probeSpeed).toBeCloseTo(Math.hypot(sim.probeUx, sim.probeUy), 6);

    // Inside solid obstacle, probe readout must be zero
    const solidRead = sampleProbeVelocity(sim, Math.floor(120 * 0.24), 30);
    expect(solidRead.ux).toBe(0);
    expect(solidRead.uy).toBe(0);

    // Synthetic periodic wake: f_shed = 0.0014 cycles/step over 512 samples (dt = 6 steps -> ~4.3 cycles)
    const nSamples = 512;
    const dtSteps = 6;
    const fTrue = 0.0014; // St = 0.0014 * 14 / 0.09 = 0.21778
    const signal = new Float64Array(nSamples);
    for (let i = 0; i < nSamples; i++) {
      signal[i] = 0.025 * Math.sin(2 * Math.PI * fTrue * (i * dtSteps)) + 0.004;
    }
    const spec = computeWakeSpectrumFFT(signal, dtSteps, 0.09, 14);
    const expectedSt = (fTrue * 14) / 0.09;
    expect(spec.dominantFreq).toBeCloseTo(fTrue, 4);
    expect(spec.strouhal).toBeCloseTo(expectedSt, 2);
  });

  it('runs Creeping Re=12, Poiseuille pipe, and Lid-Driven Cavity modes without NaNs', () => {
    for (const cfg of [
      { ...DEFAULT_FLUID_PARAMS, reynolds: 12, boundaryMode: 'channel' as const },
      { ...DEFAULT_FLUID_PARAMS, reynolds: 60, boundaryMode: 'poiseuille' as const },
      { ...DEFAULT_FLUID_PARAMS, reynolds: 140, boundaryMode: 'cavity' as const, obstacle: 'none' as const },
    ]) {
      const sim = createFluidSimulation(cfg, 80, 40);
      for (let i = 0; i < 15; i++) {
        stepFluidSimulation(sim, cfg, 6);
      }
      expect(hasNonFinite(sim.f)).toBe(false);
      expect(hasNonFinite(sim.ux)).toBe(false);
      expect(sim.repairedCount).toBe(0);
    }
  });
});
