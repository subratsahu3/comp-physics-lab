import { describe, expect, it } from 'vitest';
import {
  DEFAULT_MD_PARAMS,
  DEFAULT_PINN_PARAMS,
  createMdSimulation,
  createPinnState,
  evaluatePinnCurve,
  predictCrystalProperties,
  stepMdSimulation,
  stepPinnTraining,
} from './aiMaterials';
import { hasNonFinite } from './guards';

describe('AI-Assisted Energy & Materials (src/physics/aiMaterials.ts)', () => {
  it('reduces MSE loss monotonically during Adam training on 1D nonlinear heat PINN', () => {
    const params = { ...DEFAULT_PINN_PARAMS, problem: 'heat_conduction' as const };
    const state = createPinnState(params, 1337);

    stepPinnTraining(state, params, 1);
    const lossEarly = state.lastTotalLoss;

    for (let i = 0; i < 40; i++) {
      stepPinnTraining(state, params, 5);
    }
    const lossMid = state.lastTotalLoss;

    for (let i = 0; i < 60; i++) {
      stepPinnTraining(state, params, 5);
    }
    const lossLate = state.lastTotalLoss;

    expect(Number.isFinite(lossLate)).toBe(true);
    expect(lossMid).toBeLessThan(lossEarly);
    expect(lossLate).toBeLessThan(lossMid);
    expect(lossLate).toBeLessThan(0.05);

    const curve = evaluatePinnCurve(state, params, 50);
    let maxErr = 0;
    for (let i = 0; i < curve.x.length; i++) {
      maxErr = Math.max(maxErr, Math.abs(curve.predicted[i] - curve.exact[i]));
    }
    expect(maxErr).toBeLessThan(0.15);
  });

  it('reduces MSE loss monotonically on Anharmonic Morse Potential force-matching surrogate', () => {
    const params = {
      ...DEFAULT_PINN_PARAMS,
      problem: 'morse_potential' as const,
      learningRate: 0.01,
    };
    const state = createPinnState(params, 777);

    stepPinnTraining(state, params, 1);
    const lossEarly = state.lastTotalLoss;

    for (let i = 0; i < 50; i++) {
      stepPinnTraining(state, params, 5);
    }
    const lossMid = state.lastTotalLoss;

    for (let i = 0; i < 70; i++) {
      stepPinnTraining(state, params, 5);
    }
    const lossLate = state.lastTotalLoss;

    expect(Number.isFinite(lossLate)).toBe(true);
    expect(lossMid).toBeLessThan(lossEarly);
    expect(lossLate).toBeLessThan(lossMid);
  });

  it('conserves total energy in 2D Lennard-Jones Velocity-Verlet NVE ensemble', () => {
    const nveParams = {
      ...DEFAULT_MD_PARAMS,
      thermostatEnabled: false,
      targetTemp: 0.15,
      dt: 0.003,
    };
    const sim = createMdSimulation(nveParams, 8, 8);
    const e0 = sim.totalEnergy;

    for (let i = 0; i < 75; i++) {
      stepMdSimulation(sim, nveParams, 4);
    }

    expect(sim.stepCount).toBe(300);
    expect(hasNonFinite(sim.x)).toBe(false);
    expect(hasNonFinite(sim.vx)).toBe(false);
    expect(Number.isFinite(sim.totalEnergy)).toBe(true);

    const relDrift = Math.abs(sim.totalEnergy - e0) / Math.max(Math.abs(e0), 1);
    expect(relDrift).toBeLessThan(1e-3);
  });

  it('regulates temperature toward target T* when Berendsen thermostat is enabled', () => {
    const nvtParams = {
      ...DEFAULT_MD_PARAMS,
      thermostatEnabled: true,
      targetTemp: 0.6,
      dt: 0.004,
    };
    const sim = createMdSimulation({ ...nvtParams, targetTemp: 0.15 }, 6, 6);
    for (let i = 0; i < 60; i++) {
      stepMdSimulation(sim, nvtParams, 5);
    }
    expect(sim.temperature).toBeGreaterThan(0.35);
    expect(sim.temperature).toBeLessThan(0.85);
  });

  it('predicts consistent crystal properties across lattice strain', () => {
    const eq = predictCrystalProperties({
      presetId: 'GaN',
      latticeA: 3.19,
      deltaChi: 1.23,
      avgMass: 41.86,
    });
    const strained = predictCrystalProperties({
      presetId: 'GaN',
      latticeA: 3.39,
      deltaChi: 1.23,
      avgMass: 41.86,
    });

    expect(eq.formationEnergyEv).toBeLessThan(strained.formationEnergyEv);
    expect(eq.thermalConductivityWmk).toBeGreaterThan(
      strained.thermalConductivityWmk,
    );
    expect(eq.bandgapEv).toBeGreaterThan(strained.bandgapEv);
  });
});
