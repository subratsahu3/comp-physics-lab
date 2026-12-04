import { describe, expect, it } from 'vitest';
import {
  DEFAULT_FLUID_PARAMS,
  computeRelaxationTau,
  createFluidSimulation,
  paintObstacleCircle,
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
});
