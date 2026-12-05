import { describe, expect, it } from 'vitest';
import {
  DEFAULT_CHAOS_PARAMS,
  computeDoublePendulumEnergy,
  computeLogisticBifurcation,
  createInitialChaosState,
  detectPoincareCrossing,
  euclideanNormDiff,
  sanitizeChaosParams,
  stepChaosState,
} from './chaos';

describe('Chaotic Systems Solver (src/physics/chaos.ts)', () => {
  it('conserves double pendulum mechanical energy under RK4', () => {
    const params = {
      ...DEFAULT_CHAOS_PARAMS,
      system: 'double_pendulum' as const,
      dt: 0.004,
    };
    let state = createInitialChaosState(params);
    const e0 = computeDoublePendulumEnergy(
      state.primary,
      params.doublePendulum,
      state.initialEnergy,
    );
    expect(e0.total).toBeGreaterThan(10);

    for (let i = 0; i < 400; i++) {
      state = stepChaosState(state, params, 1);
    }

    const eFinal = computeDoublePendulumEnergy(
      state.primary,
      params.doublePendulum,
      state.initialEnergy,
    );
    expect(Number.isFinite(eFinal.total)).toBe(true);
    expect(eFinal.relativeDrift).toBeLessThan(1e-4);
  });

  it('exhibits exponential divergence and positive λ_max for Lorenz ρ=28 vs decay for ρ=10', () => {
    const chaoticParams = {
      ...DEFAULT_CHAOS_PARAMS,
      system: 'lorenz' as const,
      dt: 0.008,
      lorenz: { sigma: 10, rho: 28, beta: 8 / 3 },
    };
    let chaoticState = createInitialChaosState(chaoticParams);
    for (let i = 0; i < 1000; i++) {
      chaoticState = stepChaosState(chaoticState, chaoticParams, 4);
    }
    const chaoticSep = euclideanNormDiff(
      chaoticState.primary,
      chaoticState.secondary,
    );
    expect(chaoticSep).toBeGreaterThan(1.0);
    expect(chaoticState.lyapunovMax).toBeGreaterThan(0.4);

    const fixedParams = {
      ...DEFAULT_CHAOS_PARAMS,
      system: 'lorenz' as const,
      dt: 0.008,
      lorenz: { sigma: 10, rho: 10, beta: 8 / 3 },
    };
    let fixedState = createInitialChaosState(fixedParams);
    for (let i = 0; i < 600; i++) {
      fixedState = stepChaosState(fixedState, fixedParams, 4);
    }
    const fixedSep = euclideanNormDiff(fixedState.primary, fixedState.secondary);
    expect(fixedSep).toBeLessThan(1e-5);
    expect(fixedState.lyapunovMax).toBeLessThan(0);
  });

  it('integrates Rössler system cleanly without NaN or unbounded blowup', () => {
    const params = {
      ...DEFAULT_CHAOS_PARAMS,
      system: 'rossler' as const,
      dt: 0.01,
    };
    let state = createInitialChaosState(params);
    for (let i = 0; i < 400; i++) {
      state = stepChaosState(state, params, 2);
    }
    for (const v of state.primary) {
      expect(Number.isFinite(v)).toBe(true);
      expect(Math.abs(v)).toBeLessThan(100);
    }
  });

  it('computes Logistic Map bifurcation and Lyapunov exponent sign transitions', () => {
    const res = computeLogisticBifurcation(3.0, 4.0, 101, 200, 40);
    expect(res.count).toBe(101 * 40);
    // At r = 3.2 (index ~20), periodic cycle -> negative Lyapunov
    expect(res.lyapunovValues[20]).toBeLessThan(0);
    // At r = 3.9 (index ~90), chaotic regime -> positive Lyapunov
    expect(res.lyapunovValues[90]).toBeGreaterThan(0.2);
  });

  it('sanitizes NaN and Infinity parameters safely', () => {
    const dirty = sanitizeChaosParams({
      ...DEFAULT_CHAOS_PARAMS,
      dt: Number.NaN,
      delta0: Number.POSITIVE_INFINITY,
      lorenz: { sigma: Number.NaN, rho: -999, beta: Number.POSITIVE_INFINITY },
    });
    expect(Number.isFinite(dirty.dt)).toBe(true);
    expect(Number.isFinite(dirty.delta0)).toBe(true);
    expect(dirty.lorenz.sigma).toBe(10);
    expect(dirty.lorenz.rho).toBeGreaterThan(0);
    expect(dirty.lorenz.beta).toBeCloseTo(8 / 3, 4);
  });

  it('detects Poincaré section crossings for Lorenz (z = ρ - 1) and Double Pendulum (θ₂ = 0, ω₂ > 0)', () => {
    const lorenzCross = detectPoincareCrossing(
      'lorenz',
      [2, 4, 26.5],
      [4, 8, 27.5],
      1.25,
      DEFAULT_CHAOS_PARAMS,
    );
    expect(lorenzCross).not.toBeNull();
    expect(lorenzCross!.u).toBeCloseTo(3, 6);
    expect(lorenzCross!.v).toBeCloseTo(6, 6);

    // Downward crossing should not trigger upward Poincaré section
    const lorenzDown = detectPoincareCrossing(
      'lorenz',
      [4, 8, 27.5],
      [2, 4, 26.5],
      1.3,
      DEFAULT_CHAOS_PARAMS,
    );
    expect(lorenzDown).toBeNull();

    // Integrate Lorenz and verify Poincaré points accumulate
    let lorenzState = createInitialChaosState(DEFAULT_CHAOS_PARAMS);
    for (let i = 0; i < 600; i++) {
      lorenzState = stepChaosState(lorenzState, DEFAULT_CHAOS_PARAMS, 2);
    }
    expect(lorenzState.poincarePoints.length).toBeGreaterThan(5);
    for (const pt of lorenzState.poincarePoints) {
      expect(Number.isFinite(pt.u)).toBe(true);
      expect(Number.isFinite(pt.v)).toBe(true);
    }

    // Double pendulum crossing at theta2 = 2π with omega2 > 0
    const dpParams = { ...DEFAULT_CHAOS_PARAMS, system: 'double_pendulum' as const };
    const dpCross = detectPoincareCrossing(
      'double_pendulum',
      [1.0, 2.0, 2 * Math.PI - 0.1, 3.5],
      [1.2, 2.4, 2 * Math.PI + 0.1, 3.7],
      2.0,
      dpParams,
    );
    expect(dpCross).not.toBeNull();
    expect(dpCross!.u).toBeCloseTo(1.1, 5);
    expect(dpCross!.v).toBeCloseTo(2.2, 5);

    // Integrate Double Pendulum and verify Poincaré points accumulate
    let dpState = createInitialChaosState(dpParams);
    for (let i = 0; i < 600; i++) {
      dpState = stepChaosState(dpState, dpParams, 3);
    }
    expect(dpState.poincarePoints.length).toBeGreaterThan(2);
    for (const pt of dpState.poincarePoints) {
      expect(pt.u).toBeGreaterThanOrEqual(-Math.PI);
      expect(pt.u).toBeLessThanOrEqual(Math.PI);
      expect(Number.isFinite(pt.v)).toBe(true);
    }
  });
});
