import { clampFinite, safeDiv } from './guards';

export type ChaosSystemType = 'lorenz' | 'rossler' | 'double_pendulum';

export interface LorenzParams {
  sigma: number;
  rho: number;
  beta: number;
}

export interface RosslerParams {
  a: number;
  b: number;
  c: number;
}

export interface DoublePendulumParams {
  m1: number;
  m2: number;
  l1: number;
  l2: number;
  g: number;
}

export interface ChaosParams {
  system: ChaosSystemType;
  dt: number;
  delta0: number;
  lorenz: LorenzParams;
  rossler: RosslerParams;
  doublePendulum: DoublePendulumParams;
}

export interface ChaosPoint3D {
  x: number;
  y: number;
  z: number;
}

export interface PoincarePoint {
  u: number;
  v: number;
  time: number;
}

export interface DoublePendulumEnergy {
  kinetic: number;
  potential: number;
  total: number;
  initialTotal: number;
  relativeDrift: number;
}

export interface ChaosTelemetryPoint {
  time: number;
  rawSeparation: number;
  logSeparation: number;
  lyapunovMax: number;
  energyTotal?: number;
  energyDrift?: number;
}

export interface ChaosState {
  system: ChaosSystemType;
  time: number;
  steps: number;
  /** Primary trajectory state (dim 3 for Lorenz/Rossler, dim 4 for Double Pendulum) */
  primary: number[];
  /** Un-renormalized perturbed trajectory for visual butterfly effect divergence */
  secondary: number[];
  /** Benettin renormalized shadow state for long-time Lyapunov exponent accuracy */
  benettinShadow: number[];
  lyapunovSum: number;
  lyapunovTime: number;
  lyapunovMax: number;
  initialEnergy: number;
  trailPrimary: ChaosPoint3D[];
  trailSecondary: ChaosPoint3D[];
  poincarePoints: PoincarePoint[];
  telemetry: ChaosTelemetryPoint[];
}

export const DEFAULT_CHAOS_PARAMS: ChaosParams = {
  system: 'lorenz',
  dt: 0.008,
  delta0: 1e-6,
  lorenz: { sigma: 10, rho: 28, beta: 8 / 3 },
  rossler: { a: 0.2, b: 0.2, c: 5.7 },
  doublePendulum: { m1: 1.0, m2: 1.0, l1: 1.0, l2: 1.0, g: 9.81 },
};

const MAX_TRAIL_LENGTH = 900;
const MAX_POINCARE_POINTS = 500;
const MAX_TELEMETRY_LENGTH = 400;
const STATE_BOUND = 500;
const ANGULAR_VEL_BOUND = 120;
const TWO_PI = 2 * Math.PI;

export function wrapAnglePi(angle: number): number {
  if (!Number.isFinite(angle)) return 0;
  let a = ((angle + Math.PI) % TWO_PI + TWO_PI) % TWO_PI - Math.PI;
  if (a <= -Math.PI) a += TWO_PI;
  return a;
}

/**
 * Detects an upward Poincaré plane crossing between two consecutive integration states:
 * - Lorenz: z = rho - 1 with dz/dt > 0 -> returns (x, y)
 * - Rössler: y = 0 with dy/dt > 0 -> returns (x, z)
 * - Double Pendulum: theta2 ≡ 0 (mod 2π) with omega2 > 0 -> returns (wrap(theta1), omega1)
 */
export function detectPoincareCrossing(
  system: ChaosSystemType,
  prev: readonly number[],
  curr: readonly number[],
  time: number,
  params: ChaosParams,
): PoincarePoint | null {
  if (system === 'lorenz') {
    const zPlane = params.lorenz.rho - 1;
    if (prev[2] < zPlane && curr[2] >= zPlane) {
      const f = clampFinite(safeDiv(zPlane - prev[2], curr[2] - prev[2], 0.5), 0, 1, 0.5);
      const u = prev[0] + f * (curr[0] - prev[0]);
      const v = prev[1] + f * (curr[1] - prev[1]);
      if (Number.isFinite(u) && Number.isFinite(v)) {
        return { u, v, time };
      }
    }
    return null;
  }

  if (system === 'rossler') {
    if (prev[1] < 0 && curr[1] >= 0) {
      const f = clampFinite(safeDiv(-prev[1], curr[1] - prev[1], 0.5), 0, 1, 0.5);
      const u = prev[0] + f * (curr[0] - prev[0]);
      const v = prev[2] + f * (curr[2] - prev[2]);
      if (Number.isFinite(u) && Number.isFinite(v)) {
        return { u, v, time };
      }
    }
    return null;
  }

  // Double Pendulum: theta2 = 0 (mod 2pi) with omega2 > 0
  if (curr[2] > prev[2] && (prev[3] > 0 || curr[3] > 0)) {
    const kPrev = Math.floor(prev[2] / TWO_PI);
    const kCurr = Math.floor(curr[2] / TWO_PI);
    if (kCurr > kPrev) {
      const targetTheta2 = kCurr * TWO_PI;
      const f = clampFinite(
        safeDiv(targetTheta2 - prev[2], curr[2] - prev[2], 0.5),
        0,
        1,
        0.5,
      );
      const theta1 = wrapAnglePi(prev[0] + f * (curr[0] - prev[0]));
      const omega1 = prev[1] + f * (curr[1] - prev[1]);
      if (Number.isFinite(theta1) && Number.isFinite(omega1)) {
        return { u: theta1, v: omega1, time };
      }
    }
  }
  return null;
}

export function sanitizeChaosParams(params: ChaosParams): ChaosParams {
  return {
    system: params.system,
    dt: clampFinite(params.dt, 0.0005, 0.025, 0.008),
    delta0: clampFinite(params.delta0, 1e-10, 1e-2, 1e-6),
    lorenz: {
      sigma: clampFinite(params.lorenz.sigma, 0.1, 50, 10),
      rho: clampFinite(params.lorenz.rho, 0.1, 120, 28),
      beta: clampFinite(params.lorenz.beta, 0.1, 20, 8 / 3),
    },
    rossler: {
      a: clampFinite(params.rossler.a, 0.01, 1.0, 0.2),
      b: clampFinite(params.rossler.b, 0.01, 2.0, 0.2),
      c: clampFinite(params.rossler.c, 0.5, 25.0, 5.7),
    },
    doublePendulum: {
      m1: clampFinite(params.doublePendulum.m1, 0.1, 10.0, 1.0),
      m2: clampFinite(params.doublePendulum.m2, 0.1, 10.0, 1.0),
      l1: clampFinite(params.doublePendulum.l1, 0.2, 3.0, 1.0),
      l2: clampFinite(params.doublePendulum.l2, 0.2, 3.0, 1.0),
      g: clampFinite(params.doublePendulum.g, 0.5, 25.0, 9.81),
    },
  };
}

export function lorenzDerivative(
  s: readonly number[],
  p: LorenzParams,
): [number, number, number] {
  const x = s[0];
  const y = s[1];
  const z = s[2];
  return [
    p.sigma * (y - x),
    x * (p.rho - z) - y,
    x * y - p.beta * z,
  ];
}

export function rosslerDerivative(
  s: readonly number[],
  p: RosslerParams,
): [number, number, number] {
  const x = s[0];
  const y = s[1];
  const z = s[2];
  return [
    -y - z,
    x + p.a * y,
    p.b + z * (x - p.c),
  ];
}

/**
 * Exact Euler-Lagrange equations for the planar double pendulum:
 * state = [theta1, omega1, theta2, omega2]
 */
export function doublePendulumDerivative(
  s: readonly number[],
  p: DoublePendulumParams,
): [number, number, number, number] {
  const t1 = s[0];
  const w1 = s[1];
  const t2 = s[2];
  const w2 = s[3];

  const delta = t1 - t2;
  const sinD = Math.sin(delta);
  const cosD = Math.cos(delta);
  const m1 = p.m1;
  const m2 = p.m2;
  const l1 = p.l1;
  const l2 = p.l2;
  const g = p.g;
  const M = m1 + m2;

  const denomBase = 2 * m1 + m2 - m2 * Math.cos(2 * delta);
  const denom1 = l1 * denomBase;
  const denom2 = l2 * denomBase;

  const num1 =
    -g * (2 * m1 + m2) * Math.sin(t1) -
    m2 * g * Math.sin(t1 - 2 * t2) -
    2 * sinD * m2 * (w2 * w2 * l2 + w1 * w1 * l1 * cosD);

  const num2 =
    2 *
    sinD *
    (w1 * w1 * l1 * M + g * M * Math.cos(t1) + w2 * w2 * l2 * m2 * cosD);

  const dw1 = safeDiv(num1, denom1, 0);
  const dw2 = safeDiv(num2, denom2, 0);

  return [w1, dw1, w2, dw2];
}

export function computeDoublePendulumEnergy(
  s: readonly number[],
  p: DoublePendulumParams,
  initialTotal = 0,
): DoublePendulumEnergy {
  const t1 = s[0];
  const w1 = s[1];
  const t2 = s[2];
  const w2 = s[3];
  const delta = t1 - t2;

  const kinetic =
    0.5 * p.m1 * p.l1 * p.l1 * w1 * w1 +
    0.5 *
      p.m2 *
      (p.l1 * p.l1 * w1 * w1 +
        p.l2 * p.l2 * w2 * w2 +
        2 * p.l1 * p.l2 * w1 * w2 * Math.cos(delta));

  // Potential shifted so minimum hanging down (t1=0, t2=0) is V = 0
  const potential =
    (p.m1 + p.m2) * p.g * p.l1 * (1 - Math.cos(t1)) +
    p.m2 * p.g * p.l2 * (1 - Math.cos(t2));

  const total = kinetic + potential;
  const denom = Math.max(Math.abs(initialTotal), 1e-6);
  const relativeDrift = Math.abs(total - initialTotal) / denom;

  return {
    kinetic: clampFinite(kinetic, 0, 1e6, 0),
    potential: clampFinite(potential, 0, 1e6, 0),
    total: clampFinite(total, 0, 1e6, 0),
    initialTotal,
    relativeDrift: clampFinite(relativeDrift, 0, 1e6, 0),
  };
}

export function rk4Step(
  state: readonly number[],
  dt: number,
  deriv: (s: readonly number[]) => number[],
  system: ChaosSystemType,
): number[] {
  const dim = state.length;
  const k1 = deriv(state);

  const s2 = new Array<number>(dim);
  for (let i = 0; i < dim; i++) s2[i] = state[i] + 0.5 * dt * k1[i];
  const k2 = deriv(s2);

  const s3 = new Array<number>(dim);
  for (let i = 0; i < dim; i++) s3[i] = state[i] + 0.5 * dt * k2[i];
  const k3 = deriv(s3);

  const s4 = new Array<number>(dim);
  for (let i = 0; i < dim; i++) s4[i] = state[i] + dt * k3[i];
  const k4 = deriv(s4);

  const next = new Array<number>(dim);
  for (let i = 0; i < dim; i++) {
    const val =
      state[i] + (dt / 6) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]);
    if (system === 'double_pendulum') {
      const bound = i === 1 || i === 3 ? ANGULAR_VEL_BOUND : 1e4;
      next[i] = clampFinite(val, -bound, bound, state[i]);
    } else {
      next[i] = clampFinite(val, -STATE_BOUND, STATE_BOUND, state[i]);
    }
  }
  return next;
}

export function stateToPoint3D(
  state: readonly number[],
  params: ChaosParams,
): ChaosPoint3D {
  if (params.system === 'double_pendulum') {
    const { l1, l2 } = params.doublePendulum;
    const x1 = l1 * Math.sin(state[0]);
    const y1 = -l1 * Math.cos(state[0]);
    const x2 = x1 + l2 * Math.sin(state[2]);
    const y2 = y1 - l2 * Math.cos(state[2]);
    return { x: x2, y: y2, z: state[1] };
  }
  return {
    x: state[0] ?? 0,
    y: state[1] ?? 0,
    z: state[2] ?? 0,
  };
}

export function euclideanNormDiff(
  a: readonly number[],
  b: readonly number[],
): number {
  let sumSq = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    sumSq += d * d;
  }
  const dist = Math.sqrt(sumSq);
  return Number.isFinite(dist) ? dist : 0;
}

export function createInitialChaosState(rawParams: ChaosParams): ChaosState {
  const params = sanitizeChaosParams(rawParams);
  let primary: number[];
  if (params.system === 'lorenz') {
    primary = [1.0, 1.0, 1.0];
  } else if (params.system === 'rossler') {
    primary = [0.1, 0.1, 0.1];
  } else {
    // High-energy chaotic initial angles (radians)
    primary = [Math.PI * 0.72, 0.0, Math.PI * 0.85, 0.0];
  }

  const secondary = primary.slice();
  secondary[0] += params.delta0;

  const benettinShadow = primary.slice();
  benettinShadow[0] += params.delta0;

  const energy =
    params.system === 'double_pendulum'
      ? computeDoublePendulumEnergy(primary, params.doublePendulum, 0)
      : null;
  const initialEnergy = energy ? energy.total : 0;

  const p3 = stateToPoint3D(primary, params);
  const s3 = stateToPoint3D(secondary, params);

  return {
    system: params.system,
    time: 0,
    steps: 0,
    primary,
    secondary,
    benettinShadow,
    lyapunovSum: 0,
    lyapunovTime: 0,
    lyapunovMax: 0,
    initialEnergy,
    trailPrimary: [p3],
    trailSecondary: [s3],
    poincarePoints: [],
    telemetry: [
      {
        time: 0,
        rawSeparation: params.delta0,
        logSeparation: Math.log(params.delta0),
        lyapunovMax: 0,
        energyTotal: initialEnergy,
        energyDrift: 0,
      },
    ],
  };
}

export function stepChaosState(
  state: ChaosState,
  rawParams: ChaosParams,
  substeps = 1,
): ChaosState {
  const params = sanitizeChaosParams(rawParams);
  if (state.system !== params.system) {
    return createInitialChaosState(params);
  }

  const deriv = (s: readonly number[]): number[] => {
    if (params.system === 'lorenz') {
      return lorenzDerivative(s, params.lorenz);
    }
    if (params.system === 'rossler') {
      return rosslerDerivative(s, params.rossler);
    }
    return doublePendulumDerivative(s, params.doublePendulum);
  };

  let primary = state.primary;
  let secondary = state.secondary;
  let benettinShadow = state.benettinShadow;
  let time = state.time;
  let steps = state.steps;
  let lyapunovSum = state.lyapunovSum;
  let lyapunovTime = state.lyapunovTime;
  let lyapunovMax = state.lyapunovMax;

  const trailPrimary = state.trailPrimary.slice();
  const trailSecondary = state.trailSecondary.slice();
  const poincarePoints = state.poincarePoints.slice();
  const telemetry = state.telemetry.slice();

  const count = Math.max(1, Math.min(50, Math.floor(substeps)));
  const renormInterval = 8;

  for (let k = 0; k < count; k++) {
    const prevPrimary = primary;
    primary = rk4Step(primary, params.dt, deriv, params.system);
    secondary = rk4Step(secondary, params.dt, deriv, params.system);
    benettinShadow = rk4Step(benettinShadow, params.dt, deriv, params.system);
    time += params.dt;
    steps += 1;
    lyapunovTime += params.dt;

    const crossing = detectPoincareCrossing(
      params.system,
      prevPrimary,
      primary,
      time,
      params,
    );
    if (crossing) {
      poincarePoints.push(crossing);
    }

    if (steps % renormInterval === 0) {
      const dist = euclideanNormDiff(benettinShadow, primary);
      if (dist > 1e-15 && Number.isFinite(dist)) {
        lyapunovSum += Math.log(dist / params.delta0);
        const scale = params.delta0 / dist;
        const nextShadow = new Array<number>(primary.length);
        for (let i = 0; i < primary.length; i++) {
          nextShadow[i] = primary[i] + (benettinShadow[i] - primary[i]) * scale;
        }
        benettinShadow = nextShadow;
      } else {
        benettinShadow = primary.slice();
        benettinShadow[0] += params.delta0;
      }
      lyapunovMax = safeDiv(lyapunovSum, lyapunovTime, lyapunovMax);
    }
  }

  trailPrimary.push(stateToPoint3D(primary, params));
  trailSecondary.push(stateToPoint3D(secondary, params));
  if (trailPrimary.length > MAX_TRAIL_LENGTH) {
    trailPrimary.splice(0, trailPrimary.length - MAX_TRAIL_LENGTH);
  }
  if (trailSecondary.length > MAX_TRAIL_LENGTH) {
    trailSecondary.splice(0, trailSecondary.length - MAX_TRAIL_LENGTH);
  }
  if (poincarePoints.length > MAX_POINCARE_POINTS) {
    poincarePoints.splice(0, poincarePoints.length - MAX_POINCARE_POINTS);
  }

  const rawSeparation = Math.max(1e-15, euclideanNormDiff(secondary, primary));
  const logSeparation = Math.log(rawSeparation);

  const energy =
    params.system === 'double_pendulum'
      ? computeDoublePendulumEnergy(
          primary,
          params.doublePendulum,
          state.initialEnergy,
        )
      : null;

  telemetry.push({
    time,
    rawSeparation,
    logSeparation: clampFinite(logSeparation, -40, 20, -14),
    lyapunovMax: clampFinite(lyapunovMax, -20, 20, 0),
    energyTotal: energy ? energy.total : undefined,
    energyDrift: energy ? energy.relativeDrift : undefined,
  });
  if (telemetry.length > MAX_TELEMETRY_LENGTH) {
    telemetry.splice(0, telemetry.length - MAX_TELEMETRY_LENGTH);
  }

  return {
    system: params.system,
    time,
    steps,
    primary,
    secondary,
    benettinShadow,
    lyapunovSum,
    lyapunovTime,
    lyapunovMax: clampFinite(lyapunovMax, -20, 20, 0),
    initialEnergy: state.initialEnergy,
    trailPrimary,
    trailSecondary,
    poincarePoints,
    telemetry,
  };
}

export interface LogisticBifurcationResult {
  rValues: Float32Array;
  xValues: Float32Array;
  lyapunovR: Float32Array;
  lyapunovValues: Float32Array;
  count: number;
  rCount: number;
}

/**
 * Generates Logistic Map bifurcation points x_{n+1} = r * x_n * (1 - x_n)
 * along with the exact 1D Lyapunov exponent lambda(r).
 */
export function computeLogisticBifurcation(
  rMin = 2.5,
  rMax = 4.0,
  rSteps = 320,
  transient = 200,
  samples = 48,
): LogisticBifurcationResult {
  const safeRMin = clampFinite(rMin, 0.1, 3.9999, 2.5);
  const safeRMax = clampFinite(rMax, safeRMin + 1e-4, 4.0, 4.0);
  const steps = Math.max(20, Math.min(900, Math.floor(rSteps)));
  const trans = Math.max(50, Math.min(800, Math.floor(transient)));
  const samp = Math.max(8, Math.min(160, Math.floor(samples)));

  const total = steps * samp;
  const rValues = new Float32Array(total);
  const xValues = new Float32Array(total);
  const lyapunovR = new Float32Array(steps);
  const lyapunovValues = new Float32Array(steps);

  let idx = 0;
  for (let i = 0; i < steps; i++) {
    const r = safeRMin + ((safeRMax - safeRMin) * i) / (steps - 1);
    let x = 0.5;
    for (let t = 0; t < trans; t++) {
      x = clampFinite(r * x * (1 - x), 0, 1, 0.5);
    }
    let lyapSum = 0;
    for (let s = 0; s < samp; s++) {
      x = clampFinite(r * x * (1 - x), 0, 1, 0.5);
      const deriv = Math.abs(r * (1 - 2 * x));
      lyapSum += Math.log(Math.max(deriv, 1e-12));
      rValues[idx] = r;
      xValues[idx] = x;
      idx++;
    }
    lyapunovR[i] = r;
    lyapunovValues[i] = clampFinite(lyapSum / samp, -5, 2, 0);
  }

  return {
    rValues,
    xValues,
    lyapunovR,
    lyapunovValues,
    count: idx,
    rCount: steps,
  };
}
