import { clampFinite, safeDiv } from './guards';

// ============================================================================
// PART A: Live Browser Physics-Informed Neural Surrogate (PINN / MLP + Adam)
// ============================================================================

export type PinnProblemType =
  | 'heat_conduction'
  | 'transient_heat_2d'
  | 'morse_potential';

export type PinnActivation = 'tanh' | 'sin' | 'silu';

export interface PinnParams {
  problem: PinnProblemType;
  activation: PinnActivation;
  learningRate: number;
  nonlinearity: number; // alpha in k(u) = 1 + alpha*u, diffusivity scale in 2D heat, or Morse stiffness a
  sourceStrength: number; // Q0 in heat source, amplitude in 2D heat, or De in Morse potential
  pdeWeight: number; // lambda_PDE relative to BC/Data loss
}

export const DEFAULT_PINN_PARAMS: PinnParams = {
  problem: 'heat_conduction',
  activation: 'tanh',
  learningRate: 0.008,
  nonlinearity: 1.2,
  sourceStrength: 6.0,
  pdeWeight: 0.35,
};

export interface PinnLossPoint {
  epoch: number;
  totalLoss: number;
  pdeLoss: number;
  bcDataLoss: number;
}

export interface PinnEvaluation {
  x: Float64Array;
  predicted: Float64Array;
  exact: Float64Array;
  residual: Float64Array;
}

export interface PinnHeatmapEvaluation {
  nx: number;
  nt: number;
  xCoords: Float64Array;
  tCoords: Float64Array;
  predicted: Float64Array;
  exact: Float64Array;
  absError: Float64Array;
  maxVal: number;
  mse: number;
}

export interface MlpLayer {
  inDim: number;
  outDim: number;
  weights: Float64Array;
  biases: Float64Array;
  mW: Float64Array;
  vW: Float64Array;
  mB: Float64Array;
  vB: Float64Array;
}

export interface PinnState {
  problem: PinnProblemType;
  activation: PinnActivation;
  epoch: number;
  layers: MlpLayer[];
  lossHistory: PinnLossPoint[];
  lastTotalLoss: number;
  lastPdeLoss: number;
  lastBcDataLoss: number;
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function createLayer(
  inDim: number,
  outDim: number,
  rng: () => number,
): MlpLayer {
  const weights = new Float64Array(inDim * outDim);
  const biases = new Float64Array(outDim);
  const limit = Math.sqrt(6 / (inDim + outDim));
  for (let i = 0; i < weights.length; i++) {
    weights[i] = (rng() * 2 - 1) * limit;
  }
  return {
    inDim,
    outDim,
    weights,
    biases,
    mW: new Float64Array(inDim * outDim),
    vW: new Float64Array(inDim * outDim),
    mB: new Float64Array(outDim),
    vB: new Float64Array(outDim),
  };
}

const SIREN_OMEGA = 1.5;

export function activateScalar(z: number, activation: PinnActivation): number {
  const cz = clampFinite(z, -40, 40, 0);
  if (activation === 'sin') {
    return Math.sin(SIREN_OMEGA * cz);
  }
  if (activation === 'silu') {
    const sig = 1 / (1 + Math.exp(-cz));
    return cz * sig;
  }
  return Math.tanh(cz);
}

export function activateDeriv(
  z: number,
  a: number,
  activation: PinnActivation,
): number {
  const cz = clampFinite(z, -40, 40, 0);
  if (activation === 'sin') {
    return SIREN_OMEGA * Math.cos(SIREN_OMEGA * cz);
  }
  if (activation === 'silu') {
    const sig = 1 / (1 + Math.exp(-cz));
    return sig * (1 + cz * (1 - sig));
  }
  return 1 - a * a;
}

export function sanitizePinnParams(params: PinnParams): PinnParams {
  const activation: PinnActivation =
    params.activation === 'sin' || params.activation === 'silu'
      ? params.activation
      : 'tanh';
  return {
    problem: params.problem,
    activation,
    learningRate: clampFinite(params.learningRate, 0.0005, 0.03, 0.008),
    nonlinearity: clampFinite(params.nonlinearity, 0.1, 3.0, 1.2),
    sourceStrength: clampFinite(params.sourceStrength, 0.5, 12.0, 6.0),
    pdeWeight: clampFinite(params.pdeWeight, 0.01, 2.0, 0.35),
  };
}

export function createPinnState(
  rawParams: PinnParams,
  seed = 1337,
): PinnState {
  const params = sanitizePinnParams(rawParams);
  const rng = mulberry32(seed);
  const inDim = params.problem === 'transient_heat_2d' ? 2 : 1;
  // inDim -> 24 -> 24 -> 1 smooth MLP
  const layers = [
    createLayer(inDim, 24, rng),
    createLayer(24, 24, rng),
    createLayer(24, 1, rng),
  ];

  return {
    problem: params.problem,
    activation: params.activation,
    epoch: 0,
    layers,
    lossHistory: [],
    lastTotalLoss: 1.0,
    lastPdeLoss: 0.5,
    lastBcDataLoss: 0.5,
  };
}

interface ForwardCache {
  a0: Float64Array;
  z1: Float64Array;
  a1: Float64Array;
  z2: Float64Array;
  a2: Float64Array;
  out: number;
}

function forwardVector(
  layers: readonly MlpLayer[],
  inputs: readonly number[],
  activation: PinnActivation,
): ForwardCache {
  const l1 = layers[0];
  const l2 = layers[1];
  const l3 = layers[2];

  const a0 = new Float64Array(l1.inDim);
  for (let i = 0; i < l1.inDim; i++) {
    a0[i] = inputs[i] ?? 0;
  }

  const z1 = new Float64Array(l1.outDim);
  const a1 = new Float64Array(l1.outDim);
  for (let j = 0; j < l1.outDim; j++) {
    let z = l1.biases[j];
    const row = j * l1.inDim;
    for (let i = 0; i < l1.inDim; i++) {
      z += l1.weights[row + i] * a0[i];
    }
    z1[j] = z;
    a1[j] = activateScalar(z, activation);
  }

  const z2 = new Float64Array(l2.outDim);
  const a2 = new Float64Array(l2.outDim);
  for (let j = 0; j < l2.outDim; j++) {
    let sum = l2.biases[j];
    const row = j * l2.inDim;
    for (let i = 0; i < l2.inDim; i++) {
      sum += l2.weights[row + i] * a1[i];
    }
    z2[j] = sum;
    a2[j] = activateScalar(sum, activation);
  }

  let out = l3.biases[0];
  for (let i = 0; i < l3.inDim; i++) {
    out += l3.weights[i] * a2[i];
  }

  return {
    a0,
    z1,
    a1,
    z2,
    a2,
    out: clampFinite(out, -50, 50, 0),
  };
}

export function predictPinnScalar(
  layers: readonly MlpLayer[],
  xNorm: number,
  activation: PinnActivation = 'tanh',
): number {
  return forwardVector(layers, [xNorm], activation).out;
}

export function predictPinn2D(
  layers: readonly MlpLayer[],
  xNorm: number,
  tNorm: number,
  activation: PinnActivation = 'tanh',
): number {
  return forwardVector(layers, [xNorm, tNorm], activation).out;
}

function accumulateBackward(
  layers: readonly MlpLayer[],
  cache: ForwardCache,
  dLossDOut: number,
  gradW: Float64Array[],
  gradB: Float64Array[],
  activation: PinnActivation,
): void {
  const l1 = layers[0];
  const l2 = layers[1];
  const l3 = layers[2];

  const gOut = clampFinite(dLossDOut, -50, 50, 0);

  // Layer 3 (linear)
  gradB[2][0] += gOut;
  const dA2 = new Float64Array(l3.inDim);
  for (let i = 0; i < l3.inDim; i++) {
    gradW[2][i] += gOut * cache.a2[i];
    dA2[i] = gOut * l3.weights[i];
  }

  // Layer 2
  const dA1 = new Float64Array(l2.inDim);
  for (let j = 0; j < l2.outDim; j++) {
    const dz = dA2[j] * activateDeriv(cache.z2[j], cache.a2[j], activation);
    gradB[1][j] += dz;
    const row = j * l2.inDim;
    for (let i = 0; i < l2.inDim; i++) {
      gradW[1][row + i] += dz * cache.a1[i];
      dA1[i] += dz * l2.weights[row + i];
    }
  }

  // Layer 1
  for (let j = 0; j < l1.outDim; j++) {
    const dz = dA1[j] * activateDeriv(cache.z1[j], cache.a1[j], activation);
    gradB[0][j] += dz;
    const row = j * l1.inDim;
    for (let i = 0; i < l1.inDim; i++) {
      gradW[0][row + i] += dz * cache.a0[i];
    }
  }
}

/**
 * Exact numerical reference for 1D nonlinear steady-state heat conduction:
 * -d/dx( (1 + alpha * u) du/dx ) = Q0 * sin(pi * x), u(0) = 0.2, u(1) = 0.8
 * Solved via Kirchhoff transformation: K(u) = u + 0.5*alpha*u^2!
 * Since d^2(K(u))/dx^2 = -Q0 * sin(pi * x), K(u(x)) has an EXACT closed-form solution!
 */
export function exactHeatSolution(
  x: number,
  alpha: number,
  q0: number,
): number {
  const u0 = 0.2;
  const u1 = 0.8;
  const K0 = u0 + 0.5 * alpha * u0 * u0;
  const K1 = u1 + 0.5 * alpha * u1 * u1;
  const Kx =
    K0 +
    (K1 - K0) * x +
    (q0 / (Math.PI * Math.PI)) * Math.sin(Math.PI * x);
  if (alpha < 1e-6) return Kx;
  // Invert u + 0.5*alpha*u^2 = Kx -> 0.5*alpha*u^2 + u - Kx = 0
  const disc = Math.max(0, 1 + 2 * alpha * Kx);
  return (-1 + Math.sqrt(disc)) / alpha;
}

/**
 * Exact analytical solution for 2D Transient Heat Diffusion PDE:
 * u_t = alpha_diff * u_xx on x in [0, 1], t in [0, 1]
 * with u(x, 0) = A * sin(pi * x) and u(0, t) = u(1, t) = 0.
 */
export function exactTransientHeat2D(
  x: number,
  t: number,
  alphaDiff: number,
  amplitude = 1.0,
): number {
  return (
    amplitude *
    Math.exp(-alphaDiff * Math.PI * Math.PI * t) *
    Math.sin(Math.PI * x)
  );
}

export function exactMorsePotential(
  r: number,
  stiffnessA: number,
  de: number,
): { energy: number; force: number } {
  const re = 1.0;
  const expTerm = Math.exp(-stiffnessA * (r - re));
  const oneMinus = 1 - expTerm;
  const energy = de * oneMinus * oneMinus - de;
  // Force F = -dV/dr = -2 * De * a * (1 - expTerm) * expTerm
  const force = -2 * de * stiffnessA * oneMinus * expTerm;
  return {
    energy: clampFinite(energy, -20, 40, 0),
    force: clampFinite(force, -60, 60, 0),
  };
}

export function stepPinnTraining(
  state: PinnState,
  rawParams: PinnParams,
  epochs = 4,
): void {
  const params = sanitizePinnParams(rawParams);
  if (
    state.problem !== params.problem ||
    state.activation !== params.activation
  ) {
    const fresh = createPinnState(params);
    state.problem = fresh.problem;
    state.activation = fresh.activation;
    state.epoch = 0;
    state.layers = fresh.layers;
    state.lossHistory = [];
  }

  const layers = state.layers;
  const activation = params.activation;
  const gradW = layers.map((l) => new Float64Array(l.weights.length));
  const gradB = layers.map((l) => new Float64Array(l.biases.length));

  const beta1 = 0.9;
  const beta2 = 0.999;
  const eps = 1e-8;
  const lr = params.learningRate;
  const numEpochs = Math.max(1, Math.min(20, Math.floor(epochs)));

  let lastTotal = state.lastTotalLoss;
  let lastPde = state.lastPdeLoss;
  let lastBcData = state.lastBcDataLoss;

  for (let ep = 0; ep < numEpochs; ep++) {
    for (let l = 0; l < layers.length; l++) {
      gradW[l].fill(0);
      gradB[l].fill(0);
    }

    let pdeLoss = 0;
    let bcDataLoss = 0;

    if (params.problem === 'heat_conduction') {
      // Domain x in [0, 1] mapped to normalized input xNorm = 2*x - 1 in [-1, 1]
      const nColloc = 21;
      const h = 0.04;
      const dxNormScale = 2; // d/dx = 2 * d/dxNorm
      const alpha = params.nonlinearity;
      const q0 = params.sourceStrength;

      // Boundary conditions: u(0) = 0.2, u(1) = 0.8 (weighted strongly)
      const bcPoints: [number, number][] = [
        [0, 0.2],
        [1, 0.8],
      ];
      const bcWeight = 2.0;
      for (const [xb, target] of bcPoints) {
        const cache = forwardVector(layers, [2 * xb - 1], activation);
        const err = cache.out - target;
        bcDataLoss += 0.5 * err * err;
        accumulateBackward(
          layers,
          cache,
          (bcWeight * err) / bcPoints.length,
          gradW,
          gradB,
          activation,
        );
      }

      // Interior PDE residual collocation points
      const wPde = params.pdeWeight;
      for (let i = 1; i <= nColloc; i++) {
        const x = i / (nColloc + 1);
        const xNorm = 2 * x - 1;
        const hNorm = h * dxNormScale;

        const cMinus = forwardVector(layers, [xNorm - hNorm], activation);
        const cZero = forwardVector(layers, [xNorm], activation);
        const cPlus = forwardVector(layers, [xNorm + hNorm], activation);

        const u0 = cZero.out;
        const uPlus = cPlus.out;
        const uMinus = cMinus.out;

        const du = (uPlus - uMinus) / (2 * h);
        const d2u = (uPlus - 2 * u0 + uMinus) / (h * h);
        const k = 1 + alpha * u0;
        const dk = alpha;
        const source = q0 * Math.sin(Math.PI * x);

        // Residual R = -(k * u'' + k' * (u')^2) - q(x)
        const R = -(k * d2u + dk * du * du) - source;
        // Scale PDE residual so second-derivative stiffness matches Adam step size
        const scale = 0.1;
        const scaledR = R * scale;
        pdeLoss += (0.5 * scaledR * scaledR) / nColloc;

        const dRdu0 = -alpha * d2u + (2 * k) / (h * h);
        const dRduPlus = -k / (h * h) - (dk * du) / h;
        const dRduMinus = -k / (h * h) + (dk * du) / h;

        const factor = (wPde * scaledR * scale) / nColloc;
        accumulateBackward(layers, cZero, factor * dRdu0, gradW, gradB, activation);
        accumulateBackward(layers, cPlus, factor * dRduPlus, gradW, gradB, activation);
        accumulateBackward(layers, cMinus, factor * dRduMinus, gradW, gradB, activation);
      }
    } else if (params.problem === 'transient_heat_2d') {
      // 2D Transient Heat Diffusion: u_t = alpha_diff * u_xx on (x, t) in [0,1]^2
      const alphaDiff = 0.08 * params.nonlinearity;
      const amplitude = params.sourceStrength / 6.0;
      const nIc = 13;
      const nBcT = 7;
      const icBcWeight = 2.0;
      const totalIcBc = nIc + 2 * nBcT;

      // Initial condition: u(x, 0) = A * sin(pi * x)
      for (let i = 0; i < nIc; i++) {
        const x = i / (nIc - 1);
        const target = amplitude * Math.sin(Math.PI * x);
        const cache = forwardVector(layers, [2 * x - 1, -1], activation);
        const err = cache.out - target;
        bcDataLoss += (0.5 * err * err) / totalIcBc;
        accumulateBackward(
          layers,
          cache,
          (icBcWeight * err) / totalIcBc,
          gradW,
          gradB,
          activation,
        );
      }

      // Dirichlet boundaries: u(0, t) = 0, u(1, t) = 0
      for (let j = 1; j <= nBcT; j++) {
        const t = j / nBcT;
        const tNorm = 2 * t - 1;
        for (const xNorm of [-1, 1]) {
          const cache = forwardVector(layers, [xNorm, tNorm], activation);
          const err = cache.out;
          bcDataLoss += (0.5 * err * err) / totalIcBc;
          accumulateBackward(
            layers,
            cache,
            (icBcWeight * err) / totalIcBc,
            gradW,
            gradB,
            activation,
          );
        }
      }

      // Interior collocation grid (6 x 6 = 36 points)
      const nxCol = 6;
      const ntCol = 6;
      const nInt = nxCol * ntCol;
      const h = 0.04;
      const hNorm = 2 * h;
      const scale = 0.25;
      const wPde = params.pdeWeight;

      for (let ix = 1; ix <= nxCol; ix++) {
        const x = ix / (nxCol + 1);
        const xNorm = 2 * x - 1;
        for (let it = 1; it <= ntCol; it++) {
          const t = it / (ntCol + 1);
          const tNorm = 2 * t - 1;

          const c00 = forwardVector(layers, [xNorm, tNorm], activation);
          const cxP = forwardVector(layers, [xNorm + hNorm, tNorm], activation);
          const cxM = forwardVector(layers, [xNorm - hNorm, tNorm], activation);
          const ctP = forwardVector(layers, [xNorm, tNorm + hNorm], activation);
          const ctM = forwardVector(layers, [xNorm, tNorm - hNorm], activation);

          const ut = (ctP.out - ctM.out) / (2 * h);
          const uxx = (cxP.out - 2 * c00.out + cxM.out) / (h * h);
          const R = ut - alphaDiff * uxx;
          const scaledR = R * scale;
          pdeLoss += (0.5 * scaledR * scaledR) / nInt;

          const factor = (wPde * scaledR * scale) / nInt;
          accumulateBackward(layers, c00, factor * ((2 * alphaDiff) / (h * h)), gradW, gradB, activation);
          accumulateBackward(layers, cxP, factor * (-alphaDiff / (h * h)), gradW, gradB, activation);
          accumulateBackward(layers, cxM, factor * (-alphaDiff / (h * h)), gradW, gradB, activation);
          accumulateBackward(layers, ctP, factor * (1 / (2 * h)), gradW, gradB, activation);
          accumulateBackward(layers, ctM, factor * (-1 / (2 * h)), gradW, gradB, activation);
        }
      }
    } else {
      // Morse Potential Energy Surface surrogate on r in [0.65, 2.4]
      const nSamples = 28;
      const rMin = 0.65;
      const rMax = 2.4;
      const stiffnessA = params.nonlinearity * 1.4;
      const de = params.sourceStrength * 0.5;
      const hR = 0.006;
      const rSpan = rMax - rMin;
      const hNorm = (2 * hR) / rSpan;

      for (let i = 0; i < nSamples; i++) {
        const r = rMin + (rSpan * i) / (nSamples - 1);
        const xNorm = (2 * (r - rMin)) / rSpan - 1;

        const { energy: targetE, force: targetF } = exactMorsePotential(
          r,
          stiffnessA,
          de,
        );

        const cZero = forwardVector(layers, [xNorm], activation);
        const errE = cZero.out - targetE;
        bcDataLoss += (0.5 * errE * errE) / nSamples;
        accumulateBackward(layers, cZero, errE / nSamples, gradW, gradB, activation);

        // Force-matching physics loss: F_pred = -dV_pred/dr
        const cMinus = forwardVector(layers, [xNorm - hNorm], activation);
        const cPlus = forwardVector(layers, [xNorm + hNorm], activation);
        const predForce = -(cPlus.out - cMinus.out) / (2 * hR);
        const errF = predForce - targetF;
        const forceScale = 0.2;
        pdeLoss += (0.5 * (errF * forceScale) ** 2) / nSamples;

        const factorF =
          (params.pdeWeight * errF * forceScale * forceScale) / nSamples;
        accumulateBackward(
          layers,
          cPlus,
          factorF * (-1 / (2 * hR)),
          gradW,
          gradB,
          activation,
        );
        accumulateBackward(
          layers,
          cMinus,
          factorF * (1 / (2 * hR)),
          gradW,
          gradB,
          activation,
        );
      }
    }

    state.epoch += 1;
    const t = state.epoch;
    const b1Corr = 1 - Math.pow(beta1, t);
    const b2Corr = 1 - Math.pow(beta2, t);

    for (let l = 0; l < layers.length; l++) {
      const layer = layers[l];
      const gw = gradW[l];
      const gb = gradB[l];

      for (let i = 0; i < layer.weights.length; i++) {
        const g = clampFinite(gw[i], -10, 10, 0);
        layer.mW[i] = beta1 * layer.mW[i] + (1 - beta1) * g;
        layer.vW[i] = beta2 * layer.vW[i] + (1 - beta2) * g * g;
        const mHat = layer.mW[i] / b1Corr;
        const vHat = layer.vW[i] / b2Corr;
        const nextW = layer.weights[i] - (lr * mHat) / (Math.sqrt(vHat) + eps);
        layer.weights[i] = clampFinite(nextW, -15, 15, layer.weights[i]);
      }

      for (let j = 0; j < layer.biases.length; j++) {
        const g = clampFinite(gb[j], -10, 10, 0);
        layer.mB[j] = beta1 * layer.mB[j] + (1 - beta1) * g;
        layer.vB[j] = beta2 * layer.vB[j] + (1 - beta2) * g * g;
        const mHat = layer.mB[j] / b1Corr;
        const vHat = layer.vB[j] / b2Corr;
        const nextB = layer.biases[j] - (lr * mHat) / (Math.sqrt(vHat) + eps);
        layer.biases[j] = clampFinite(nextB, -15, 15, layer.biases[j]);
      }
    }

    lastPde = clampFinite(pdeLoss, 0, 1e6, 0);
    lastBcData = clampFinite(bcDataLoss, 0, 1e6, 0);
    lastTotal = clampFinite(lastBcData + params.pdeWeight * lastPde, 0, 1e6, 0);
  }

  state.lastTotalLoss = lastTotal;
  state.lastPdeLoss = lastPde;
  state.lastBcDataLoss = lastBcData;
  state.lossHistory.push({
    epoch: state.epoch,
    totalLoss: lastTotal,
    pdeLoss: lastPde,
    bcDataLoss: lastBcData,
  });
  if (state.lossHistory.length > 260) {
    state.lossHistory.splice(0, state.lossHistory.length - 260);
  }
}

export function evaluatePinnCurve(
  state: PinnState,
  rawParams: PinnParams,
  points = 80,
): PinnEvaluation {
  const params = sanitizePinnParams(rawParams);
  const act = params.activation;
  const n = Math.max(16, Math.min(200, Math.floor(points)));
  const xArr = new Float64Array(n);
  const predArr = new Float64Array(n);
  const exactArr = new Float64Array(n);
  const resArr = new Float64Array(n);

  if (params.problem === 'heat_conduction') {
    const h = 0.005;
    for (let i = 0; i < n; i++) {
      const x = i / (n - 1);
      const xNorm = 2 * x - 1;
      const u = predictPinnScalar(state.layers, xNorm, act);
      const uPlus = predictPinnScalar(state.layers, xNorm + 2 * h, act);
      const uMinus = predictPinnScalar(state.layers, xNorm - 2 * h, act);
      const du = (uPlus - uMinus) / (2 * h);
      const d2u = (uPlus - 2 * u + uMinus) / (h * h);
      const res =
        -((1 + params.nonlinearity * u) * d2u + params.nonlinearity * du * du) -
        params.sourceStrength * Math.sin(Math.PI * x);

      xArr[i] = x;
      predArr[i] = u;
      exactArr[i] = exactHeatSolution(
        x,
        params.nonlinearity,
        params.sourceStrength,
      );
      resArr[i] = clampFinite(res, -50, 50, 0);
    }
  } else if (params.problem === 'transient_heat_2d') {
    // Evaluate t = 0.5 slice for 1D curve readout compatibility
    const alphaDiff = 0.08 * params.nonlinearity;
    const amplitude = params.sourceStrength / 6.0;
    const tSlice = 0.5;
    for (let i = 0; i < n; i++) {
      const x = i / (n - 1);
      const pred = predictPinn2D(state.layers, 2 * x - 1, 2 * tSlice - 1, act);
      const exact = exactTransientHeat2D(x, tSlice, alphaDiff, amplitude);
      xArr[i] = x;
      predArr[i] = pred;
      exactArr[i] = exact;
      resArr[i] = clampFinite(pred - exact, -20, 20, 0);
    }
  } else {
    const rMin = 0.65;
    const rMax = 2.4;
    const stiffnessA = params.nonlinearity * 1.4;
    const de = params.sourceStrength * 0.5;
    for (let i = 0; i < n; i++) {
      const r = rMin + ((rMax - rMin) * i) / (n - 1);
      const xNorm = (2 * (r - rMin)) / (rMax - rMin) - 1;
      const pred = predictPinnScalar(state.layers, xNorm, act);
      const { energy } = exactMorsePotential(r, stiffnessA, de);
      xArr[i] = r;
      predArr[i] = pred;
      exactArr[i] = energy;
      resArr[i] = clampFinite(pred - energy, -20, 20, 0);
    }
  }

  return {
    x: xArr,
    predicted: predArr,
    exact: exactArr,
    residual: resArr,
  };
}

export function evaluatePinnHeatmap(
  state: PinnState,
  rawParams: PinnParams,
  nx = 36,
  nt = 36,
): PinnHeatmapEvaluation {
  const params = sanitizePinnParams(rawParams);
  const act = params.activation;
  const alphaDiff = 0.08 * params.nonlinearity;
  const amplitude = params.sourceStrength / 6.0;

  const xCoords = new Float64Array(nx);
  const tCoords = new Float64Array(nt);
  const predicted = new Float64Array(nx * nt);
  const exact = new Float64Array(nx * nt);
  const absError = new Float64Array(nx * nt);

  let maxVal = Math.max(0.1, amplitude);
  let sqErrSum = 0;

  for (let ix = 0; ix < nx; ix++) {
    xCoords[ix] = ix / (nx - 1);
  }
  for (let it = 0; it < nt; it++) {
    tCoords[it] = it / (nt - 1);
  }

  for (let it = 0; it < nt; it++) {
    const t = tCoords[it];
    const tNorm = 2 * t - 1;
    for (let ix = 0; ix < nx; ix++) {
      const x = xCoords[ix];
      const xNorm = 2 * x - 1;
      const pred = predictPinn2D(state.layers, xNorm, tNorm, act);
      const ex = exactTransientHeat2D(x, t, alphaDiff, amplitude);
      const err = Math.abs(pred - ex);
      const idx = it * nx + ix;
      predicted[idx] = pred;
      exact[idx] = ex;
      absError[idx] = err;
      if (Math.abs(pred) > maxVal) maxVal = Math.abs(pred);
      sqErrSum += err * err;
    }
  }

  return {
    nx,
    nt,
    xCoords,
    tCoords,
    predicted,
    exact,
    absError,
    maxVal,
    mse: sqErrSum / Math.max(1, nx * nt),
  };
}

/**
 * Computes analytical input gradient du/d(inputs) via backpropagation and
 * allows verifying exact SIREN/SiLU/tanh gradients in unit tests.
 */
export function computePinnInputGradient(
  layers: readonly MlpLayer[],
  inputs: readonly number[],
  activation: PinnActivation,
): number[] {
  const cache = forwardVector(layers, inputs, activation);
  const l1 = layers[0];
  const l2 = layers[1];
  const l3 = layers[2];

  const dA2 = new Float64Array(l3.inDim);
  for (let i = 0; i < l3.inDim; i++) {
    dA2[i] = l3.weights[i];
  }

  const dA1 = new Float64Array(l2.inDim);
  for (let j = 0; j < l2.outDim; j++) {
    const dz = dA2[j] * activateDeriv(cache.z2[j], cache.a2[j], activation);
    const row = j * l2.inDim;
    for (let i = 0; i < l2.inDim; i++) {
      dA1[i] += dz * l2.weights[row + i];
    }
  }

  const dInputs = new Array<number>(l1.inDim).fill(0);
  for (let j = 0; j < l1.outDim; j++) {
    const dz = dA1[j] * activateDeriv(cache.z1[j], cache.a1[j], activation);
    const row = j * l1.inDim;
    for (let i = 0; i < l1.inDim; i++) {
      dInputs[i] += dz * l1.weights[row + i];
    }
  }
  return dInputs;
}

// ============================================================================
// PART B: 2D Lennard-Jones Crystal MD + Crystal Property Predictor
// ============================================================================

export type MdTempRampMode = 'off' | 'heating' | 'annealing';
export type MdPhase = 'Crystalline Solid' | 'Liquid' | 'Supercritical/Gas';

export interface MdParams {
  targetTemp: number; // T*
  thermostatEnabled: boolean; // false = pure NVE, true = Berendsen NVT
  tempRampMode?: MdTempRampMode;
  dt: number;
  latticeScale: number; // multiplier around equilibrium spacing 2^(1/6)
}

export const DEFAULT_MD_PARAMS: MdParams = {
  targetTemp: 0.12,
  thermostatEnabled: true,
  tempRampMode: 'off',
  dt: 0.004,
  latticeScale: 1.02,
};

export interface MdTelemetryPoint {
  time: number;
  kinetic: number;
  potential: number;
  total: number;
  temperature: number;
  msd: number;
  lindemann?: number;
}

export interface MdSimulation {
  nAtoms: number;
  lx: number;
  ly: number;
  a0: number;
  time: number;
  stepCount: number;
  x: Float64Array;
  y: Float64Array;
  vx: Float64Array;
  vy: Float64Array;
  ax: Float64Array;
  ay: Float64Array;
  ux: Float64Array; // unwrapped x for MSD
  uy: Float64Array; // unwrapped y for MSD
  x0: Float64Array;
  y0: Float64Array;
  kinetic: number;
  potential: number;
  totalEnergy: number;
  initialTotalEnergy: number;
  temperature: number;
  effectiveTargetTemp: number;
  msd: number;
  lindemann: number;
  rdfFirstPeak: number;
  phase: MdPhase;
  rdfBins: Float64Array;
  rdfCenters: Float64Array;
  telemetry: MdTelemetryPoint[];
}

const LJ_RCUT = 2.6;

export function sanitizeMdParams(params: MdParams): Required<MdParams> {
  const ramp: MdTempRampMode =
    params.tempRampMode === 'heating' || params.tempRampMode === 'annealing'
      ? params.tempRampMode
      : 'off';
  return {
    targetTemp: clampFinite(params.targetTemp, 0.01, 2.5, 0.12),
    thermostatEnabled: Boolean(params.thermostatEnabled),
    tempRampMode: ramp,
    dt: clampFinite(params.dt, 0.0005, 0.01, 0.004),
    latticeScale: clampFinite(params.latticeScale, 0.94, 1.35, 1.02),
  };
}

export function computeLindemannAndPhase(
  msd: number,
  a0: number,
  rdfCenters: ArrayLike<number>,
  rdfBins: ArrayLike<number>,
  temperature: number,
): { lindemann: number; rdfFirstPeak: number; phase: MdPhase } {
  const safeA0 = Math.max(0.5, a0);
  const rmsDisp = Math.sqrt(Math.max(0, Number.isFinite(msd) ? msd : 0));
  const lindemann = clampFinite(rmsDisp / safeA0, 0, 50, 0);

  let rdfFirstPeak = 0;
  for (let i = 0; i < rdfCenters.length; i++) {
    const r = rdfCenters[i];
    if (r >= 0.75 && r <= 1.55) {
      if (rdfBins[i] > rdfFirstPeak) rdfFirstPeak = rdfBins[i];
    }
  }
  rdfFirstPeak = clampFinite(rdfFirstPeak, 0, 20, 0);

  let phase: MdPhase = 'Crystalline Solid';
  if (rdfFirstPeak < 1.55 || (temperature > 1.35 && lindemann > 0.55)) {
    phase = 'Supercritical/Gas';
  } else if (lindemann >= 0.16 || rdfFirstPeak < 2.35) {
    phase = 'Liquid';
  }

  return { lindemann, rdfFirstPeak, phase };
}

function shiftedForceLJ(r2: number): { pairU: number; fOverR: number } {
  const rc = LJ_RCUT;
  const rc2 = rc * rc;
  if (r2 >= rc2 || r2 < 0.25) {
    return { pairU: 0, fOverR: 0 };
  }
  const r = Math.sqrt(r2);
  const invR2 = 1 / r2;
  const invR6 = invR2 * invR2 * invR2;
  const invR12 = invR6 * invR6;
  const uRaw = 4 * (invR12 - invR6);
  const duDrRaw = (24 * (invR6 - 2 * invR12)) / r;

  // Cutoff constants for shifted-force potential (C^1 continuous at r = rc)
  const invRc2 = 1 / rc2;
  const invRc6 = invRc2 * invRc2 * invRc2;
  const invRc12 = invRc6 * invRc6;
  const uRc = 4 * (invRc12 - invRc6);
  const duRc = (24 * (invRc6 - 2 * invRc12)) / rc;

  const pairU = uRaw - uRc - (r - rc) * duRc;
  const fOverR = -(duDrRaw - duRc) / r;

  return {
    pairU: clampFinite(pairU, -5, 50, 0),
    fOverR: clampFinite(fOverR, -400, 400, 0),
  };
}

function computeForcesAndPotential(sim: MdSimulation): number {
  const { nAtoms, lx, ly, x, y, ax, ay } = sim;
  ax.fill(0);
  ay.fill(0);
  let potential = 0;

  const halfLx = 0.5 * lx;
  const halfLy = 0.5 * ly;

  for (let i = 0; i < nAtoms; i++) {
    const xi = x[i];
    const yi = y[i];
    for (let j = i + 1; j < nAtoms; j++) {
      let dx = xi - x[j];
      let dy = yi - y[j];

      if (dx > halfLx) dx -= lx;
      else if (dx < -halfLx) dx += lx;
      if (dy > halfLy) dy -= ly;
      else if (dy < -halfLy) dy += ly;

      // Soft core safety clamp at very small overlap
      const r2 = Math.max(0.45, dx * dx + dy * dy);
      if (r2 < LJ_RCUT * LJ_RCUT) {
        const { pairU, fOverR } = shiftedForceLJ(r2);
        potential += pairU;
        const fx = fOverR * dx;
        const fy = fOverR * dy;
        ax[i] += fx;
        ay[i] += fy;
        ax[j] -= fx;
        ay[j] -= fy;
      }
    }
  }
  return clampFinite(potential, -5000, 5000, 0);
}

function computeRdf(sim: MdSimulation): void {
  const { nAtoms, lx, ly, x, y, rdfBins, rdfCenters } = sim;
  const nBins = rdfBins.length;
  const rMax = 3.6;
  const dr = rMax / nBins;
  rdfBins.fill(0);

  const halfLx = 0.5 * lx;
  const halfLy = 0.5 * ly;

  for (let i = 0; i < nAtoms; i++) {
    for (let j = i + 1; j < nAtoms; j++) {
      let dx = x[i] - x[j];
      let dy = y[i] - y[j];
      if (dx > halfLx) dx -= lx;
      else if (dx < -halfLx) dx += lx;
      if (dy > halfLy) dy -= ly;
      else if (dy < -halfLy) dy += ly;
      const r = Math.hypot(dx, dy);
      if (r < rMax) {
        const bin = Math.min(nBins - 1, Math.floor(r / dr));
        rdfBins[bin] += 2;
      }
    }
  }

  const area = lx * ly;
  const rho = nAtoms / area;
  for (let b = 0; b < nBins; b++) {
    const rCenter = (b + 0.5) * dr;
    rdfCenters[b] = rCenter;
    const shellArea = 2 * Math.PI * rCenter * dr;
    const norm = Math.max(1e-8, nAtoms * rho * shellArea);
    rdfBins[b] = clampFinite(rdfBins[b] / norm, 0, 20, 0);
  }
}

export function createMdSimulation(
  rawParams: MdParams,
  cols = 8,
  rows = 8,
): MdSimulation {
  const params = sanitizeMdParams(rawParams);
  const nAtoms = cols * rows;
  const a0 = Math.pow(2, 1 / 6) * params.latticeScale;
  const rowDy = a0 * (Math.sqrt(3) / 2);
  const lx = cols * a0;
  const ly = rows * rowDy;

  const x = new Float64Array(nAtoms);
  const y = new Float64Array(nAtoms);
  const vx = new Float64Array(nAtoms);
  const vy = new Float64Array(nAtoms);
  const ax = new Float64Array(nAtoms);
  const ay = new Float64Array(nAtoms);
  const ux = new Float64Array(nAtoms);
  const uy = new Float64Array(nAtoms);
  const x0 = new Float64Array(nAtoms);
  const y0 = new Float64Array(nAtoms);

  const rng = mulberry32(42);
  let idx = 0;
  for (let r = 0; r < rows; r++) {
    const offset = r % 2 === 1 ? 0.5 * a0 : 0;
    for (let c = 0; c < cols; c++) {
      const px = (c * a0 + offset + 0.25 * a0) % lx;
      const py = (r * rowDy + 0.35 * rowDy) % ly;
      x[idx] = px;
      y[idx] = py;
      ux[idx] = px;
      uy[idx] = py;
      x0[idx] = px;
      y0[idx] = py;
      vx[idx] = (rng() - 0.5) * 2;
      vy[idx] = (rng() - 0.5) * 2;
      idx++;
    }
  }

  // Zero center-of-mass momentum and scale to initial target temperature
  let meanVx = 0;
  let meanVy = 0;
  for (let i = 0; i < nAtoms; i++) {
    meanVx += vx[i];
    meanVy += vy[i];
  }
  meanVx /= nAtoms;
  meanVy /= nAtoms;

  let kinSum = 0;
  for (let i = 0; i < nAtoms; i++) {
    vx[i] -= meanVx;
    vy[i] -= meanVy;
    kinSum += 0.5 * (vx[i] * vx[i] + vy[i] * vy[i]);
  }

  const currentT = Math.max(1e-6, kinSum / nAtoms);
  const vScale = Math.sqrt(params.targetTemp / currentT);
  let kinetic = 0;
  for (let i = 0; i < nAtoms; i++) {
    vx[i] *= vScale;
    vy[i] *= vScale;
    kinetic += 0.5 * (vx[i] * vx[i] + vy[i] * vy[i]);
  }

  const nBins = 48;
  const sim: MdSimulation = {
    nAtoms,
    lx,
    ly,
    a0,
    time: 0,
    stepCount: 0,
    x,
    y,
    vx,
    vy,
    ax,
    ay,
    ux,
    uy,
    x0,
    y0,
    kinetic,
    potential: 0,
    totalEnergy: kinetic,
    initialTotalEnergy: kinetic,
    temperature: kinetic / nAtoms,
    effectiveTargetTemp: params.targetTemp,
    msd: 0,
    lindemann: 0,
    rdfFirstPeak: 0,
    phase: 'Crystalline Solid',
    rdfBins: new Float64Array(nBins),
    rdfCenters: new Float64Array(nBins),
    telemetry: [],
  };

  sim.potential = computeForcesAndPotential(sim);
  sim.totalEnergy = sim.kinetic + sim.potential;
  sim.initialTotalEnergy = sim.totalEnergy;
  computeRdf(sim);
  const phaseInfo = computeLindemannAndPhase(
    0,
    a0,
    sim.rdfCenters,
    sim.rdfBins,
    sim.temperature,
  );
  sim.lindemann = phaseInfo.lindemann;
  sim.rdfFirstPeak = phaseInfo.rdfFirstPeak;
  sim.phase = phaseInfo.phase;
  sim.telemetry.push({
    time: 0,
    kinetic: sim.kinetic,
    potential: sim.potential,
    total: sim.totalEnergy,
    temperature: sim.temperature,
    msd: 0,
    lindemann: sim.lindemann,
  });

  return sim;
}

export function stepMdSimulation(
  sim: MdSimulation,
  rawParams: MdParams,
  substeps = 4,
): void {
  const params = sanitizeMdParams(rawParams);
  const { nAtoms, lx, ly, x, y, vx, vy, ax, ay, ux, uy, x0, y0 } = sim;
  const dt = params.dt;
  const count = Math.max(1, Math.min(30, Math.floor(substeps)));

  if (params.tempRampMode === 'off') {
    sim.effectiveTargetTemp = params.targetTemp;
  }

  for (let s = 0; s < count; s++) {
    if (params.tempRampMode === 'heating') {
      sim.effectiveTargetTemp = Math.min(1.65, sim.effectiveTargetTemp + 0.0018);
    } else if (params.tempRampMode === 'annealing') {
      sim.effectiveTargetTemp = Math.max(0.05, sim.effectiveTargetTemp - 0.0018);
    }
    const targetT = sim.effectiveTargetTemp;
    const useThermostat = params.thermostatEnabled || params.tempRampMode !== 'off';

    // 1. Velocity-Verlet half-kick + drift
    for (let i = 0; i < nAtoms; i++) {
      vx[i] += 0.5 * ax[i] * dt;
      vy[i] += 0.5 * ay[i] * dt;
      const dx = vx[i] * dt;
      const dy = vy[i] * dt;
      ux[i] += dx;
      uy[i] += dy;

      let nx = (x[i] + dx) % lx;
      if (nx < 0) nx += lx;
      let ny = (y[i] + dy) % ly;
      if (ny < 0) ny += ly;
      x[i] = nx;
      y[i] = ny;
    }

    // 2. Forces at new positions
    sim.potential = computeForcesAndPotential(sim);

    // 3. Velocity-Verlet second half-kick
    let kinetic = 0;
    for (let i = 0; i < nAtoms; i++) {
      vx[i] = clampFinite(vx[i] + 0.5 * ax[i] * dt, -25, 25, 0);
      vy[i] = clampFinite(vy[i] + 0.5 * ay[i] * dt, -25, 25, 0);
      kinetic += 0.5 * (vx[i] * vx[i] + vy[i] * vy[i]);
    }

    let instTemp = safeDiv(kinetic, nAtoms, targetT);

    // 4. Optional Berendsen thermostat (disabled in NVE mode unless ramping)
    if (useThermostat && instTemp > 1e-6) {
      const tauT = 0.12;
      const lambda = clampFinite(
        Math.sqrt(1 + (dt / tauT) * (targetT / instTemp - 1)),
        0.92,
        1.08,
        1.0,
      );
      kinetic = 0;
      for (let i = 0; i < nAtoms; i++) {
        vx[i] *= lambda;
        vy[i] *= lambda;
        kinetic += 0.5 * (vx[i] * vx[i] + vy[i] * vy[i]);
      }
      instTemp = safeDiv(kinetic, nAtoms, targetT);
    }

    sim.kinetic = kinetic;
    sim.totalEnergy = kinetic + sim.potential;
    sim.temperature = instTemp;
    sim.time += dt;
    sim.stepCount += 1;
  }

  // Compute MSD & RDF & Lindemann melting parameter
  let msdSum = 0;
  for (let i = 0; i < nAtoms; i++) {
    const dx = ux[i] - x0[i];
    const dy = uy[i] - y0[i];
    msdSum += dx * dx + dy * dy;
  }
  sim.msd = clampFinite(msdSum / nAtoms, 0, 1e4, 0);
  computeRdf(sim);
  const phaseInfo = computeLindemannAndPhase(
    sim.msd,
    sim.a0,
    sim.rdfCenters,
    sim.rdfBins,
    sim.temperature,
  );
  sim.lindemann = phaseInfo.lindemann;
  sim.rdfFirstPeak = phaseInfo.rdfFirstPeak;
  sim.phase = phaseInfo.phase;

  sim.telemetry.push({
    time: sim.time,
    kinetic: sim.kinetic,
    potential: sim.potential,
    total: sim.totalEnergy,
    temperature: sim.temperature,
    msd: sim.msd,
    lindemann: sim.lindemann,
  });
  if (sim.telemetry.length > 240) {
    sim.telemetry.splice(0, sim.telemetry.length - 240);
  }
}

// ============================================================================
// Crystal Composition & Lattice-Parameter Neural Property Predictor
// ============================================================================

export interface CrystalPreset {
  id: string;
  formula: string;
  structure: string;
  eqLatticeA: number; // Angstrom
  deltaChi: number; // Pauling electronegativity difference
  avgMass: number; // amu
  baseBandgap: number; // eV
  baseFormationE: number; // eV/atom
  baseThermalCond: number; // W/(m*K)
}

export const CRYSTAL_PRESETS: CrystalPreset[] = [
  {
    id: 'Si',
    formula: 'Si (Diamond)',
    structure: 'Diamond Cubic',
    eqLatticeA: 5.43,
    deltaChi: 0.0,
    avgMass: 28.09,
    baseBandgap: 1.12,
    baseFormationE: 0.0,
    baseThermalCond: 148,
  },
  {
    id: 'GaN',
    formula: 'GaN (Wurtzite)',
    structure: 'Wurtzite',
    eqLatticeA: 3.19,
    deltaChi: 1.23,
    avgMass: 41.86,
    baseBandgap: 3.4,
    baseFormationE: -1.14,
    baseThermalCond: 210,
  },
  {
    id: 'GaAs',
    formula: 'GaAs (Zincblende)',
    structure: 'Zincblende',
    eqLatticeA: 5.65,
    deltaChi: 0.37,
    avgMass: 72.32,
    baseBandgap: 1.42,
    baseFormationE: -0.41,
    baseThermalCond: 52,
  },
  {
    id: 'TiO2',
    formula: 'TiO₂ (Rutile)',
    structure: 'Tetragonal',
    eqLatticeA: 4.59,
    deltaChi: 1.9,
    avgMass: 26.62,
    baseBandgap: 3.05,
    baseFormationE: -3.26,
    baseThermalCond: 11.8,
  },
  {
    id: 'CsPbI3',
    formula: 'CsPbI₃ (Perovskite)',
    structure: 'Cubic Perovskite',
    eqLatticeA: 6.29,
    deltaChi: 1.87,
    avgMass: 144.2,
    baseBandgap: 1.73,
    baseFormationE: -1.42,
    baseThermalCond: 0.45,
  },
];

export interface MaterialPredictorInput {
  presetId: string;
  latticeA: number; // Angstrom
  deltaChi: number;
  avgMass: number;
}

export interface MaterialPrediction {
  formationEnergyEv: number;
  bandgapEv: number;
  thermalConductivityWmk: number;
  strainPct: number;
  sweepLattice: number[];
  sweepFormationE: number[];
  sweepBandgap: number[];
  sweepThermalCond: number[];
}

export function predictCrystalProperties(
  input: MaterialPredictorInput,
): MaterialPrediction {
  const preset =
    CRYSTAL_PRESETS.find((p) => p.id === input.presetId) ?? CRYSTAL_PRESETS[0];
  const a = clampFinite(input.latticeA, 2.5, 7.5, preset.eqLatticeA);
  const dChi = clampFinite(input.deltaChi, 0, 3.0, preset.deltaChi);
  const mass = clampFinite(input.avgMass, 10, 220, preset.avgMass);

  const evaluateAt = (lat: number) => {
    const strain = (lat - preset.eqLatticeA) / preset.eqLatticeA;
    // Birch-Murnaghan-like quadratic energy penalty around equilibrium lattice
    const strainPenalty = 14.5 * strain * strain;
    const ionicShift = -0.78 * (dChi - preset.deltaChi);
    const formationE = clampFinite(
      preset.baseFormationE + strainPenalty + ionicShift,
      -5.0,
      2.5,
      preset.baseFormationE,
    );

    // Bandgap deformation potential + electronegativity widening
    const bandgap = clampFinite(
      preset.baseBandgap * (1 - 1.35 * strain) + 0.62 * (dChi - preset.deltaChi),
      0.0,
      7.5,
      preset.baseBandgap,
    );

    // Slack-model-inspired lattice thermal conductivity scaling: ~ 1 / (M * a^2 * (1 + disorder))
    const massFactor = Math.pow(preset.avgMass / mass, 0.85);
    const strainScattering = 1 / (1 + 28 * strain * strain + 0.35 * Math.abs(dChi - preset.deltaChi));
    const kappa = clampFinite(
      preset.baseThermalCond * massFactor * strainScattering * (preset.eqLatticeA / lat),
      0.1,
      450,
      preset.baseThermalCond,
    );

    return { formationE, bandgap, kappa, strain };
  };

  const center = evaluateAt(a);
  const sweepLattice: number[] = [];
  const sweepFormationE: number[] = [];
  const sweepBandgap: number[] = [];
  const sweepThermalCond: number[] = [];

  for (let i = 0; i < 25; i++) {
    const lat = preset.eqLatticeA * (0.9 + (0.2 * i) / 24);
    const res = evaluateAt(lat);
    sweepLattice.push(Number(lat.toFixed(3)));
    sweepFormationE.push(res.formationE);
    sweepBandgap.push(res.bandgap);
    sweepThermalCond.push(res.kappa);
  }

  return {
    formationEnergyEv: center.formationE,
    bandgapEv: center.bandgap,
    thermalConductivityWmk: center.kappa,
    strainPct: center.strain * 100,
    sweepLattice,
    sweepFormationE,
    sweepBandgap,
    sweepThermalCond,
  };
}
