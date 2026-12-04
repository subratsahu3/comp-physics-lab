import { clampArray, clampFinite, hasNonFinite, safeDiv } from './guards';

export type ObstaclePreset = 'cylinder' | 'airfoil' | 'dual_cylinders' | 'custom';
export type FluidVizMode = 'vorticity' | 'velocity' | 'pressure' | 'streamlines';
export type FluidBoundaryMode = 'channel' | 'periodic';

export interface FluidParams {
  reynolds: number;
  inflowU: number;
  obstacle: ObstaclePreset;
  aoaDeg: number;
  boundaryMode: FluidBoundaryMode;
}

export const DEFAULT_FLUID_PARAMS: FluidParams = {
  reynolds: 140,
  inflowU: 0.09,
  obstacle: 'cylinder',
  aoaDeg: 8,
  boundaryMode: 'channel',
};

// D2Q9 lattice constants
const EX = [0, 1, 0, -1, 0, 1, -1, -1, 1];
const EY = [0, 0, 1, 0, -1, 1, 1, -1, -1];
const W = [
  4 / 9,
  1 / 9,
  1 / 9,
  1 / 9,
  1 / 9,
  1 / 36,
  1 / 36,
  1 / 36,
  1 / 36,
];
const OPP = [0, 3, 4, 1, 2, 7, 8, 5, 6];

export interface FluidTelemetryPoint {
  step: number;
  drag: number;
  lift: number;
  totalMass: number;
  maxSpeed: number;
}

export interface TracerParticle {
  x: number;
  y: number;
  age: number;
}

export interface FluidSimulation {
  nx: number;
  ny: number;
  stepCount: number;
  tau: number;
  viscosity: number;
  effectiveRe: number;
  f: Float64Array;
  fNext: Float64Array;
  rho: Float64Array;
  ux: Float64Array;
  uy: Float64Array;
  curl: Float64Array;
  solid: Uint8Array;
  particles: TracerParticle[];
  telemetry: FluidTelemetryPoint[];
  totalMass: number;
  dragProxy: number;
  liftProxy: number;
  strouhalFreq: number;
  repairedCount: number;
}

export function sanitizeFluidParams(params: FluidParams): FluidParams {
  return {
    reynolds: clampFinite(params.reynolds, 15, 600, 140),
    inflowU: clampFinite(params.inflowU, 0.02, 0.13, 0.09),
    obstacle: params.obstacle,
    aoaDeg: clampFinite(params.aoaDeg, -22, 22, 8),
    boundaryMode: params.boundaryMode,
  };
}

export function computeRelaxationTau(
  reynolds: number,
  inflowU: number,
  charLength = 14,
): { tau: number; viscosity: number; effectiveRe: number } {
  const safeU = clampFinite(inflowU, 0.02, 0.13, 0.09);
  const safeRe = clampFinite(reynolds, 15, 600, 140);
  const targetNu = (safeU * charLength) / safeRe;
  // Clamp tau >= 0.525 to maintain BGK stability on D2Q9
  const tau = clampFinite(0.5 + 3 * targetNu, 0.525, 2.5, 0.56);
  const viscosity = (tau - 0.5) / 3;
  const effectiveRe = safeDiv(safeU * charLength, viscosity, safeRe);
  return { tau, viscosity, effectiveRe };
}

export function buildObstacleMask(
  nx: number,
  ny: number,
  preset: ObstaclePreset,
  aoaDeg: number,
  existingMask?: Uint8Array,
): Uint8Array {
  const solid = new Uint8Array(nx * ny);
  if (preset === 'custom' && existingMask && existingMask.length === nx * ny) {
    solid.set(existingMask);
    return solid;
  }

  const cy = Math.floor(ny / 2);

  if (preset === 'cylinder' || preset === 'custom') {
    const cx = Math.floor(nx * 0.24);
    const r = Math.max(4, Math.floor(ny * 0.095));
    const r2 = r * r;
    for (let y = 1; y < ny - 1; y++) {
      for (let x = 2; x < nx - 2; x++) {
        const dx = x - cx;
        const dy = y - cy;
        if (dx * dx + dy * dy <= r2) {
          solid[y * nx + x] = 1;
        }
      }
    }
    return solid;
  }

  if (preset === 'dual_cylinders') {
    const cx1 = Math.floor(nx * 0.22);
    const cy1 = Math.floor(ny * 0.38);
    const cx2 = Math.floor(nx * 0.28);
    const cy2 = Math.floor(ny * 0.62);
    const r = Math.max(4, Math.floor(ny * 0.075));
    const r2 = r * r;
    for (let y = 1; y < ny - 1; y++) {
      for (let x = 2; x < nx - 2; x++) {
        const d1 = (x - cx1) ** 2 + (y - cy1) ** 2;
        const d2 = (x - cx2) ** 2 + (y - cy2) ** 2;
        if (d1 <= r2 || d2 <= r2) {
          solid[y * nx + x] = 1;
        }
      }
    }
    return solid;
  }

  // NACA 2414-style cambered airfoil with adjustable Angle of Attack
  const pivotX = Math.floor(nx * 0.28);
  const pivotY = cy;
  const chord = Math.max(16, Math.floor(nx * 0.2));
  const rad = (clampFinite(aoaDeg, -22, 22, 8) * Math.PI) / 180;
  const cosA = Math.cos(rad);
  const sinA = Math.sin(rad);
  const thickness = 0.16;
  const m = 0.02;
  const p = 0.4;

  for (let y = 1; y < ny - 1; y++) {
    for (let x = 2; x < nx - 2; x++) {
      const dx = x - pivotX;
      const dy = y - pivotY;
      // Rotate into airfoil body frame (xChord in [0, 1])
      const xr = dx * cosA + dy * sinA + chord * 0.35;
      const yr = -dx * sinA + dy * cosA;
      const xc = xr / chord;
      if (xc >= 0 && xc <= 1) {
        const yt =
          5 *
          thickness *
          (0.2969 * Math.sqrt(xc) -
            0.126 * xc -
            0.3516 * xc * xc +
            0.2843 * xc * xc * xc -
            0.1015 * xc * xc * xc * xc);
        const yc =
          xc < p
            ? (m / (p * p)) * (2 * p * xc - xc * xc)
            : (m / ((1 - p) * (1 - p))) * (1 - 2 * p + 2 * p * xc - xc * xc);
        if (Math.abs(yr / chord - yc) <= yt) {
          solid[y * nx + x] = 1;
        }
      }
    }
  }
  return solid;
}

function equilibrium(
  k: number,
  rho: number,
  ux: number,
  uy: number,
): number {
  const eu = EX[k] * ux + EY[k] * uy;
  const u2 = ux * ux + uy * uy;
  return W[k] * rho * (1 + 3 * eu + 4.5 * eu * eu - 1.5 * u2);
}

function createInitialParticles(nx: number, ny: number, count = 180): TracerParticle[] {
  const particles: TracerParticle[] = [];
  for (let i = 0; i < count; i++) {
    particles.push({
      x: ((i * 37) % (nx - 4)) + 2,
      y: ((i * 53) % (ny - 4)) + 2,
      age: i % 80,
    });
  }
  return particles;
}

export function createFluidSimulation(
  rawParams: FluidParams,
  nx = 160,
  ny = 80,
  customSolid?: Uint8Array,
): FluidSimulation {
  const params = sanitizeFluidParams(rawParams);
  const size = nx * ny;
  const f = new Float64Array(size * 9);
  const fNext = new Float64Array(size * 9);
  const rho = new Float64Array(size);
  const ux = new Float64Array(size);
  const uy = new Float64Array(size);
  const curl = new Float64Array(size);

  const solid = buildObstacleMask(nx, ny, params.obstacle, params.aoaDeg, customSolid);
  const { tau, viscosity, effectiveRe } = computeRelaxationTau(
    params.reynolds,
    params.inflowU,
  );

  // Small vertical perturbation helps symmetry breaking for Kármán vortex shedding
  const u0 = params.boundaryMode === 'channel' ? params.inflowU : 0.04;
  let totalMass = 0;

  for (let y = 0; y < ny; y++) {
    for (let x = 0; x < nx; x++) {
      const idx = y * nx + x;
      if (solid[idx]) {
        rho[idx] = 1.0;
        ux[idx] = 0;
        uy[idx] = 0;
        for (let k = 0; k < 9; k++) {
          f[idx * 9 + k] = W[k];
          fNext[idx * 9 + k] = W[k];
        }
      } else {
        const pertY = 0.002 * Math.sin((2 * Math.PI * y) / ny);
        rho[idx] = 1.0;
        ux[idx] = u0;
        uy[idx] = pertY;
        totalMass += 1.0;
        for (let k = 0; k < 9; k++) {
          const feq = equilibrium(k, 1.0, u0, pertY);
          f[idx * 9 + k] = feq;
          fNext[idx * 9 + k] = feq;
        }
      }
    }
  }

  return {
    nx,
    ny,
    stepCount: 0,
    tau,
    viscosity,
    effectiveRe,
    f,
    fNext,
    rho,
    ux,
    uy,
    curl,
    solid,
    particles: createInitialParticles(nx, ny),
    telemetry: [],
    totalMass,
    dragProxy: 0,
    liftProxy: 0,
    strouhalFreq: 0,
    repairedCount: 0,
  };
}

export function paintObstacleCircle(
  sim: FluidSimulation,
  cx: number,
  cy: number,
  radius: number,
  erase = false,
): void {
  const { nx, ny, solid, ux, uy, rho, f } = sim;
  const r2 = radius * radius;
  const xMin = Math.max(2, Math.floor(cx - radius));
  const xMax = Math.min(nx - 3, Math.ceil(cx + radius));
  const yMin = Math.max(1, Math.floor(cy - radius));
  const yMax = Math.min(ny - 2, Math.ceil(cy + radius));

  for (let y = yMin; y <= yMax; y++) {
    for (let x = xMin; x <= xMax; x++) {
      if ((x - cx) ** 2 + (y - cy) ** 2 <= r2) {
        const idx = y * nx + x;
        if (erase) {
          if (solid[idx] === 1) {
            solid[idx] = 0;
            rho[idx] = 1.0;
            ux[idx] = 0;
            uy[idx] = 0;
            for (let k = 0; k < 9; k++) {
              f[idx * 9 + k] = W[k];
            }
          }
        } else {
          solid[idx] = 1;
          ux[idx] = 0;
          uy[idx] = 0;
        }
      }
    }
  }
}

function estimateStrouhal(
  telemetry: readonly FluidTelemetryPoint[],
  inflowU: number,
  charLen = 14,
): number {
  if (telemetry.length < 24) return 0;
  // Detect positive-slope zero crossings around mean lift
  const window = telemetry.slice(-80);
  let meanLift = 0;
  for (let i = 0; i < window.length; i++) meanLift += window[i].lift;
  meanLift /= window.length;

  const crossings: number[] = [];
  for (let i = 1; i < window.length; i++) {
    const prev = window[i - 1].lift - meanLift;
    const curr = window[i].lift - meanLift;
    if (prev <= 0 && curr > 0) {
      crossings.push(window[i].step);
    }
  }
  if (crossings.length < 2) return 0;
  const avgPeriod =
    (crossings[crossings.length - 1] - crossings[0]) / (crossings.length - 1);
  if (avgPeriod <= 0) return 0;
  const freq = 1 / avgPeriod;
  return clampFinite((freq * charLen) / Math.max(inflowU, 0.01), 0, 2, 0);
}

export function stepFluidSimulation(
  sim: FluidSimulation,
  rawParams: FluidParams,
  substeps = 1,
): void {
  const params = sanitizeFluidParams(rawParams);
  const { nx, ny, f, fNext, rho, ux, uy, curl, solid } = sim;
  const { tau, viscosity, effectiveRe } = computeRelaxationTau(
    params.reynolds,
    params.inflowU,
  );
  sim.tau = tau;
  sim.viscosity = viscosity;
  sim.effectiveRe = effectiveRe;

  const omega = 1 / tau;
  const u0 = params.inflowU;
  const periodic = params.boundaryMode === 'periodic';
  const count = Math.max(1, Math.min(20, Math.floor(substeps)));

  let lastDrag = 0;
  let lastLift = 0;
  let lastMass = 0;
  let lastMaxSpeed = 0;

  for (let s = 0; s < count; s++) {
    let dragForce = 0;
    let liftForce = 0;
    let totalMass = 0;
    let maxSpeed = 0;

    // 1. Macroscopic moments + BGK collision + streaming with halfway bounce-back
    for (let y = 0; y < ny; y++) {
      for (let x = 0; x < nx; x++) {
        const idx = y * nx + x;
        if (solid[idx]) {
          rho[idx] = 1.0;
          ux[idx] = 0;
          uy[idx] = 0;
          continue;
        }

        const base = idx * 9;
        let r = 0;
        let vx = 0;
        let vy = 0;
        for (let k = 0; k < 9; k++) {
          const fk = f[base + k];
          r += fk;
          vx += fk * EX[k];
          vy += fk * EY[k];
        }

        // Guard against numerical blowup
        r = clampFinite(r, 0.2, 5.0, 1.0);
        vx = clampFinite(vx / r, -0.35, 0.35, 0);
        vy = clampFinite(vy / r, -0.35, 0.35, 0);

        rho[idx] = r;
        ux[idx] = vx;
        uy[idx] = vy;
        totalMass += r;

        const speed = Math.hypot(vx, vy);
        if (speed > maxSpeed) maxSpeed = speed;

        const u2 = vx * vx + vy * vy;

        for (let k = 0; k < 9; k++) {
          const eu = EX[k] * vx + EY[k] * vy;
          const feq = W[k] * r * (1 + 3 * eu + 4.5 * eu * eu - 1.5 * u2);
          const fPost = f[base + k] * (1 - omega) + omega * feq;

          let nxTarget = x + EX[k];
          let nyTarget = y + EY[k];

          if (periodic) {
            if (nxTarget < 0) nxTarget += nx;
            else if (nxTarget >= nx) nxTarget -= nx;
            if (nyTarget < 0) nyTarget += ny;
            else if (nyTarget >= ny) nyTarget -= ny;
          } else {
            // Free-slip specular bounce on top/bottom walls (y=0, y=ny-1)
            if (nyTarget < 0 || nyTarget >= ny) {
              // Reflect y-component: k -> kReflectedY
              const refK =
                k === 2 ? 4 : k === 4 ? 2 : k === 5 ? 8 : k === 8 ? 5 : k === 6 ? 7 : k === 7 ? 6 : k;
              const xClamp = Math.max(0, Math.min(nx - 1, nxTarget));
              fNext[(y * nx + xClamp) * 9 + refK] = fPost;
              continue;
            }
            if (nxTarget < 0 || nxTarget >= nx) {
              // Handled by inlet/outlet BCs below
              continue;
            }
          }

          const tIdx = nyTarget * nx + nxTarget;
          if (solid[tIdx]) {
            // Halfway bounce-back keeps exact mass & momentum exchange
            fNext[base + OPP[k]] = fPost;
            dragForce += 2 * fPost * EX[k];
            liftForce += 2 * fPost * EY[k];
          } else {
            fNext[tIdx * 9 + k] = fPost;
          }
        }
      }
    }

    // 2. Open channel boundary conditions (Zou-He velocity inlet + zero-grad outlet)
    if (!periodic) {
      for (let y = 0; y < ny; y++) {
        // Inlet x = 0
        const inIdx = y * nx;
        if (!solid[inIdx]) {
          const inBase = inIdx * 9;
          const uyIn = 0;
          const uxIn = u0;
          const f0 = fNext[inBase + 0];
          const f2 = fNext[inBase + 2];
          const f4 = fNext[inBase + 4];
          const f3 = fNext[inBase + 3];
          const f6 = fNext[inBase + 6];
          const f7 = fNext[inBase + 7];

          const rhoIn = clampFinite(
            (f0 + f2 + f4 + 2 * (f3 + f6 + f7)) / (1 - uxIn),
            0.5,
            2.0,
            1.0,
          );
          fNext[inBase + 1] = f3 + (2 / 3) * rhoIn * uxIn;
          fNext[inBase + 5] =
            f7 - 0.5 * (f2 - f4) + (1 / 6) * rhoIn * uxIn + 0.5 * rhoIn * uyIn;
          fNext[inBase + 8] =
            f6 + 0.5 * (f2 - f4) + (1 / 6) * rhoIn * uxIn - 0.5 * rhoIn * uyIn;
        }

        // Outlet x = nx - 1: zero-gradient outflow copy from nx - 2
        const outIdx = y * nx + (nx - 1);
        const prevIdx = y * nx + (nx - 2);
        if (!solid[outIdx] && !solid[prevIdx]) {
          const outBase = outIdx * 9;
          const prevBase = prevIdx * 9;
          fNext[outBase + 3] = fNext[prevBase + 3];
          fNext[outBase + 6] = fNext[prevBase + 6];
          fNext[outBase + 7] = fNext[prevBase + 7];
        }
      }
    }

    // 3. Swap buffers and check numerical safety
    f.set(fNext);
    if (hasNonFinite(f)) {
      clampArray(f, 0, 2.0, 1 / 9);
      sim.repairedCount += 1;
    }

    sim.stepCount += 1;
    lastDrag = dragForce;
    lastLift = liftForce;
    lastMass = totalMass;
    lastMaxSpeed = maxSpeed;
  }

  // 4. Compute vorticity (curl = d(uy)/dx - d(ux)/dy)
  for (let y = 1; y < ny - 1; y++) {
    for (let x = 1; x < nx - 1; x++) {
      const idx = y * nx + x;
      if (solid[idx]) {
        curl[idx] = 0;
        continue;
      }
      const duyDx = 0.5 * (uy[idx + 1] - uy[idx - 1]);
      const duxDy = 0.5 * (ux[(y + 1) * nx + x] - ux[(y - 1) * nx + x]);
      curl[idx] = clampFinite(duyDx - duxDy, -1, 1, 0);
    }
  }

  // 5. Advect streamline tracer particles
  for (let i = 0; i < sim.particles.length; i++) {
    const p = sim.particles[i];
    const xi = Math.max(0, Math.min(nx - 2, Math.floor(p.x)));
    const yi = Math.max(0, Math.min(ny - 2, Math.floor(p.y)));
    const idx = yi * nx + xi;
    const vx = ux[idx] * 3.5;
    const vy = uy[idx] * 3.5;
    p.x += vx;
    p.y += vy;
    p.age += 1;

    const outOfBounds =
      p.x < 1 || p.x >= nx - 2 || p.y < 1 || p.y >= ny - 2 || p.age > 240;
    const hitSolid =
      solid[Math.floor(Math.max(0, Math.min(ny - 1, p.y))) * nx +
        Math.floor(Math.max(0, Math.min(nx - 1, p.x)))] === 1;

    if (outOfBounds || hitSolid) {
      p.x = periodic ? ((p.x + nx) % (nx - 2)) + 1 : 2 + Math.random() * 4;
      p.y = 2 + Math.random() * (ny - 4);
      p.age = 0;
    }
  }

  sim.totalMass = lastMass;
  sim.dragProxy = clampFinite(lastDrag, -50, 50, 0);
  sim.liftProxy = clampFinite(lastLift, -50, 50, 0);

  if (sim.stepCount % 2 === 0 || sim.telemetry.length === 0) {
    sim.telemetry.push({
      step: sim.stepCount,
      drag: sim.dragProxy,
      lift: sim.liftProxy,
      totalMass: sim.totalMass,
      maxSpeed: lastMaxSpeed,
    });
    if (sim.telemetry.length > 200) {
      sim.telemetry.splice(0, sim.telemetry.length - 200);
    }
    sim.strouhalFreq = estimateStrouhal(sim.telemetry, u0);
  }
}
