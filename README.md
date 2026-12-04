# Computational Physics Lab

A self-contained, offline-capable static web application running real-time numerical physics engines and browser-native Physics-Informed Neural Networks (PINNs) at 60 fps. Built with React 19, TypeScript, Vite 6, and Vitest for deployment on GitHub Pages (`/comp-physics-lab/`).

Live target: `https://subratsahu3.github.io/comp-physics-lab/`

## Modules

1. **Chaotic Systems (`src/physics/chaos.ts`)**
   - **Lorenz-63**, **Rössler**, and **Double Pendulum** (exact Euler-Lagrange equations integrated with RK4) + **Logistic Map Bifurcation Explorer**.
   - Dual-trajectory butterfly effect mode ($\delta_0 = 10^{-6}$ initial separation) in a 3D rotatable projection with real-time $\ln \|\Delta \vec{x}(t)\|$ divergence and Benettin **Maximal Lyapunov Exponent** ($\lambda_{\max}$) tracking.
   - Live Total Mechanical Energy $E(t) = K + V$ conservation meter for the Double Pendulum.

2. **Fluid Dynamics — 2D CFD (`src/physics/fluid.ts`)**
   - Real-time $160 \times 80$ **D2Q9 Lattice Boltzmann Method (LBM)** BGK solver on `Float64Array` grids with halfway bounce-back solid obstacles.
   - Interactive presets: Cylinder (Kármán vortex street), NACA-style Airfoil (adjustable Angle of Attack), Dual Cylinders, and **Draw Custom Obstacle** directly on the canvas.
   - Visualization modes: Vorticity $\nabla \times \vec{u}$, Velocity Magnitude $|\vec{u}|$, Pressure/Density $\delta\rho$, and Streamline tracer particles, paired with momentum-exchange Drag/Lift proxy and Strouhal frequency telemetry.

3. **AI-Assisted Energy & Material Simulations (`src/physics/aiMaterials.ts`)**
   - **Part A — Live Browser PINN / MLP Surrogate**: `1 -> 24 -> 24 -> 1` `tanh` MLP trained live with analytical backpropagation and Adam optimizer on (1) 1D nonlinear steady-state heat conduction PDE and (2) anharmonic Morse potential energy surface with force matching.
   - **Part B — 2D Lennard-Jones Crystal MD & Material Predictor**: Velocity-Verlet molecular dynamics ($N = 64$ atoms, shifted-force LJ potential, optional Berendsen thermostat, radial distribution function $g(r)$, and MSD), paired with a crystal composition & lattice-parameter predictor estimating Formation Energy ($\mathrm{eV/atom}$), Bandgap ($\mathrm{eV}$), and Lattice Thermal Conductivity ($\mathrm{W/m\cdot K}$).

## Crash-Proof Architecture

- React `ErrorBoundary` with one-click simulation reset.
- Strict `NaN` / `Infinity` sanitization and relaxation-time / Mach stability clamping (`src/physics/guards.ts`).
- Zero external runtime network or API calls.
- DPR-scaled HiDPI canvases, Play/Pause/Reset controls, PNG canvas export, and CSV/JSON telemetry export.

## Development & Verification

```bash
npm ci
npm test
npm run build
```
