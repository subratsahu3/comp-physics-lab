/**
 * Numerical stability guards and clamping utilities to ensure 24/7 crash-proof
 * operation across all physics solvers without NaN or Infinity propagation.
 */

export function clampFinite(
  value: number,
  min: number,
  max: number,
  fallback = 0,
): number {
  if (!Number.isFinite(value)) {
    return fallback;
  }
  if (value < min) return min;
  if (value > max) return max;
  return value;
}

export function safeDiv(
  numerator: number,
  denominator: number,
  fallback = 0,
  minDenom = 1e-12,
): number {
  if (!Number.isFinite(numerator) || !Number.isFinite(denominator)) {
    return fallback;
  }
  if (Math.abs(denominator) < minDenom) {
    return fallback;
  }
  const result = numerator / denominator;
  return Number.isFinite(result) ? result : fallback;
}

export function clampArray(
  arr: Float64Array | Float32Array | number[],
  min: number,
  max: number,
  fallback = 0,
): boolean {
  let repaired = false;
  for (let i = 0; i < arr.length; i++) {
    const v = arr[i];
    if (!Number.isFinite(v)) {
      arr[i] = fallback;
      repaired = true;
    } else if (v < min) {
      arr[i] = min;
    } else if (v > max) {
      arr[i] = max;
    }
  }
  return repaired;
}

export function hasNonFinite(arr: ArrayLike<number>): boolean {
  for (let i = 0; i < arr.length; i++) {
    if (!Number.isFinite(arr[i])) {
      return true;
    }
  }
  return false;
}
