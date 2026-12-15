// Monte Carlo uncertainty quantification for farm AEP.
//
// Propagates three uncertainty sources through the deterministic AEP
// calculation (distribution probs × power curve):
//   σ_IAV   ≈ 6%   interannual variability of the long-term mean wind speed
//   σ_meas  ≈ 2.5% anemometer/measurement uncertainty on recorded speeds
//   σ_wake  ≈ 7.5% wake-model uncertainty on effective farm power
// Speed uncertainties combine (they both scale the speed axis) into a single
// speed-scale factor ~ N(1, sqrt(σ_IAV² + σ_meas²)); reports P10/P50/P90.

/** Turbine power curve: cubic below rated, rated above (shared with AepPanel). */
export function pcTurbine(v: number, pRated: number, vRated = 12, vIn = 3, vOut = 25): number {
  if (v < vIn || v > vOut) return 0;
  if (v >= vRated) return pRated;
  return pRated * Math.pow((v - vIn) / (vRated - vIn), 3);
}

/**
 * Deterministic farm AEP (Wh/yr) for normalised bin probabilities over
 * 1 m/s bins 0..25 and a farm rated power.
 */
export function computeFarmAep(probs: number[], farmPRated: number, vRated: number): number {
  const total = probs.reduce((s, p) => s + p, 0);
  if (total <= 0) return 0;
  let power = 0;
  for (let v = 0; v < probs.length; v++) {
    power += (probs[v] / total) * pcTurbine(v, farmPRated, vRated);
  }
  return 8760 * power;
}

/**
 * Resample bin probabilities under a speed scale factor: if every speed is
 * multiplied by `scale`, the density transforms as p'(v) = p(v/scale)/scale.
 * Bins are 1 m/s wide at integer speeds; linear interpolation, renormalised.
 */
export function scaleProbs(probs: number[], scale: number): number[] {
  const out = new Array(probs.length).fill(0);
  if (scale <= 0 || !Number.isFinite(scale)) return out;
  for (let v = 0; v < probs.length; v++) {
    const src = v / scale;
    const i0 = Math.floor(src);
    const frac = src - i0;
    const p0 = probs[i0] ?? 0;
    const p1 = probs[i0 + 1] ?? 0;
    out[v] = ((1 - frac) * p0 + frac * p1) / scale;
  }
  const total = out.reduce((s, p) => s + p, 0);
  if (total > 0) for (let i = 0; i < out.length; i++) out[i] /= total;
  return out;
}

/** Interpolated percentile of a SORTED array (q in [0,1]). */
export function percentile(sorted: number[], q: number): number {
  if (sorted.length === 0) return 0;
  const pos = q * (sorted.length - 1);
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  if (lo === hi) return sorted[lo];
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

/** mulberry32 PRNG — small, fast, seedable (deterministic MC runs). */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Standard-normal samples via Box–Muller on the supplied RNG. */
function gaussian(rng: () => number): number {
  let u = rng();
  while (u <= 0) u = rng();
  const v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

export interface McResult {
  p10: number;
  p50: number;
  p90: number;
  mean: number;
  samples: number;
  /** Mini-histogram of sampled AEPs (Wh/yr): bin edges (nBins+1) and counts. */
  histEdges: number[];
  histCounts: number[];
}

export interface McOptions {
  /** Normalised bin probabilities (1 m/s bins from 0). */
  probs: number[];
  farmPRated: number;
  vRated: number;
  samples?: number; // default 1000
  seed?: number; // default 42
  speedSigma?: number; // default sqrt(0.06² + 0.025²) ≈ 0.065
  wakeSigma?: number; // default 0.075
}

/** Run the Monte Carlo AEP propagation. Returns P10/P50/P90/mean in Wh/yr. */
export function monteCarloAep(opts: McOptions): McResult {
  const {
    probs,
    farmPRated,
    vRated,
    samples = 1000,
    seed = 42,
    speedSigma = Math.sqrt(0.06 ** 2 + 0.025 ** 2),
    wakeSigma = 0.075,
  } = opts;
  const rng = mulberry32(seed);
  const values: number[] = new Array(samples);
  for (let i = 0; i < samples; i++) {
    const speedScale = Math.min(1.4, Math.max(0.7, 1 + speedSigma * gaussian(rng)));
    const wakeFactor = Math.min(1.3, Math.max(0.7, 1 + wakeSigma * gaussian(rng)));
    const scaled = scaleProbs(probs, speedScale);
    values[i] = computeFarmAep(scaled, farmPRated, vRated) * wakeFactor;
  }
  values.sort((a, b) => a - b);
  const mean = values.reduce((s, x) => s + x, 0) / Math.max(values.length, 1);

  // Mini-histogram (16 bins between min and max sample)
  const nBins = 16;
  const lo = values[0] ?? 0;
  const hi = values[values.length - 1] ?? lo;
  const histEdges: number[] = [];
  const histCounts: number[] = new Array(nBins).fill(0);
  if (hi > lo) {
    const width = (hi - lo) / nBins;
    for (let i = 0; i <= nBins; i++) histEdges.push(lo + i * width);
    for (const v of values) {
      const idx = Math.min(nBins - 1, Math.floor((v - lo) / width));
      histCounts[idx]++;
    }
  } else {
    histEdges.push(lo, hi);
    histCounts[0] = values.length;
  }

  return {
    p10: percentile(values, 0.1),
    p50: percentile(values, 0.5),
    p90: percentile(values, 0.9),
    mean,
    samples,
    histEdges,
    histCounts,
  };
}
