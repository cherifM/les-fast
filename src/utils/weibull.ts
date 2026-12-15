// Weibull distribution fit (MLE) for wind-speed samples, plus PDF helpers.
// Used by AepPanel to replace the fixed Rayleigh (k=2) assumption with a
// distribution fitted to the uploaded ERA5 records.

export interface WeibullFit {
  /** Shape parameter (≈2 for Rayleigh; offshore typically 2.0–2.4) */
  k: number;
  /** Scale parameter c in m/s (mean = c·Γ(1+1/k)) */
  c: number;
  /** Mean of the fitted samples */
  mean: number;
  /** Number of samples used */
  n: number;
}

/** Weibull PDF at speed v (m/s). */
export function weibullPDF(v: number, k: number, c: number): number {
  if (v < 0 || c <= 0 || k <= 0) return 0;
  if (v === 0) return k > 1 ? 0 : 1 / c;
  const x = v / c;
  return (k / c) * Math.pow(x, k - 1) * Math.exp(-Math.pow(x, k));
}

/**
 * Maximum-likelihood Weibull fit via Newton iteration on the shape equation
 *   1/k + mean(ln v) − Σv^k·ln v / Σv^k = 0,   c = (mean(v^k))^(1/k).
 * Returns null for degenerate inputs (<10 positive samples or zero variance).
 */
export function fitWeibull(speeds: number[]): WeibullFit | null {
  const v = speeds.filter((s) => Number.isFinite(s) && s > 0);
  const n = v.length;
  if (n < 10) return null;
  const mean = v.reduce((s, x) => s + x, 0) / n;
  const variance = v.reduce((s, x) => s + (x - mean) ** 2, 0) / n;
  if (!(variance > 0)) return null;

  const lnv = v.map((x) => Math.log(x));
  const meanLn = lnv.reduce((s, x) => s + x, 0) / n;

  let k = 2; // Rayleigh initial guess
  for (let iter = 0; iter < 100; iter++) {
    let sumVk = 0,
      sumVkLn = 0,
      sumVkLn2 = 0;
    for (let i = 0; i < n; i++) {
      const vk = Math.pow(v[i], k);
      sumVk += vk;
      sumVkLn += vk * lnv[i];
      sumVkLn2 += vk * lnv[i] * lnv[i];
    }
    const ratio = sumVkLn / sumVk;
    const f = 1 / k + meanLn - ratio;
    // f'(k) = −1/k² − [Σv^k(lnv)²·Σv^k − (Σv^k lnv)²] / (Σv^k)²
    const fp = -1 / (k * k) - (sumVkLn2 * sumVk - sumVkLn ** 2) / (sumVk * sumVk);
    if (!Number.isFinite(fp) || fp === 0) break;
    const step = f / fp;
    k -= step;
    if (!Number.isFinite(k) || k <= 0) {
      k = 2;
      break;
    }
    k = Math.min(6, Math.max(0.3, k));
    if (Math.abs(step) < 1e-10) break;
  }

  const sumVk = v.reduce((s, x) => s + Math.pow(x, k), 0);
  const c = Math.pow(sumVk / n, 1 / k);
  if (!Number.isFinite(c) || c <= 0) return null;
  return { k, c, mean, n };
}
