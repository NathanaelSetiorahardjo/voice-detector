export type BandKey = 'real' | 'unclear' | 'synthetic';

// Same cut-offs as the backend (configs/app.yaml `bands`): under 30 = likely real,
// over 70 = likely synthetic, 30 and 70 themselves = unclear.
export const REAL_BELOW = 30;
export const SYNTHETIC_ABOVE = 70;

export function bandOfScore(score100: number): BandKey {
  if (score100 < REAL_BELOW) return 'real';
  if (score100 > SYNTHETIC_ABOVE) return 'synthetic';
  return 'unclear';
}

const API_BANDS: Record<string, BandKey> = {
  'likely real': 'real',
  unclear: 'unclear',
  'likely synthetic': 'synthetic',
};

/** Trust the backend's band string when we know it; otherwise derive it from the score. */
export function resolveBand(
  apiBand: string | null | undefined,
  score100: number | null,
): BandKey | null {
  if (apiBand && Object.hasOwn(API_BANDS, apiBand)) return API_BANDS[apiBand]!;
  return score100 === null ? null : bandOfScore(score100);
}

/** Band of one window score (0 to 1), using the same cut-offs as the file score. */
export function bandOfWindow(score: number | null): BandKey | null {
  return score === null ? null : bandOfScore(Math.round(score * 100));
}

export function clamp(n: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, n));
}
