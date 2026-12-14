import { useEffect, useRef, useState } from 'react';
import { REAL_BELOW, SYNTHETIC_ABOVE, clamp, type BandKey } from '../lib/band';
import { useT } from '../i18n';
import { BandIcon } from './icons';

const R = 86;
const C = 2 * Math.PI * R;
const reduced = () =>
  typeof window !== 'undefined' && window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;

/** Counts a number up (or down) to `to` with an ease-out, like the Activity rings. */
function useCountTo(to: number | null): number | null {
  const [shown, setShown] = useState<number | null>(to === null ? null : 0);
  const from = useRef(0);
  useEffect(() => {
    if (to === null) {
      setShown(null);
      from.current = 0;
      return;
    }
    if (reduced()) {
      setShown(to);
      from.current = to;
      return;
    }
    const a = from.current;
    const t0 = performance.now();
    let raf = 0;
    const step = (t: number) => {
      const k = Math.min(1, (t - t0) / 900);
      const v = Math.round(a + (to - a) * (1 - Math.pow(1 - k, 3)));
      from.current = v;
      setShown(v);
      if (k < 1) raf = requestAnimationFrame(step);
    };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [to]);
  return shown;
}

/** The score ring: fills to the score in the band's colour, the number counts up inside. */
export function Ring({
  score,
  band,
  label,
  small = false,
  ariaLabel,
}: {
  score: number | null;
  band: BandKey | null;
  label: string;
  small?: boolean;
  ariaLabel?: string;
}) {
  const [offset, setOffset] = useState(C);
  useEffect(() => {
    if (score === null) {
      setOffset(C);
      return;
    }
    // One frame at empty first, so the fill animates on the first score too.
    const id = requestAnimationFrame(() => setOffset(C * (1 - clamp(score, 0, 100) / 100)));
    return () => cancelAnimationFrame(id);
  }, [score]);
  const shown = useCountTo(score);

  return (
    <div
      className={`ring${small ? ' ring--sm' : ''}${band ? ` ring--${band}` : ''}`}
      role={ariaLabel ? 'img' : undefined}
      aria-label={ariaLabel}
    >
      <svg viewBox="0 0 200 200" aria-hidden="true" focusable="false">
        <circle className="ring__track" cx="100" cy="100" r={R} fill="none" strokeWidth="22" />
        <circle
          className="ring__fill"
          cx="100"
          cy="100"
          r={R}
          fill="none"
          strokeWidth="22"
          strokeLinecap="round"
          strokeDasharray={C}
          strokeDashoffset={offset}
        />
      </svg>
      <div className="ring__num" aria-hidden={ariaLabel ? true : undefined}>
        <b>{shown === null ? '–' : shown}</b>
        <span>{label}</span>
      </div>
    </div>
  );
}

/** Indeterminate ring used while waiting for the server. */
export function Spinner() {
  return (
    <div className="ring ring--sm ring--spin" aria-hidden="true">
      <svg viewBox="0 0 200 200" focusable="false">
        <circle className="ring__track" cx="100" cy="100" r={R} fill="none" strokeWidth="22" />
        <circle
          className="ring__fill"
          cx="100"
          cy="100"
          r={R}
          fill="none"
          strokeWidth="22"
          strokeLinecap="round"
          strokeDasharray={`${C * 0.28} ${C}`}
        />
      </svg>
    </div>
  );
}

/** 0 to 100 bar split at 30 and 70, with a knob that slides to the score. */
export function ScoreScale({ score }: { score: number | null }) {
  const t = useT();
  const [left, setLeft] = useState(0);
  useEffect(() => {
    if (score === null) return;
    const id = setTimeout(() => setLeft(clamp(score, 0, 100)), 150);
    return () => clearTimeout(id);
  }, [score]);
  return (
    <div className="scale" aria-hidden="true">
      <div
        className="scale__bar"
        style={{
          gridTemplateColumns: `${REAL_BELOW}fr ${SYNTHETIC_ABOVE - REAL_BELOW}fr ${100 - SYNTHETIC_ABOVE}fr`,
        }}
      >
        <i className="scale__seg--real" />
        <i className="scale__seg--unclear" />
        <i className="scale__seg--synthetic" />
        {score !== null && <span className="scale__knob" style={{ left: `${left}%` }} />}
      </div>
      <div
        className="scale__labels"
        style={{
          gridTemplateColumns: `${REAL_BELOW}fr ${SYNTHETIC_ABOVE - REAL_BELOW}fr ${100 - SYNTHETIC_ABOVE}fr`,
        }}
      >
        <span>{t('scaleReal')}</span>
        <span>{t('scaleMid')}</span>
        <span>{t('scaleSynth')}</span>
      </div>
    </div>
  );
}

/** A band as icon + text, so colour is never the only signal. */
export function BandChip({ band }: { band: BandKey }) {
  const t = useT();
  return (
    <span className={`chip chip--${band}`}>
      <BandIcon band={band} />
      <span>{t(`band_${band}` as const)}</span>
    </span>
  );
}

/** "Confidence N%" outside the middle band; in the middle band, say it is too close to call. */
export function confidenceText(score: number, band: BandKey, t: ReturnType<typeof useT>): string {
  if (band === 'synthetic') return t('confidence', { n: score });
  if (band === 'real') return t('confidence', { n: 100 - score });
  return t('confidenceMid');
}
