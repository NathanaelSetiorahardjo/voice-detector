import NumberFlow from '@number-flow/react';
import { useEffect, useState } from 'react';
import { REAL_BELOW, SYNTHETIC_ABOVE, clamp, type BandKey } from '../lib/band';
import { useT } from '../i18n';
import { BandIcon } from './icons';

/**
 * The score as rolling digits (NumberFlow). It starts at 0 and rolls to the score, and rolls
 * again whenever the score changes (the live score every 2 s).
 */
export function ScoreNumber({ score, className }: { score: number | null; className?: string }) {
  const [shown, setShown] = useState(0);
  useEffect(() => {
    if (score === null) return;
    const id = setTimeout(() => setShown(clamp(Math.round(score), 0, 100)), 120);
    return () => clearTimeout(id);
  }, [score]);
  if (score === null) return <span className={className}>–</span>;
  return (
    <span className={className} aria-hidden="true">
      <NumberFlow value={shown} willChange />
    </span>
  );
}

/** Waiting animation: a rose dot breathing inside a slowly turning dashed ring. */
export function Spinner() {
  return (
    <div className="spin" aria-hidden="true">
      <i />
      <i />
      <i />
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
