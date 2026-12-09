import { REAL_BELOW, SYNTHETIC_ABOVE, clamp, type BandKey } from '../lib/band';
import { useT } from '../i18n';
import { BandIcon } from './icons';

/** 0 to 100 bar split at 30 and 70, with a marker. Used by the result and the live meter. */
export function ScoreScale({ score }: { score: number | null }) {
  return (
    <div className="scale" aria-hidden="true">
      <div className="scale__track">
        <div className="scale__bar">
          <span className="scale__seg scale__seg--real" style={{ flexBasis: `${REAL_BELOW}%` }} />
          <span className="scale__seg scale__seg--unclear" style={{ flexBasis: `${SYNTHETIC_ABOVE - REAL_BELOW}%` }} />
          <span className="scale__seg scale__seg--synthetic" style={{ flexBasis: `${100 - SYNTHETIC_ABOVE}%` }} />
        </div>
        {score !== null && <span className="scale__marker" style={{ left: `${clamp(score, 0, 100)}%` }} />}
      </div>
      <div className="scale__ticks">
        <span style={{ left: '0%' }}>0</span>
        <span style={{ left: `${REAL_BELOW}%` }}>{REAL_BELOW}</span>
        <span style={{ left: `${SYNTHETIC_ABOVE}%` }}>{SYNTHETIC_ABOVE}</span>
        <span style={{ left: '100%' }}>100</span>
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
