import { useId, useMemo } from 'react';
import type { WindowScore } from '../api/types';
import { bandOfWindow, type BandKey } from '../lib/band';
import { resamplePeaks } from '../lib/peaks';
import { useT } from '../i18n';

const BINS = 120;
const W = 600;
const BAR_AREA = 96;
const STRIP_Y = BAR_AREA + 4;
const STRIP_H = 10;

interface Props {
  peaks: number[] | null;
  duration: number | null;
  windows: WindowScore[];
}

/**
 * Waveform from coarse peaks. Each bar takes the colour of the highest-scoring window that
 * covers it, and a strip underneath repeats it (hatched = suspicious), so colour is not the
 * only cue.
 */
export function Waveform({ peaks, duration, windows }: Props) {
  const t = useT();
  const hatchId = useId();

  const bars = useMemo(() => {
    if (!peaks || peaks.length === 0 || !duration) return null;
    const pooled = resamplePeaks(peaks, BINS);
    let max = 0.0001;
    for (const p of pooled) if (p > max) max = p;
    return pooled.map((p, i) => {
      const at = ((i + 0.5) / pooled.length) * duration;
      let worst: number | null = null;
      for (const w of windows) {
        if (w.score !== null && at >= w.start && at < w.end) worst = worst === null ? w.score : Math.max(worst, w.score);
      }
      return { h: Math.max(2, (p / max) * (BAR_AREA - 6)), band: bandOfWindow(worst) as BandKey | null };
    });
  }, [peaks, duration, windows]);

  if (!bars || !duration) {
    return (
      <section className="grp pad wavecard" aria-labelledby="wave-h">
        <h2 id="wave-h" className="in-title">
          {t('waveTitle')}
        </h2>
        <p className="muted">{t('waveNone')}</p>
      </section>
    );
  }

  const suspicious = windows.filter((w) => bandOfWindow(w.score) === 'synthetic').length;
  const bw = W / bars.length;
  const dotsId = `${hatchId}-dots`;
  // Hatched = suspicious, dotted = unclear, solid = low, so the strip works without colour.
  const stripFill = (b: BandKey | null) =>
    b === 'synthetic' ? `url(#${hatchId})` : b === 'unclear' ? `url(#${dotsId})` : b === 'real' ? 'var(--real-bar)' : 'var(--wave-none)';

  return (
    <section className="grp pad wavecard" aria-labelledby="wave-h">
      <h2 id="wave-h" className="in-title">
        {t('waveTitle')}
      </h2>
      <svg
        className="wave"
        viewBox={`0 0 ${W} ${STRIP_Y + STRIP_H}`}
        preserveAspectRatio="none"
        role="img"
        aria-label={suspicious > 0 ? t('waveAria', { n: suspicious }) : t('waveAriaNone')}
      >
        <defs>
          <pattern id={hatchId} width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <rect width="6" height="6" fill="var(--synth-bg)" />
            <line x1="0" y1="0" x2="0" y2="6" stroke="var(--synth-bar)" strokeWidth="3" />
          </pattern>
          <pattern id={dotsId} width="6" height="6" patternUnits="userSpaceOnUse">
            <rect width="6" height="6" fill="var(--unclear-bg)" />
            <circle cx="3" cy="3" r="1.7" fill="var(--unclear-bar)" />
          </pattern>
        </defs>
        {bars.map((b, i) => (
          <rect
            key={i}
            x={i * bw + 0.6}
            y={(BAR_AREA - b.h) / 2}
            width={Math.max(0.5, bw - 1.2)}
            height={b.h}
            rx={1}
            className={`wv wv--${b.band ?? 'none'}`}
          />
        ))}
        {bars.map((b, i) => (
          <rect key={`s${i}`} x={i * bw} y={STRIP_Y} width={bw + 0.2} height={STRIP_H} fill={stripFill(b.band)} />
        ))}
      </svg>
      <div className="wave__axis" aria-hidden="true">
        <span>{t('waveSeconds', { s: 0 })}</span>
        <span>{t('waveSeconds', { s: duration.toFixed(1) })}</span>
      </div>
      <ul className="legend">
        <li>
          <span className="swatch swatch--real" aria-hidden="true" />
          {t('waveLow')}
        </li>
        <li>
          <span className="swatch swatch--unclear" aria-hidden="true" />
          {t('waveMid')}
        </li>
        <li>
          <span className="swatch swatch--synthetic" aria-hidden="true" />
          {t('waveHigh')}
        </li>
      </ul>
    </section>
  );
}
