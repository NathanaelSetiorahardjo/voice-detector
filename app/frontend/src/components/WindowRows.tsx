import { useEffect, useRef } from 'react';
import type { WindowScore } from '../api/types';
import { bandOfWindow } from '../lib/band';
import { useT } from '../i18n';

function fmt(sec: number): string {
  const s = Math.max(0, Math.floor(sec));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
}

/** One row per 4 s window: time, a bar that grows in, and the score in the band's colour. */
export function WindowRows({ windows, follow = false }: { windows: WindowScore[]; follow?: boolean }) {
  const t = useT();
  const box = useRef<HTMLUListElement>(null);
  useEffect(() => {
    if (follow && box.current) box.current.scrollTop = box.current.scrollHeight;
  }, [follow, windows.length]);

  return (
    <ul className="grp wins" ref={box} aria-label={t('winTitle')}>
      {windows.map((w) => {
        const b = bandOfWindow(w.score);
        const pct = w.score === null ? 0 : Math.round(w.score * 100);
        return (
          <li key={`${w.start}-${w.end}`} className={`wrow${b ? ` wrow--${b}` : ''}`}>
            <span className="wrow__t">
              {fmt(w.start)}–{fmt(w.end)}
            </span>
            {w.score === null || b === null ? (
              <span className="wrow__none">{t('winNoSpeech')}</span>
            ) : (
              <>
                <span className="wrow__b" aria-hidden="true">
                  <i style={{ width: `${pct}%` }} />
                </span>
                <span className="wrow__s">
                  {pct}
                  <span className="visually-hidden">
                    {' '}
                    ({t(b === 'real' ? 'winLow' : b === 'unclear' ? 'winMid' : 'winHigh')})
                  </span>
                </span>
              </>
            )}
          </li>
        );
      })}
    </ul>
  );
}
