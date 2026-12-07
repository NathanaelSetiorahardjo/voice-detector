import { useMemo, useState } from 'react';
import type { ApiWarning, WindowScore } from '../api/types';
import { bandOfWindow, resolveBand, type BandKey } from '../lib/band';
import { categoriesOf, findScamHits, segmentTranscript, type ScamCategory, type ScamHit } from '../lib/scam';
import type { ResultView } from '../lib/view';
import { useLang, useLangName, useT } from '../i18n';
import { BandChip, ScoreScale } from './ScoreScale';
import { IconInfo } from './icons';
import { DummyBanner, Screen } from './Shell';
import { Waveform } from './Waveform';

function ScoreGauge({ score, band }: { score: number; band: BandKey }) {
  const t = useT();
  return (
    <section className={`card gauge gauge--${band}`} aria-labelledby="gauge-h">
      <h2 id="gauge-h" className="card__title">
        {t('resScoreLabel')}
      </h2>
      <p className="gauge__num" role="img" aria-label={t('scaleAria', { score, band: t(`band_${band}` as const) })}>
        <span className="gauge__big">{score}</span>
        <span className="gauge__of">/100</span>
      </p>
      <BandChip band={band} />
      <p className="gauge__desc">{t(`bandDesc_${band}` as const)}</p>
      <ScoreScale score={score} />
      <p className="estimate">{t('estimate')}</p>
      {band === 'real' && <p className="note note--caution">{t('cautionReal')}</p>}
    </section>
  );
}

function Warnings({ warnings }: { warnings: ApiWarning[] }) {
  const t = useT();
  const text = (w: ApiWarning): string => {
    switch (w.code) {
      case 'too_noisy':
        return t('warnTooNoisy');
      case 'truncated':
        return t('warnTruncated');
      case 'no_speech':
        return t('warnNoSpeech');
      case 'falling_behind':
        return t('warnFalling');
      default:
        return w.message;
    }
  };
  if (warnings.length === 0) return null;
  return (
    <ul className="warnings">
      {warnings.map((w) => (
        <li key={w.code} className="note note--warn">
          <IconInfo />
          <span>{text(w)}</span>
        </li>
      ))}
    </ul>
  );
}

function WindowScores({ windows }: { windows: WindowScore[] }) {
  const t = useT();
  const [all, setAll] = useState(false);
  const LIMIT = 6;
  const shown = all ? windows : windows.slice(0, LIMIT);
  const word = (b: BandKey) => t(b === 'real' ? 'winLow' : b === 'unclear' ? 'winMid' : 'winHigh');
  return (
    <section className="card" aria-labelledby="win-h">
      <h2 id="win-h" className="card__title">
        {t('winTitle')}
      </h2>
      <table className="wtable">
        <caption className="visually-hidden">{t('winTitle')}</caption>
        <thead>
          <tr>
            <th scope="col">{t('winTime')}</th>
            <th scope="col">{t('winScore')}</th>
          </tr>
        </thead>
        <tbody>
          {shown.map((w) => {
            const b = bandOfWindow(w.score);
            return (
              <tr key={w.start}>
                <th scope="row">
                  {w.start.toFixed(1)}–{w.end.toFixed(1)} s
                </th>
                <td>
                  {w.score === null || b === null ? (
                    <span className="muted">{t('winNoSpeech')}</span>
                  ) : (
                    <>
                      <span className="wscore">{Math.round(w.score * 100)}</span>
                      <span className={`wtag wtag--${b}`}>{word(b)}</span>
                      <span className="wbar" aria-hidden="true">
                        <span className={`wbar__fill wbar__fill--${b}`} style={{ width: `${Math.round(w.score * 100)}%` }} />
                      </span>
                    </>
                  )}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
      {windows.length > LIMIT && (
        <button type="button" className="link" onClick={() => setAll((v) => !v)} aria-expanded={all}>
          {all ? t('winShowLess') : t('winShowAll', { n: windows.length })}
        </button>
      )}
    </section>
  );
}

/** Scam-phrase flags: separate from the score, and they never change it. */
function ScamFlags({ hits }: { hits: ScamHit[] }) {
  const t = useT();
  const cats = categoriesOf(hits);
  const phrasesOf = (c: ScamCategory) => [...new Set(hits.filter((h) => h.category === c).map((h) => h.phrase))];
  return (
    <section className="card card--plain" aria-labelledby="scam-h">
      <h2 id="scam-h" className="card__title">
        {t('scamTitle')}
      </h2>
      <p className="muted small">{t('scamNote')}</p>
      {cats.length === 0 ? (
        <>
          <p>{t('scamNone')}</p>
          <p className="muted small">{t('scamNoneCaution')}</p>
        </>
      ) : (
        <ul className="flags">
          {cats.map((c) => (
            <li key={c}>
              <strong>{t(`scamCat_${c}` as const)}</strong>
              <span className="flags__phrases">{phrasesOf(c).map((p) => `“${p}”`).join(', ')}</span>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}

function AdvicePanel() {
  const t = useT();
  return (
    <section className="card card--advice" aria-labelledby="advice-h">
      <h2 id="advice-h" className="card__title">
        {t('adviceTitle')}
      </h2>
      <ol className="advice">
        <li>{t('advice1')}</li>
        <li>{t('advice2')}</li>
        <li>{t('advice3')}</li>
        <li>{t('advice4')}</li>
        <li>{t('advice5')}</li>
      </ol>
    </section>
  );
}

export function ResultScreen({ view, onAgain }: { view: ResultView; onAgain: () => void }) {
  const t = useT();
  const { lang } = useLang();
  const langName = useLangName();
  const { result, sample } = view;
  const band = resolveBand(result.band, result.score_0_100) ?? 'unclear';
  const hits = useMemo(() => findScamHits(result.transcript), [result.transcript]);
  const segments = useMemo(() => segmentTranscript(result.transcript, hits), [result.transcript, hits]);
  const dummy = result.warnings.some((w) => w.code === 'dummy_scorer');
  const warnings = result.warnings.filter((w) => w.code !== 'dummy_scorer');
  const mismatch = sample && sample.language !== result.language;

  return (
    <Screen title={t('resTitle')} className="result">
      <DummyBanner show={dummy} />
      <ScoreGauge score={result.score_0_100} band={band} />
      <Warnings warnings={warnings} />
      <Waveform peaks={view.peaks} duration={view.duration} windows={result.windows} />
      <WindowScores windows={result.windows} />
      <ScamFlags hits={hits} />
      <AdvicePanel />

      <section className="card" aria-labelledby="trans-h">
        <h2 id="trans-h" className="card__title">
          {t('transTitle')}
        </h2>
        {result.transcript ? (
          <p className="transcript">
            {segments.map((s, i) =>
              s.hit ? (
                <mark key={i} className="mark">
                  {s.text}
                </mark>
              ) : (
                <span key={i}>{s.text}</span>
              ),
            )}
          </p>
        ) : (
          <p className="muted">{t('transEmpty')}</p>
        )}
        <p className="muted small">{t('transLang', { lang: langName(result.language) })}</p>
        {mismatch && (
          <p className="note note--warn">
            {t('sampleLangMismatch', { lang: langName(sample.language), serverLang: langName(result.language) })}
          </p>
        )}
      </section>

      {sample && (
        <p className="note">
          {sample.kind === 'real' ? t('sampleKnownReal') : t('sampleKnownFake')}{' '}
          {t('sampleSource', { source: sample.source, licence: sample.licence })}
          <span className="visually-hidden"> ({sample.title[lang]})</span>
        </p>
      )}

      <p className="muted small">{t('resMeta', { ms: result.latency_ms })}</p>
      <button type="button" className="btn btn--primary" onClick={onAgain}>
        {t('again')}
      </button>
    </Screen>
  );
}
