import { useEffect, useMemo, useState } from 'react';
import type { ApiWarning, WindowScore } from '../api/types';
import { resolveBand, type BandKey } from '../lib/band';
import { categoriesOf, findScamHits, segmentTranscript, type ScamCategory, type ScamHit } from '../lib/scam';
import type { ResultView } from '../lib/view';
import { useLang, useLangName, useT } from '../i18n';
import { Ring, ScoreScale, confidenceText } from './ScoreScale';
import { IconInfo } from './icons';
import { BottomBar, DummyBanner, Screen, useGlowBand } from './Shell';
import { WindowRows } from './WindowRows';
import { Waveform } from './Waveform';

function ScoreGauge({ score, band }: { score: number; band: BandKey }) {
  const t = useT();
  const [shown, setShown] = useState<number | null>(null);
  useEffect(() => {
    const id = setTimeout(() => setShown(score), 150);
    return () => clearTimeout(id);
  }, [score]);
  return (
    <section className="gauge" aria-labelledby="gauge-h">
      <h2 id="gauge-h" className="visually-hidden">
        {t('resScoreLabel')}
      </h2>
      <div className="ringbox pop">
        <Ring
          score={shown}
          band={band}
          label={t('ringOf')}
          ariaLabel={t('scaleAria', { score, band: t(`band_${band}` as const) })}
        />
        <p className="verdict">{t(`verdict_${band}` as const)}</p>
        <p className="conf">{confidenceText(score, band, t)}</p>
        <span className="pill">{t('estimate')}</span>
      </div>
      <ScoreScale score={score} />
      <p className="ft ft--c">{t(`bandDesc_${band}` as const)}</p>
      {band === 'real' && <p className="banner banner--dummy">{t('cautionReal')}</p>}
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
        <li key={w.code} className="banner banner--dummy">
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
  return (
    <section aria-labelledby="win-h">
      <h2 id="win-h" className="hd">
        {t('winTitle')}
      </h2>
      <WindowRows windows={shown} />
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
    <section aria-labelledby="scam-h">
      <h2 id="scam-h" className="hd">
        {t('scamTitle')}
      </h2>
      <ul className="grp list">
        {cats.length === 0 ? (
          <li className="row row--static">
            <span className="ic" style={{ background: 'var(--grey)' }} aria-hidden="true">
              ✓
            </span>
            <span className="row__tx">
              {t('scamNone')}
              <small>{t('scamNoneCaution')}</small>
            </span>
          </li>
        ) : (
          cats.map((c) => (
            <li key={c} className="row row--static">
              <span className="ic" style={{ background: 'var(--orange)' }} aria-hidden="true">
                !
              </span>
              <span className="row__tx">
                {t(`scamCat_${c}` as const)}
                <small>{phrasesOf(c).map((p) => `“${p}”`).join(', ')}</small>
              </span>
            </li>
          ))
        )}
      </ul>
      <p className="ft">{t('scamNote')}</p>
    </section>
  );
}

const ADVICE = [
  ['advice1', '☎'],
  ['advice2', '#'],
  ['advice3', '¤'],
  ['advice4', '?'],
  ['advice5', '♡'],
] as const;

function AdvicePanel({ band }: { band: BandKey }) {
  const t = useT();
  const tint = band === 'synthetic' ? 'var(--red)' : band === 'unclear' ? 'var(--orange)' : 'var(--green)';
  return (
    <section aria-labelledby="advice-h">
      <h2 id="advice-h" className="hd">
        {t('adviceTitle')}
      </h2>
      <ol className="grp list">
        {ADVICE.map(([k, icon]) => (
          <li key={k} className="row row--static">
            <span className="ic" style={{ background: tint }} aria-hidden="true">
              {icon}
            </span>
            <span className="row__tx">{t(k)}</span>
          </li>
        ))}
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

  useGlowBand(band);

  return (
    <Screen title={t('resTitle')} hideTitle className="result">
      <DummyBanner show={dummy} />
      <div className="res">
        <div className="col col--sticky">
          <ScoreGauge score={result.score_0_100} band={band} />
          <Warnings warnings={warnings} />
        </div>
        <div className="col">
          <Waveform peaks={view.peaks} duration={view.duration} windows={result.windows} />
          <WindowScores windows={result.windows} />

          <section aria-labelledby="trans-h">
            <h2 id="trans-h" className="hd">
              {t('transTitle')}
            </h2>
            <div className="grp pad">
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
            </div>
            <p className="ft">{t('transLang', { lang: langName(result.language) })}</p>
            {mismatch && (
              <p className="banner banner--dummy">
                {t('sampleLangMismatch', { lang: langName(sample.language), serverLang: langName(result.language) })}
              </p>
            )}
          </section>

          <ScamFlags hits={hits} />
          <AdvicePanel band={band} />

          {sample && (
            <p className="ft">
              {sample.kind === 'real' ? t('sampleKnownReal') : t('sampleKnownFake')}{' '}
              {t('sampleSource', { source: sample.source, licence: sample.licence })}
              <span className="visually-hidden"> ({sample.title[lang]})</span>
            </p>
          )}
          <p className="ft">{t('resMeta', { ms: result.latency_ms })}</p>
        </div>
      </div>
      <BottomBar>
        <button type="button" className="btn btn--pri" onClick={onAgain}>
          {t('again')}
        </button>
      </BottomBar>
    </Screen>
  );
}
