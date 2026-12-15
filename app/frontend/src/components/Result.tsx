import { useMemo, useState } from 'react';
import type { ApiWarning, WindowScore } from '../api/types';
import { resolveBand, type BandKey } from '../lib/band';
import { categoriesOf, findScamHits, segmentTranscript, type ScamCategory, type ScamHit } from '../lib/scam';
import type { ResultView } from '../lib/view';
import { useLang, useLangName, useT } from '../i18n';
import { useMedia } from '../hooks/use-media';
import { ScoreNumber, ScoreScale, confidenceText } from './ScoreScale';
import {
  IconCheck,
  IconChevron,
  IconFlag,
  IconHeart,
  IconInfo,
  IconKey,
  IconPhone,
  IconQuestion,
  IconWallet,
} from './icons';
import { BottomBar, DummyBanner, Screen, useGlowBand } from './Shell';
import { WindowRows } from './WindowRows';
import { WerCard } from './WerCard';
import { Waveform } from './Waveform';
import { Button } from './ui/button';
import { Drawer, DrawerContent, DrawerTitle, DrawerTrigger } from './ui/drawer';

function ScoreGauge({ score, band }: { score: number; band: BandKey }) {
  const t = useT();
  return (
    <section className="gauge" aria-labelledby="gauge-h">
      <h2 id="gauge-h" className="visually-hidden">
        {t('resScoreLabel')}
      </h2>
      <div
        className={`verdict verdict--${band}`}
        role="img"
        aria-label={t('scaleAria', { score, band: t(`band_${band}` as const) })}
      >
        <div className="verdict__big">
          <ScoreNumber score={score} className="verdict__num" />
          <span className="verdict__of">{t('ringOf')}</span>
        </div>
        <p className="verdict__v">{t(`verdict_${band}` as const)}</p>
        <p className="verdict__c">{confidenceText(score, band, t)}</p>
        <span className="est">{t('estimate')}</span>
      </div>
      <ScoreScale score={score} />
      <p className="desc">{t(`bandDesc_${band}` as const)}</p>
      {band === 'real' && (
        <p className="banner">
          <IconInfo />
          <span>{t('cautionReal')}</span>
        </p>
      )}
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
        <li key={w.code} className="banner">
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
            <span className="ic ic--ok" aria-hidden="true">
              <IconCheck />
            </span>
            <span className="row__tx">
              {t('scamNone')}
              <small>{t('scamNoneCaution')}</small>
            </span>
          </li>
        ) : (
          cats.map((c) => (
            <li key={c} className="row row--static">
              <span className="ic ic--flag" aria-hidden="true">
                <IconFlag />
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
  ['advice1', IconPhone],
  ['advice2', IconKey],
  ['advice3', IconWallet],
  ['advice4', IconQuestion],
  ['advice5', IconHeart],
] as const;

function AdvicePanel() {
  const t = useT();
  return (
    <section aria-labelledby="advice-h">
      <h2 id="advice-h" className="hd">
        {t('adviceTitle')}
      </h2>
      <ol className="grp list">
        {ADVICE.map(([k, Icon]) => (
          <li key={k} className="row row--static">
            <span className="ic" aria-hidden="true">
              <Icon />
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
  const mismatch = sample && !result.language_detected && sample.language !== result.language;
  const phone = useMedia('(max-width: 720px)');

  useGlowBand(band);

  // Task 1 transcript test (started from its own section on Home): the WER comes first, and the
  // deepfake verdict stays visible as a small card, so the test never looks like the main feature.
  if (view.script) {
    return (
      <Screen title={t('werResTitle')} className="result result--wer">
        <p className="lead">
          {t('werTestShort')} · {t(view.script === 'A' ? 'scriptA' : 'scriptB')}
        </p>
        <DummyBanner show={dummy} />
        <WerCard script={view.script} transcript={result.transcript} />
        <section aria-labelledby="vmini-h">
          <h2 id="vmini-h" className="visually-hidden">
            {t('werDetectStill')}
          </h2>
          <div className={`vmini vmini--${band}`}>
            <span>
              <small>{t('werDetectStill')}</small>
              <b>{t(`verdict_${band}` as const)}</b>
            </span>
            <ScoreNumber score={result.score_0_100} className="vmini__num" />
          </div>
          <p className="ft">{t('estimate')}</p>
        </section>
        <Warnings warnings={warnings} />
        <BottomBar>
          <Button onClick={onAgain}>{t('backHome')}</Button>
        </BottomBar>
      </Screen>
    );
  }

  // Score per window and transcript: inline on wide screens, in a bottom sheet (Vaul) on phones.
  const details = (
    <>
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
        <p className="ft">{t(result.language_detected ? 'transLangAuto' : 'transLang', { lang: langName(result.language) })}</p>
        {mismatch && (
          <p className="banner">
            {t('sampleLangMismatch', { lang: langName(sample.language), serverLang: langName(result.language) })}
          </p>
        )}
      </section>
    </>
  );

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
          {phone ? (
            <Drawer>
              <DrawerTrigger asChild>
                <button type="button" className="open">
                  <span>
                    <b>{t('detailsOpen')}</b>
                    <small>
                      {t('winTitle')} · {t('transTitle')}
                    </small>
                  </span>
                  <IconChevron />
                </button>
              </DrawerTrigger>
              <DrawerContent aria-describedby={undefined}>
                <div className="sheet__in">
                  <DrawerTitle className="sheet__title">{t('detailsTitle')}</DrawerTitle>
                  {details}
                </div>
              </DrawerContent>
            </Drawer>
          ) : (
            details
          )}

          <ScamFlags hits={hits} />
          <AdvicePanel />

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
        <Button onClick={onAgain}>{t('again')}</Button>
      </BottomBar>
    </Screen>
  );
}
