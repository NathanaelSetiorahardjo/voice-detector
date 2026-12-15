import { useCallback, useEffect, useRef, useState } from 'react';
import { MIN_SECONDS, startLive, type LiveSession } from '../api/client';
import {
  ApiError,
  type AnalyzeResult,
  type ApiWarning,
  type StreamWindowMessage,
  type WindowScore,
} from '../api/types';
import { resolveBand, type BandKey } from '../lib/band';
import { PEAK_SEC } from '../lib/peaks';
import type { ResultView } from '../lib/view';
import type { ScriptKey } from '../lib/wer';
import { useT } from '../i18n';
import { AnalysingScreen } from './Analysing';
import { BottomBar, DummyBanner, Screen, useGlowBand } from './Shell';
import { BandChip, ScoreNumber } from './ScoreScale';
import { Button } from './ui/button';
import { LiveWave } from './LiveWave';
import { WindowRows } from './WindowRows';
import { ScriptCard } from './ScriptPick';

interface Props {
  onDone: (view: ResultView) => void;
  onError: (e: ApiError) => void;
  onCancel: () => void;
  /** The test script being read, if any (task 1, WER). */
  script?: ScriptKey;
}

interface LiveData {
  windows: WindowScore[];
  peaks: number[];
  warns: Map<string, ApiWarning>;
  last: StreamWindowMessage | null;
  t0: number;
  done: boolean;
}

const fresh = (): LiveData => ({ windows: [], peaks: [], warns: new Map(), last: null, t0: 0, done: false });

function fmt(sec: number): string {
  const s = Math.floor(sec);
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
}

export function Recording({ onDone, onError, onCancel, script }: Props) {
  const t = useT();
  const [phase, setPhase] = useState<'starting' | 'live' | 'finishing'>('starting');
  const [elapsed, setElapsed] = useState(0);
  const [level, setLevel] = useState(0);
  const [last, setLast] = useState<StreamWindowMessage | null>(null);
  const [simulated, setSimulated] = useState(false);

  const data = useRef<LiveData>(fresh());
  const session = useRef<LiveSession | null>(null);
  const fallback = useRef<ReturnType<typeof setTimeout> | null>(null);
  const cb = useRef({ onDone, onError, onCancel, script });
  useEffect(() => {
    cb.current = { onDone, onError, onCancel, script };
  });

  /** Builds the result from what the stream said, and hands it over (once). */
  const finish = useCallback(() => {
    const d = data.current;
    if (d.done) return;
    d.done = true;
    if (fallback.current) clearTimeout(fallback.current);
    const msg = d.last;
    const scored = d.windows.filter((w) => w.score !== null);
    if (!msg || msg.score_0_100 === null || scored.length === 0) {
      cb.current.onError(new ApiError('no_speech', 'No speech detected'));
      return;
    }
    const result: AnalyzeResult = {
      windows: d.windows,
      score_0_100: msg.score_0_100,
      band: msg.band ?? '',
      note: msg.note,
      above_threshold: msg.above_threshold,
      transcript: msg.transcript,
      language: msg.language,
      language_detected: msg.language_detected,
      latency_ms: msg.latency_ms,
      warnings: [...d.warns.values()],
    };
    cb.current.onDone({
      result,
      peaks: d.peaks.slice(),
      duration: d.peaks.length * PEAK_SEC,
      mode: 'live',
      script: cb.current.script,
    });
  }, []);

  useEffect(() => {
    let cancelled = false;
    Object.assign(data.current, fresh());
    const d = data.current;

    startLive({
      onStarted: ({ simulatedMic }) => {
        if (cancelled) return;
        d.t0 = performance.now();
        setSimulated(simulatedMic);
        setPhase('live');
      },
      onPeak: (p) => {
        if (cancelled || d.done) return;
        d.peaks.push(p);
        setLevel(p);
      },
      onWindow: (m) => {
        if (cancelled || d.done) return;
        d.last = m;
        d.windows.push(...m.windows);
        for (const w of m.warnings) d.warns.set(w.code, w);
        setLast(m);
      },
      onEnd: () => {
        if (!cancelled) finish();
      },
      onError: (e) => {
        if (cancelled || d.done) return;
        d.done = true;
        cb.current.onError(e);
      },
    })
      .then((s) => {
        if (cancelled) s.cancel();
        else session.current = s;
      })
      .catch((e: unknown) => {
        if (cancelled || d.done) return;
        d.done = true;
        cb.current.onError(e instanceof ApiError ? e : new ApiError('network', String(e)));
      });

    const timer = setInterval(() => {
      if (d.t0) setElapsed((performance.now() - d.t0) / 1000);
    }, 250);

    return () => {
      cancelled = true;
      clearInterval(timer);
      if (fallback.current) clearTimeout(fallback.current);
      session.current?.cancel();
      session.current = null;
    };
  }, [finish]);

  const stop = () => {
    const d = data.current;
    if (d.peaks.length * PEAK_SEC < MIN_SECONDS) {
      d.done = true;
      session.current?.cancel();
      cb.current.onError(new ApiError('too_short', `Need at least ${MIN_SECONDS} s`));
      return;
    }
    setPhase('finishing');
    session.current?.stop();
    fallback.current = setTimeout(finish, 8000); // the server normally ends the stream within ~2 s
  };

  if (phase === 'finishing') return <AnalysingScreen done={false} startAt={2} />;

  const score = last?.score_0_100 ?? null;
  const band = resolveBand(last?.band, score);
  const warningCodes = new Set(last?.warnings.map((w) => w.code));
  const windows = data.current.windows;

  return (
      <Screen title={t('recTitle')} hideTitle className="recording recording--live">
        <GlowBand band={band} />
        <DummyBanner show={warningCodes.has('dummy_scorer')} />
        {simulated && <p className="banner">{t('recMockMic')}</p>}
        {script && <ScriptCard script={script} />}

        <div className="live">
          <span className="dot" aria-hidden="true" />
          <span>{phase === 'starting' ? t('recStarting') : t('recLive')}</span>
        </div>
        <p className="clock" aria-label={t('recElapsed', { time: fmt(elapsed) })}>
          {fmt(elapsed)}
        </p>
        <LiveWave peaks={data.current.peaks} />
        <span className="visually-hidden" role="img" aria-label={t('recLevel')}>
          {Math.round(Math.min(1, level * 3) * 100)}%
        </span>

        <div className="livecard">
          <ScoreNumber score={score} className="livecard__num" />
          <p className="livecard__v">{band ? t(`verdict_${band}` as const) : t('recListening')}</p>
          {band ? <BandChip band={band} /> : <span className="chip">{t('ringWaiting')}</span>}
          <span className="est">{t('estimate')}</span>
          {/* Announces only when the band changes, not every 2 s. */}
          <p className="visually-hidden" aria-live="polite">
            {band ? t(`band_${band}` as const) : ''}
          </p>
        </div>

        {last?.transcript && (
          <div className="grp cap">
            <span className="cap__lbl">
              <span className="dot" aria-hidden="true" />
              {t('recTranscript')}
            </span>
            <p className="cap__now">{last.transcript.slice(-160)}</p>
          </div>
        )}

        {warningCodes.has('no_speech') && <p className="ft ft--c">{t('recNoSpeechWindow')}</p>}
        {warningCodes.has('falling_behind') && <p className="banner">{t('recSlow')}</p>}

        {windows.length > 0 && (
          <section aria-labelledby="lw-h">
            <h2 id="lw-h" className="hd">
              {t('recWindows')}
            </h2>
            <WindowRows windows={windows.slice()} follow />
          </section>
        )}

        <BottomBar>
          <Button variant="outline" onClick={() => cb.current.onCancel()}>
            {t('recCancel')}
          </Button>
          <Button onClick={stop} disabled={phase !== 'live'}>
            {t('recStop')}
          </Button>
        </BottomBar>
      </Screen>
  );
}

function GlowBand({ band }: { band: BandKey | null }) {
  useGlowBand(band);
  return null;
}
