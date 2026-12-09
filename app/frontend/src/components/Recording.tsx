import { useCallback, useEffect, useRef, useState } from 'react';
import { MIN_SECONDS, startLive, type LiveSession } from '../api/client';
import {
  ApiError,
  type AnalyzeResult,
  type ApiWarning,
  type StreamWindowMessage,
  type WindowScore,
} from '../api/types';
import { resolveBand } from '../lib/band';
import { PEAK_SEC } from '../lib/peaks';
import type { ResultView } from '../lib/view';
import { useT } from '../i18n';
import { AnalysingScreen } from './Analysing';
import { DummyBanner, Screen } from './Shell';
import { BandChip, ScoreScale } from './ScoreScale';

interface Props {
  onDone: (view: ResultView) => void;
  onError: (e: ApiError) => void;
  onCancel: () => void;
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

export function Recording({ onDone, onError, onCancel }: Props) {
  const t = useT();
  const [phase, setPhase] = useState<'starting' | 'live' | 'finishing'>('starting');
  const [elapsed, setElapsed] = useState(0);
  const [level, setLevel] = useState(0);
  const [last, setLast] = useState<StreamWindowMessage | null>(null);
  const [simulated, setSimulated] = useState(false);

  const data = useRef<LiveData>(fresh());
  const session = useRef<LiveSession | null>(null);
  const fallback = useRef<ReturnType<typeof setTimeout> | null>(null);
  const cb = useRef({ onDone, onError, onCancel });
  useEffect(() => {
    cb.current = { onDone, onError, onCancel };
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
      latency_ms: msg.latency_ms,
      warnings: [...d.warns.values()],
    };
    cb.current.onDone({
      result,
      peaks: d.peaks.slice(),
      duration: d.peaks.length * PEAK_SEC,
      mode: 'live',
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
  const meter = Math.min(1, level * 3);

  return (
    <Screen title={t('recTitle')} className="recording">
      <DummyBanner show={warningCodes.has('dummy_scorer')} />
      {simulated && <p className="note">{t('recMockMic')}</p>}

      <div className="card meter">
        <p className="meter__label">{t('recMeterLabel')}</p>
        {score === null ? (
          <p className="meter__wait">{phase === 'starting' ? t('recStarting') : t('recListening')}</p>
        ) : (
          <>
            <p className="meter__score">
              <span className="gauge__big">{score}</span>
              <span className="gauge__of">/100</span>
            </p>
            {band && <BandChip band={band} />}
          </>
        )}
        <ScoreScale score={score} />
        <p className="estimate">{t('estimate')}</p>
        {/* Announces only when the band changes, not every 2 s. */}
        <p className="visually-hidden" aria-live="polite">
          {band ? t(`band_${band}` as const) : ''}
        </p>
      </div>

      <div className="rec-row">
        <p className="rec-time" aria-label={t('recElapsed', { time: fmt(elapsed) })}>
          <span className="rec-dot" aria-hidden="true" />
          {fmt(elapsed)}
        </p>
        <div className="level" role="img" aria-label={t('recLevel')}>
          <span style={{ transform: `scaleX(${meter})` }} />
        </div>
      </div>

      {warningCodes.has('no_speech') && <p className="note">{t('recNoSpeechWindow')}</p>}
      {warningCodes.has('falling_behind') && <p className="note note--warn">{t('recSlow')}</p>}

      {last?.transcript && (
        <div className="card">
          <h2 className="card__title">{t('recTranscript')}</h2>
          <p className="transcript">{last.transcript.slice(-160)}</p>
        </div>
      )}

      <button type="button" className="btn btn--primary" onClick={stop} disabled={phase !== 'live'}>
        {t('recStop')}
      </button>
      <button type="button" className="btn btn--ghost" onClick={() => cb.current.onCancel()}>
        {t('recCancel')}
      </button>
    </Screen>
  );
}
