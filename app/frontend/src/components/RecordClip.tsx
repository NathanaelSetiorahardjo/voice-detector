import { useEffect, useRef, useState } from 'react';
import { MIN_SECONDS, recordClip, type ClipRecorder } from '../api/client';
import { ApiError } from '../api/types';
import { PEAK_SEC } from '../lib/peaks';
import { useT } from '../i18n';
import { Button } from './ui/button';
import { BottomBar, Screen } from './Shell';
import { LiveWave } from './LiveWave';
import { ScriptCard } from './ScriptPick';
import type { ScriptKey } from '../lib/wer';

// Record, then upload (LIVE_MODE = 'upload'): used where the host cannot relay the live
// WebSocket (the Vercel deployment). The clip stays in memory and is handed to the normal upload
// path (POST /analyze), so the result is the same as for an uploaded file: mean of all windows.

interface Props {
  onRecorded: (clip: Blob) => void;
  onError: (e: ApiError) => void;
  onCancel: () => void;
  /** The test script being read, if any (task 1, WER). */
  script?: ScriptKey;
}

function fmt(sec: number): string {
  const s = Math.floor(sec);
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
}

export function RecordClip({ onRecorded, onError, onCancel, script }: Props) {
  const t = useT();
  const [phase, setPhase] = useState<'starting' | 'recording'>('starting');
  const [elapsed, setElapsed] = useState(0);
  const [maxSec, setMaxSec] = useState<number | null>(null);
  const [, setLevel] = useState(0);
  const peaks = useRef<number[]>([]);
  const rec = useRef<ClipRecorder | null>(null);
  const done = useRef(false);
  const cb = useRef({ onRecorded, onError, onCancel });
  useEffect(() => {
    cb.current = { onRecorded, onError, onCancel };
  });

  const finish = () => {
    if (done.current || !rec.current) return;
    if (peaks.current.length * PEAK_SEC < MIN_SECONDS) {
      done.current = true;
      rec.current.cancel();
      cb.current.onError(new ApiError('too_short', `Need at least ${MIN_SECONDS} s`));
      return;
    }
    done.current = true;
    cb.current.onRecorded(rec.current.stop());
  };
  const finishRef = useRef(finish);
  finishRef.current = finish;

  useEffect(() => {
    let cancelled = false;
    let t0 = 0;
    peaks.current = [];
    done.current = false;
    recordClip(
      (p) => {
        if (cancelled || done.current) return;
        peaks.current.push(p);
        setLevel(p);
      },
      () => setTimeout(() => finishRef.current(), 0), // clip is full: send what we have
    )
      .then((r) => {
        if (cancelled) {
          r.cancel();
          return;
        }
        rec.current = r;
        t0 = performance.now();
        setMaxSec(r.maxSeconds);
        setPhase('recording');
      })
      .catch((e: unknown) => {
        if (cancelled) return;
        done.current = true;
        cb.current.onError(e instanceof ApiError ? e : new ApiError('mic_unavailable', String(e)));
      });
    const timer = setInterval(() => {
      if (t0) setElapsed((performance.now() - t0) / 1000);
    }, 250);
    return () => {
      cancelled = true;
      clearInterval(timer);
      if (!done.current) rec.current?.cancel();
      rec.current = null;
    };
  }, []);

  return (
    <Screen title={t('recTitle')} hideTitle className="recording">
      {script && <ScriptCard script={script} />}
      <div className="live">
        <span className="dot" aria-hidden="true" />
        <span>{phase === 'starting' ? t('recStarting') : t('recClipLive')}</span>
      </div>
      <p className="clock" aria-label={t('recElapsed', { time: fmt(elapsed) })}>
        {fmt(elapsed)}
      </p>
      <LiveWave peaks={peaks.current} />
      {maxSec !== null && <p className="ft ft--c">{t('recClipHint', { sec: maxSec })}</p>}

      <BottomBar>
        <Button variant="outline" onClick={() => cb.current.onCancel()}>
          {t('recCancel')}
        </Button>
        <Button onClick={finish} disabled={phase !== 'recording'}>
          {t('recStop')}
        </Button>
      </BottomBar>
    </Screen>
  );
}
