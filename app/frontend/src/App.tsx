import { useCallback, useRef, useState } from 'react';
import { toast } from 'sonner';
import { analyzeFile, LIVE_MODE, MAX_UPLOAD_MB } from './api/client';
import { ApiError, type SampleMeta } from './api/types';
import { AnalysingScreen } from './components/Analysing';
import { ErrorScreen, errorKindOf, type ErrorKind } from './components/ErrorScreen';
import { Home } from './components/Home';
import { RecordClip } from './components/RecordClip';
import { Recording } from './components/Recording';
import { ResultScreen } from './components/Result';
import { ScriptReady } from './components/ScriptPick';
import { AppShell } from './components/Shell';
import { IconInfo } from './components/icons';
import { useT } from './i18n';
import { decodePeaks } from './lib/peaks';
import { fetchSampleBlob, mockSampleDecoded } from './lib/samples';
import type { ResultView } from './lib/view';
import type { ScriptKey } from './lib/wer';

type View =
  | { name: 'home' }
  | { name: 'ready'; script: ScriptKey }
  | { name: 'recording'; script?: ScriptKey }
  | { name: 'analysing'; done: boolean }
  | { name: 'result'; view: ResultView }
  | { name: 'error'; kind: ErrorKind; detail?: string; pending?: ResultView };

const sleep = (ms: number) => new Promise<void>((r) => setTimeout(r, ms));

export function App() {
  const t = useT();
  const [screen, setScreen] = useState<View>({ name: 'home' });
  const abort = useRef<AbortController | null>(null);

  const goHome = () => {
    abort.current?.abort();
    abort.current = null;
    setScreen({ name: 'home' });
  };

  // A file that is too big is a quick fix, so it gets a small notice on Home, not a full screen.
  const tooLarge = () => {
    setScreen({ name: 'home' });
    toast(t('errTooLargeTitle'), { description: t('errTooLargeBody', { mb: MAX_UPLOAD_MB }), icon: <IconInfo /> });
  };

  const fail = (e: unknown) => {
    const err = e instanceof ApiError ? e : new ApiError('server_error', String(e));
    const kind = errorKindOf(String(err.code));
    if (kind === 'too_large') return tooLarge();
    setScreen({ name: 'error', kind, detail: err.message });
  };

  /** Upload path: a picked file or a sample clip. The audio only lives in memory. */
  const analyse = async (get: () => Promise<Blob>, sample?: SampleMeta, script?: ScriptKey) => {
    abort.current?.abort();
    const ac = new AbortController();
    abort.current = ac;
    setScreen({ name: 'analysing', done: false });
    try {
      const file = await get();
      if (ac.signal.aborted) return;
      if (file.size > MAX_UPLOAD_MB * 1024 * 1024) {
        tooLarge();
        return;
      }
      const decoded = sample?.mockOnly ? mockSampleDecoded() : await decodePeaks(file);
      if (ac.signal.aborted) return;
      const result = await analyzeFile(file, {
        signal: ac.signal,
        durationSec: decoded?.duration,
        sampleHint: sample?.mockScenario,
      });
      if (ac.signal.aborted) return;
      const view: ResultView = {
        result,
        peaks: decoded?.peaks ?? null,
        duration: decoded?.duration ?? null,
        sample,
        mode: 'file',
        script,
      };
      setScreen({ name: 'analysing', done: true });
      await sleep(450);
      if (ac.signal.aborted) return;
      // The server answers a noisy file with a normal result plus a warning. We show the
      // "too noisy" screen first; "Analyse anyway" then reveals the result we already have.
      if (result.warnings.some((w) => w.code === 'too_noisy')) {
        setScreen({ name: 'error', kind: 'too_noisy', pending: view });
      } else {
        setScreen({ name: 'result', view });
      }
    } catch (e) {
      if (ac.signal.aborted) return;
      fail(e);
    }
  };

  const startScript = useCallback(() => {
    setScreen((s) => (s.name === 'ready' ? { name: 'recording', script: s.script } : s));
  }, []);

  return (
    <AppShell onHome={goHome}>
      {screen.name === 'home' && (
        <Home
          onFile={(f) => void analyse(async () => f)}
          onRecord={() => setScreen({ name: 'recording' })}
          onWerTest={(script) => setScreen({ name: 'ready', script })}
          onSample={(s) => void analyse(() => fetchSampleBlob(s), s)}
        />
      )}
      {screen.name === 'ready' && (
        <ScriptReady script={screen.script} onGo={startScript} onCancel={goHome} />
      )}
      {screen.name === 'recording' && LIVE_MODE === 'upload' && (
        <RecordClip
          script={screen.script}
          onRecorded={(clip) => void analyse(async () => clip, undefined, screen.script)}
          onError={fail}
          onCancel={goHome}
        />
      )}
      {screen.name === 'recording' && LIVE_MODE === 'stream' && (
        <Recording
          script={screen.script}
          onDone={(view) => setScreen({ name: 'result', view })}
          onError={fail}
          onCancel={goHome}
        />
      )}
      {screen.name === 'analysing' && <AnalysingScreen done={screen.done} onCancel={goHome} />}
      {screen.name === 'result' && <ResultScreen view={screen.view} onAgain={goHome} />}
      {screen.name === 'error' && (
        <ErrorScreen
          kind={screen.kind}
          detail={screen.detail}
          onBack={goHome}
          onAnalyseAnyway={
            screen.pending
              ? () => setScreen({ name: 'result', view: screen.pending as ResultView })
              : undefined
          }
        />
      )}
    </AppShell>
  );
}
