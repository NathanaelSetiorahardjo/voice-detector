// Fake backend. Mirrors the shapes in app/backend/README.md (PR #11) so switching to the real
// server changes nothing else. NOTHING here is a real detection result.
//
// Force a scenario with ?mock=real|unclear|synthetic|too_short|too_noisy|no_speech|server_error
// Hide the placeholder-model banner with ?dummy=0
import {
  ApiError,
  type AnalyzeResult,
  type ApiWarning,
  type StreamReady,
  type StreamWindowMessage,
  type WindowScore,
} from './types';
import { bandOfScore } from '../lib/band';

export type Scenario =
  | 'real'
  | 'unclear'
  | 'synthetic'
  | 'too_short'
  | 'too_noisy'
  | 'no_speech'
  | 'server_error';

const SCENARIOS: Scenario[] = ['real', 'unclear', 'synthetic', 'too_short', 'too_noisy', 'no_speech', 'server_error'];

function param(name: string): string | null {
  try {
    return new URLSearchParams(window.location.search).get(name);
  } catch {
    return null;
  }
}

function isScenario(s: string | null): s is Scenario {
  return s !== null && (SCENARIOS as string[]).includes(s);
}

let liveRotation = 0;

/** ?mock= wins, then the sample's own scenario, then the file name, then a stable guess. */
export function pickScenario(file?: Blob, hint?: Scenario, live = false): Scenario {
  const forced = param('mock');
  if (isScenario(forced)) return forced;
  if (hint) return hint;
  if (live) return (['real', 'synthetic', 'unclear'] as const)[liveRotation++ % 3]!;
  const name = ((file as File | undefined)?.name ?? '').toLowerCase();
  if (/spoof|fake|tts|synth|palsu|clone/.test(name)) return 'synthetic';
  if (/noisy|bising/.test(name)) return 'too_noisy';
  if (/short|pendek/.test(name)) return 'too_short';
  if (/silence|nospeech|hening/.test(name)) return 'no_speech';
  return (['real', 'unclear', 'synthetic'] as const)[(file?.size ?? 0) % 3]!;
}

function rng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 2 ** 32;
  };
}

const CURVES: Record<'real' | 'unclear' | 'synthetic' | 'too_noisy', number[]> = {
  real: [0.12, 0.09, 0.17, 0.14, 0.2, 0.11, 0.15],
  unclear: [0.42, 0.55, 0.38, 0.62, 0.47, 0.58, 0.4],
  synthetic: [0.78, 0.86, 0.91, 0.74, 0.88, 0.52, 0.93],
  too_noisy: [0.35, 0.41, 0.5, 0.44, 0.38, 0.47, 0.42],
};

const TRANSCRIPTS: Record<'real' | 'unclear' | 'synthetic' | 'too_noisy', string> = {
  real: 'selamat pagi semuanya hari ini kita akan belajar tentang cuaca di daerah kita kalau banyak berlatih kamu pasti bisa',
  unclear: 'halo apa kabar aku mau tanya soal jadwal rapat besok apakah jadi dimulai jam sepuluh pagi',
  synthetic:
    'halo ini aku sedang di kantor polisi tolong transfer uang segera ke rekening ini jangan bilang siapa siapa dan kirim kode otp yang masuk',
  too_noisy: 'halo aku lagi di jalan jadi agak bising nanti aku telepon lagi ya',
};

function curveKey(s: Scenario): 'real' | 'unclear' | 'synthetic' | 'too_noisy' {
  return s === 'unclear' || s === 'synthetic' || s === 'too_noisy' ? s : 'real';
}

function round1(n: number): number {
  return Math.round(n * 10) / 10;
}

function baseWarnings(): ApiWarning[] {
  // The real backend adds this to every response until the trained model is plugged in.
  return param('dummy') === '0'
    ? []
    : [{ code: 'dummy_scorer', message: 'Placeholder model; the scores mean nothing.' }];
}

function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) return reject(new ApiError('aborted', 'Cancelled'));
    const t = setTimeout(resolve, ms);
    signal?.addEventListener(
      'abort',
      () => {
        clearTimeout(t);
        reject(new ApiError('aborted', 'Cancelled'));
      },
      { once: true },
    );
  });
}

export const MOCK_DURATION_SEC = 14.4;

/** Windows like the backend: 4 s every 2 s, the last one may be shorter. */
function planWindows(duration: number): { start: number; end: number }[] {
  const out: { start: number; end: number }[] = [];
  for (let s = 0.2; s < duration - 1; s += 2) out.push({ start: round1(s), end: round1(Math.min(s + 4, duration)) });
  return out;
}

export async function analyze(
  file: Blob,
  opts: { durationSec?: number; hint?: Scenario; signal?: AbortSignal },
): Promise<AnalyzeResult> {
  const scenario = pickScenario(file, opts.hint);
  await sleep(1300, opts.signal);
  if (scenario === 'too_short') throw new ApiError('too_short', 'Need at least 3 s of speech.');
  if (scenario === 'no_speech') throw new ApiError('no_speech', 'No speech detected.');
  if (scenario === 'server_error') throw new ApiError('server_error', 'ffmpeg is not installed on the server.');

  const key = curveKey(scenario);
  const curve = CURVES[key];
  const rand = rng(file.size + 7);
  const duration = opts.durationSec && opts.durationSec > 3 ? opts.durationSec : MOCK_DURATION_SEC;
  const windows: WindowScore[] = planWindows(duration).map((w, i) => ({
    ...w,
    score: Math.round(Math.min(0.99, Math.max(0.01, curve[i % curve.length]! + (rand() - 0.5) * 0.06)) * 100) / 100,
  }));
  const scored = windows.map((w) => w.score ?? 0);
  const score100 = Math.round((100 * scored.reduce((a, b) => a + b, 0)) / Math.max(1, scored.length));
  const warnings = baseWarnings();
  if (scenario === 'too_noisy') {
    warnings.push({ code: 'too_noisy', message: 'Background noise is high; the result may be less reliable.' });
  }
  return {
    windows,
    score_0_100: score100,
    band: { real: 'likely real', unclear: 'unclear', synthetic: 'likely synthetic' }[bandOfScore(score100)],
    note: 'estimate, not proof',
    above_threshold: score100 >= 50,
    transcript: TRANSCRIPTS[key],
    language: 'id',
    latency_ms: 800 + Math.round(rand() * 300),
    warnings,
  };
}

/** A believable speech-like envelope for samples that have no audio. */
export function mockPeaks(duration: number): number[] {
  const n = Math.round(duration / 0.05);
  const rand = rng(11);
  const out: number[] = [];
  for (let i = 0; i < n; i++) {
    const syllable = Math.abs(Math.sin(i * 0.31)) * Math.abs(Math.sin(i * 0.047 + 1));
    const pause = Math.sin(i * 0.021) > 0.82 ? 0.08 : 1;
    out.push(Math.min(1, (0.06 + 0.7 * syllable) * pause + rand() * 0.05));
  }
  return out;
}

export function mockLevel(): number {
  return 0.05 + Math.abs(Math.sin(Date.now() / 140)) * Math.random() * 0.35;
}

export interface MockStreamHandlers {
  onReady(r: StreamReady): void;
  onWindow(m: StreamWindowMessage): void;
  onEnd(): void;
}

/** Emits a `window` message first after 4 s and then every 2 s, like the real /stream. */
export function simulateStream(
  h: MockStreamHandlers,
  hint?: Scenario,
): { stop(): void; cancel(): void } {
  let scenario = pickScenario(undefined, hint, true);
  if (scenario === 'too_short' || scenario === 'server_error') scenario = 'real';
  const key = curveKey(scenario);
  const noSpeech = scenario === 'no_speech';
  const curve = CURVES[key];
  const words = TRANSCRIPTS[key].split(' ');
  const rand = rng(Date.now() & 0xffff);

  const recent: number[] = [];
  let index = 0;
  let transcript = '';
  let timers: ReturnType<typeof setTimeout>[] = [];
  let stopped = false;

  h.onReady({ type: 'ready', language: 'id', window_sec: 4, hop_sec: 2, note: 'estimate, not proof' });

  const emit = () => {
    if (stopped) return;
    const i = index++;
    const score = noSpeech
      ? null
      : Math.round(Math.min(0.99, Math.max(0.01, curve[i % curve.length]! + (rand() - 0.5) * 0.06)) * 100) / 100;
    if (score !== null) {
      recent.push(score);
      if (recent.length > 3) recent.shift();
    }
    let text = '';
    if (!noSpeech && i % 2 === 0) {
      text = words.slice((i / 2) * 6, (i / 2) * 6 + 6).join(' ');
      transcript = (transcript + ' ' + text).trim();
    }
    const score100 = recent.length ? Math.round((100 * recent.reduce((a, b) => a + b, 0)) / recent.length) : null;
    const warnings = baseWarnings();
    if (noSpeech) warnings.push({ code: 'no_speech', message: 'No speech in this window.' });
    if (scenario === 'too_noisy') warnings.push({ code: 'too_noisy', message: 'Background noise is high.' });
    h.onWindow({
      type: 'window',
      index: i,
      windows: [{ start: i * 2, end: i * 2 + 4, score }],
      score_0_100: score100,
      band: score100 === null ? null : { real: 'likely real', unclear: 'unclear', synthetic: 'likely synthetic' }[bandOfScore(score100)],
      note: 'estimate, not proof',
      above_threshold: (score100 ?? 0) >= 50,
      text,
      transcript,
      language: 'id',
      latency_ms: 600 + Math.round(rand() * 250),
      warnings,
    });
    timers.push(setTimeout(emit, 2000));
  };
  timers.push(setTimeout(emit, 4000));

  const clear = () => {
    stopped = true;
    timers.forEach(clearTimeout);
    timers = [];
  };
  return {
    stop() {
      clear();
      setTimeout(h.onEnd, 400);
    },
    cancel: clear,
  };
}
