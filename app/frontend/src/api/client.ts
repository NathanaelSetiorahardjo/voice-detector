// EVERY call to the backend lives in this file.
//
// Switching from fake data to the real server is the ONE line below: set BACKEND to 'real'.
// The real server is app/backend (FastAPI, PR #11); its contract is in app/backend/README.md.
import * as mock from './mock';
import { PEAK_SEC } from '../lib/peaks';
import {
  ApiError,
  type AnalyzeResult,
  type StreamReady,
  type StreamWindowMessage,
} from './types';

/** <<< THE ONE LINE TO CHANGE: 'mock' = fake data, 'real' = talk to app/backend. */
export const BACKEND = 'real' as 'mock' | 'real';

// Dev server (npm run dev, port 5173): the backend on 127.0.0.1:8000. Built page (npm run build),
// served by the backend itself: same origin, so it works on any host or tunnel, http or https.
const HTTP_BASE =
  (import.meta.env.VITE_API_BASE as string | undefined) ??
  (import.meta.env.DEV ? 'http://127.0.0.1:8000' : window.location.origin);
const WS_BASE = HTTP_BASE.replace(/^http/, 'ws');

/** Mirrors configs/app.yaml: max_upload_mb and min_speech_sec. */
export const MAX_UPLOAD_MB = 25;
export const MIN_SECONDS = 3;

// ---------------------------------------------------------------------------------------------
// GET /health  (which model the server loaded)
// ---------------------------------------------------------------------------------------------

export interface ModelInfo {
  /** e.g. "E2-frozen", "E3-frozen", "E1a-phone", "lite". */
  experiment: string;
  kind: 'fusion' | 'acoustic' | 'lite' | string;
}

/** The model the server scores with, or null (mock mode, placeholder scorer, server down). */
export async function fetchModel(signal?: AbortSignal): Promise<ModelInfo | null> {
  if (BACKEND === 'mock') return null;
  try {
    const res = await fetch(`${HTTP_BASE}/health`, { signal });
    const data = (await res.json()) as { dummy_scorer?: boolean; model?: ModelInfo | null };
    return data.dummy_scorer || !data.model ? null : data.model;
  } catch {
    return null;
  }
}

// ---------------------------------------------------------------------------------------------
// POST /analyze  (file upload)
// ---------------------------------------------------------------------------------------------

export interface AnalyzeOptions {
  signal?: AbortSignal;
  /** Mock only: length of the decoded audio. */
  durationSec?: number;
  /** Mock only: which fake result a built-in sample should give. */
  sampleHint?: 'real' | 'unclear' | 'synthetic';
}

export async function analyzeFile(file: Blob, opts: AnalyzeOptions = {}): Promise<AnalyzeResult> {
  if (BACKEND === 'mock') {
    return mock.analyze(file, { durationSec: opts.durationSec, hint: opts.sampleHint, signal: opts.signal });
  }
  let res: Response;
  try {
    // The audio is the raw request body, not a multipart form (see app/backend/README.md).
    res = await fetch(`${HTTP_BASE}/analyze`, { method: 'POST', body: file, signal: opts.signal });
  } catch {
    if (opts.signal?.aborted) throw new ApiError('aborted', 'Cancelled');
    throw new ApiError('network', 'Cannot reach the server');
  }
  let data: unknown = null;
  try {
    data = await res.json();
  } catch {
    /* body was not JSON */
  }
  if (!res.ok) {
    const err = (data as { error?: { code?: string; message?: string } } | null)?.error;
    throw new ApiError(err?.code ?? 'server_error', err?.message ?? `HTTP ${res.status}`);
  }
  return data as AnalyzeResult;
}

// ---------------------------------------------------------------------------------------------
// WebSocket /stream  (live microphone)
// ---------------------------------------------------------------------------------------------

export interface LiveHandlers {
  /** The server is ready (real) or the simulation started (mock). Start the timer here. */
  onStarted(info: { simulatedMic: boolean }): void;
  onReady?(r: StreamReady): void;
  /** One peak level (0 to 1) per 50 ms of microphone audio. The audio itself is not kept. */
  onPeak(level: number): void;
  onWindow(m: StreamWindowMessage): void;
  /** After stop(): the server scored the leftover audio and closed. */
  onEnd(): void;
  onError(e: ApiError): void;
}

export interface LiveSession {
  /** Ask the server to score what is left; onEnd follows. */
  stop(): void;
  /** Drop everything now, no result. */
  cancel(): void;
}

interface Mic {
  sampleRate: number;
  close(): void;
}

const WORKLET_CODE = `
registerProcessor('tap', class extends AudioWorkletProcessor {
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (ch) this.port.postMessage(ch.slice(0));
    return true;
  }
});`;

async function openMic(onFrames: (frames: Float32Array) => void): Promise<Mic> {
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new ApiError('mic_unavailable', 'Microphone needs https or localhost');
  }
  let stream: MediaStream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1 } });
  } catch {
    throw new ApiError('mic_denied', 'Microphone permission was denied');
  }
  const Ctx: typeof AudioContext =
    window.AudioContext ?? (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
  const ctx = new Ctx();
  const close = () => {
    stream.getTracks().forEach((t) => t.stop());
    void ctx.close().catch(() => undefined);
  };
  try {
    if (ctx.state === 'suspended') await ctx.resume();
    const url = URL.createObjectURL(new Blob([WORKLET_CODE], { type: 'application/javascript' }));
    try {
      await ctx.audioWorklet.addModule(url);
    } finally {
      URL.revokeObjectURL(url);
    }
    const node = new AudioWorkletNode(ctx, 'tap');
    node.port.onmessage = (e: MessageEvent<Float32Array>) => onFrames(e.data);
    // Routed through a muted gain so the browser keeps pulling audio, without playing it back.
    const mute = ctx.createGain();
    mute.gain.value = 0;
    ctx.createMediaStreamSource(stream).connect(node);
    node.connect(mute).connect(ctx.destination);
  } catch {
    close();
    throw new ApiError('mic_unavailable', 'Could not start audio capture');
  }
  return { sampleRate: ctx.sampleRate, close };
}

function peakTracker(sampleRate: number, onPeak: (level: number) => void): (frames: Float32Array) => void {
  const perBin = sampleRate * PEAK_SEC;
  let max = 0;
  let n = 0;
  return (frames) => {
    for (let i = 0; i < frames.length; i++) {
      const v = Math.abs(frames[i]!);
      if (v > max) max = v;
    }
    n += frames.length;
    if (n >= perBin) {
      onPeak(max);
      max = 0;
      n = 0;
    }
  };
}

export async function startLive(
  h: LiveHandlers,
  opts: { sampleHint?: 'real' | 'unclear' | 'synthetic' } = {},
): Promise<LiveSession> {
  // ---- mock: fake windows on the real timing (first after 4 s, then every 2 s) ----------------
  if (BACKEND === 'mock') {
    let mic: Mic | null = null;
    let levelTimer: ReturnType<typeof setInterval> | null = null;
    let tracker: ((f: Float32Array) => void) | null = null;
    let simulatedMic = false;
    try {
      mic = await openMic((f) => tracker?.(f));
      tracker = peakTracker(mic.sampleRate, h.onPeak);
    } catch {
      simulatedMic = true;
      levelTimer = setInterval(() => h.onPeak(mock.mockLevel()), 50);
    }
    const release = () => {
      mic?.close();
      if (levelTimer) clearInterval(levelTimer);
    };
    const sim = mock.simulateStream(
      {
        onReady: (r) => h.onReady?.(r),
        onWindow: h.onWindow,
        onEnd: () => {
          release();
          h.onEnd();
        },
      },
      opts.sampleHint,
    );
    h.onStarted({ simulatedMic });
    return {
      stop: () => {
        mic?.close();
        if (levelTimer) clearInterval(levelTimer);
        sim.stop();
      },
      cancel: () => {
        release();
        sim.cancel();
      },
    };
  }

  // ---- real: microphone -> WebSocket /stream ---------------------------------------------------
  let ready = false;
  let finished = false;
  let ws: WebSocket | null = null;
  const queue: ArrayBuffer[] = [];
  let pending: Float32Array[] = [];
  let pendingLen = 0;
  let mic: Mic | null = null;
  let chunkSize = 4800;
  let track: ((f: Float32Array) => void) | null = null;

  const shutdown = () => {
    finished = true;
    mic?.close();
    mic = null;
    if (ws && ws.readyState <= WebSocket.OPEN) ws.close();
  };
  const fail = (e: ApiError) => {
    if (finished) return;
    shutdown();
    h.onError(e);
  };
  const sendBuffer = (buf: ArrayBuffer) => {
    if (ready && ws && ws.readyState === WebSocket.OPEN) ws.send(buf);
    else if (queue.length < 200) queue.push(buf);
  };

  mic = await openMic((frames) => {
    track?.(frames);
    pending.push(frames);
    pendingLen += frames.length;
    if (pendingLen >= chunkSize) {
      const out = new Float32Array(pendingLen);
      let off = 0;
      for (const p of pending) {
        out.set(p, off);
        off += p.length;
      }
      pending = [];
      pendingLen = 0;
      sendBuffer(out.buffer);
    }
  });
  chunkSize = Math.round(mic.sampleRate / 10); // about 100 ms per frame
  track = peakTracker(mic.sampleRate, h.onPeak);

  const sampleRate = mic.sampleRate;
  ws = new WebSocket(`${WS_BASE}/stream`);
  ws.binaryType = 'arraybuffer';
  ws.onopen = () => ws?.send(JSON.stringify({ type: 'start', sample_rate: sampleRate, format: 'f32le' }));
  ws.onerror = () => fail(new ApiError('network', 'Cannot reach the server'));
  ws.onclose = () => fail(new ApiError('network', 'The connection closed unexpectedly'));
  ws.onmessage = (ev: MessageEvent) => {
    if (typeof ev.data !== 'string') return;
    let m: { type?: string; error?: { code?: string; message?: string } };
    try {
      m = JSON.parse(ev.data);
    } catch {
      return;
    }
    switch (m.type) {
      case 'ready':
        ready = true;
        for (const b of queue.splice(0)) ws?.send(b);
        h.onReady?.(m as StreamReady);
        h.onStarted({ simulatedMic: false });
        break;
      case 'window':
        h.onWindow(m as StreamWindowMessage);
        break;
      case 'end':
        shutdown();
        h.onEnd();
        break;
      case 'error':
        fail(new ApiError(m.error?.code ?? 'server_error', m.error?.message ?? 'Stream error'));
        break;
    }
  };

  return {
    stop() {
      mic?.close();
      mic = null;
      if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: 'stop' }));
    },
    cancel: shutdown,
  };
}
