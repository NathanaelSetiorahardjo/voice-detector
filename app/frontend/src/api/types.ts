// Shapes of the backend in app/backend (PR #11, app/backend/README.md). Keep in sync with it.

export interface ApiWarning {
  /** Known codes: too_noisy, no_speech, truncated, falling_behind, dummy_scorer. */
  code: string;
  message: string;
}

export interface WindowScore {
  /** Seconds in the uploaded file (or since the stream started). */
  start: number;
  end: number;
  /** 0 to 1, higher = more likely synthetic. null = no speech in this window. */
  score: number | null;
}

/** 200 response of POST /analyze. */
export interface AnalyzeResult {
  windows: WindowScore[];
  score_0_100: number;
  /** "likely real" | "unclear" | "likely synthetic" */
  band: string;
  /** Always "estimate, not proof". */
  note: string;
  /** Placeholder threshold until calibrated: do not show this flag. */
  above_threshold: boolean;
  transcript: string;
  /** Transcript language: fixed by the server, or detected per clip when language_detected. */
  language: string;
  /** True when the server detected the transcript language (transcriber.language: auto). */
  language_detected?: boolean;
  latency_ms: number;
  warnings: ApiWarning[];
}

export interface StreamReady {
  type: 'ready';
  language: string;
  window_sec: number;
  hop_sec: number;
  note: string;
}

/** One WebSocket message per window while recording. */
export interface StreamWindowMessage {
  type: 'window';
  index: number;
  /** Only the newest window. */
  windows: WindowScore[];
  /** Mean of the last 3 windows with speech; null until the first one. */
  score_0_100: number | null;
  band: string | null;
  note: string;
  above_threshold: boolean;
  /** New words from this window ("" on every other message). */
  text: string;
  /** Running transcript (newest 2000 characters). */
  transcript: string;
  language: string;
  language_detected?: boolean;
  latency_ms: number;
  warnings: ApiWarning[];
}

export type ErrorCode =
  | 'no_audio'
  | 'too_large'
  | 'unsupported_audio'
  | 'bad_request'
  | 'too_short'
  | 'no_speech'
  | 'server_error'
  | 'not_started'
  | 'bad_format'
  | 'bad_sample_rate'
  | 'bad_frame'
  | 'bad_message'
  // raised by the frontend itself
  | 'network'
  | 'mic_denied'
  | 'mic_unavailable'
  | 'aborted';

export class ApiError extends Error {
  readonly code: ErrorCode | string;
  constructor(code: ErrorCode | string, message: string) {
    super(message);
    this.name = 'ApiError';
    this.code = code;
  }
}

/** One entry of public/samples/manifest.json (git-ignored, see public/samples/README.md). */
export interface SampleMeta {
  id: string;
  /** File name inside public/samples/. Absent for built-in mock samples. */
  file?: string;
  title: { id: string; en: string };
  /** Ground truth, shown after the result. */
  kind: 'real' | 'fake';
  /** Language of the speech. The server's fixed language may differ. */
  language: 'id' | 'en';
  source: string;
  licence: string;
  /** Built-in sample that has no audio; only works with BACKEND = 'mock'. */
  mockOnly?: boolean;
  mockScenario?: 'real' | 'unclear' | 'synthetic';
}
