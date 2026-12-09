import type { AnalyzeResult, SampleMeta } from '../api/types';

/** Everything the result screen needs. */
export interface ResultView {
  result: AnalyzeResult;
  /** Coarse peak levels (50 ms each) for the waveform; null when the browser could not decode the file. */
  peaks: number[] | null;
  /** Seconds of audio the peaks cover. */
  duration: number | null;
  /** Set when the audio came from a sample clip (its ground truth is shown after the result). */
  sample?: SampleMeta;
  mode: 'file' | 'live';
}
