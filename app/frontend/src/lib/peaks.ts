// Waveform data. We keep only coarse peak levels (one number per 50 ms), never the audio itself.

export const PEAK_SEC = 0.05;

/** Max-pools a long peak list down to at most `bins` values. */
export function resamplePeaks(peaks: number[], bins: number): number[] {
  if (peaks.length <= bins) return peaks.slice();
  const out: number[] = [];
  const step = peaks.length / bins;
  for (let i = 0; i < bins; i++) {
    const from = Math.floor(i * step);
    const to = Math.max(from + 1, Math.floor((i + 1) * step));
    let m = 0;
    for (let j = from; j < to && j < peaks.length; j++) m = Math.max(m, peaks[j]!);
    out.push(m);
  }
  return out;
}

export interface DecodedPeaks {
  peaks: number[];
  duration: number;
}

/**
 * Decodes a file in the browser and returns its peak levels, or null when the browser cannot
 * decode the format (for example AMR). The decoded audio is dropped straight away.
 */
export async function decodePeaks(file: Blob): Promise<DecodedPeaks | null> {
  const Ctx: typeof AudioContext | undefined =
    window.AudioContext ?? (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
  if (!Ctx || file.size === 0) return null;
  let ctx: AudioContext | null = null;
  try {
    ctx = new Ctx();
    const buf = await ctx.decodeAudioData(await file.arrayBuffer());
    const data = buf.getChannelData(0);
    const per = Math.max(1, Math.round(buf.sampleRate * PEAK_SEC));
    const peaks: number[] = [];
    for (let i = 0; i < data.length; i += per) {
      let m = 0;
      const end = Math.min(data.length, i + per);
      for (let j = i; j < end; j++) {
        const v = Math.abs(data[j]!);
        if (v > m) m = v;
      }
      peaks.push(m);
    }
    return { peaks, duration: buf.duration };
  } catch {
    return null;
  } finally {
    void ctx?.close().catch(() => undefined);
  }
}
