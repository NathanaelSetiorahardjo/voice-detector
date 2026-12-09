import { MOCK_DURATION_SEC, mockPeaks } from '../api/mock';
import type { SampleMeta } from '../api/types';

/** Fake waveform for the built-in mock samples, which have no audio. */
export function mockSampleDecoded(): { peaks: number[]; duration: number } {
  return { peaks: mockPeaks(MOCK_DURATION_SEC), duration: MOCK_DURATION_SEC };
}

/**
 * Sample clips live only on this computer in public/samples/ (git-ignored). The list comes from
 * public/samples/manifest.json. See public/samples/README.md for the allowed sources.
 */
export async function loadSamples(): Promise<SampleMeta[]> {
  try {
    const res = await fetch(`${import.meta.env.BASE_URL}samples/manifest.json`, { cache: 'no-store' });
    if (!res.ok) return [];
    // The dev server answers a missing file with index.html; only accept JSON.
    if (!(res.headers.get('content-type') ?? '').includes('json')) return [];
    const data: unknown = await res.json();
    const list = (data as { samples?: unknown }).samples;
    return Array.isArray(list) ? (list as SampleMeta[]) : [];
  } catch {
    return [];
  }
}

export async function fetchSampleBlob(sample: SampleMeta): Promise<Blob> {
  if (!sample.file) return new Blob([], { type: 'audio/wav' });
  const res = await fetch(`${import.meta.env.BASE_URL}samples/${encodeURIComponent(sample.file)}`);
  if (!res.ok) throw new Error(`sample file missing: ${sample.file}`);
  return res.blob();
}

/** Built-in samples without audio, only used with the mock backend when no manifest exists. */
export const MOCK_SAMPLES: SampleMeta[] = [
  {
    id: 'mock-real',
    title: { id: 'Contoh A', en: 'Sample A' },
    kind: 'real',
    language: 'id',
    source: 'mock',
    licence: 'n/a',
    mockOnly: true,
    mockScenario: 'real',
  },
  {
    id: 'mock-fake',
    title: { id: 'Contoh B', en: 'Sample B' },
    kind: 'fake',
    language: 'en',
    source: 'mock',
    licence: 'n/a',
    mockOnly: true,
    mockScenario: 'synthetic',
  },
  {
    id: 'mock-hard',
    title: { id: 'Contoh C', en: 'Sample C' },
    kind: 'real',
    language: 'id',
    source: 'mock',
    licence: 'n/a',
    mockOnly: true,
    mockScenario: 'unclear',
  },
];
