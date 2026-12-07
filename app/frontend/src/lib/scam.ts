// Scam-phrase flags from the transcript. Shown SEPARATELY from the score and never change it.
//
// DRAFT: the phrase lists below are not verified or reviewed. The team should review them
// before the demo (see app/frontend/README.md, open questions). Matching is a plain,
// case-insensitive whole-word search, so it is only a hint, never evidence.

export type ScamCategory = 'urgency' | 'money' | 'secrecy' | 'codes' | 'emergency' | 'prize';

export const SCAM_PHRASES: Record<ScamCategory, string[]> = {
  urgency: ['segera', 'sekarang juga', 'saat ini juga', 'buruan', 'right now', 'immediately', 'urgent', 'hurry'],
  money: ['transfer', 'kirim uang', 'kirimkan uang', 'rekening', 'pinjam uang', 'send money', 'wire', 'bank account'],
  secrecy: ['jangan bilang', 'jangan beri tahu', 'jangan kasih tahu', 'rahasia', "don't tell", 'do not tell', 'keep this secret'],
  codes: ['kode otp', 'otp', 'pin', 'kata sandi', 'kode verifikasi', 'password', 'verification code'],
  emergency: ['kecelakaan', 'ditahan', 'polisi', 'rumah sakit', 'darurat', 'accident', 'arrested', 'police', 'hospital', 'emergency'],
  prize: ['hadiah', 'menang undian', 'undian', 'you won', 'prize', 'lottery'],
};

export interface ScamHit {
  category: ScamCategory;
  phrase: string;
  start: number;
  end: number;
}

function escapeRegExp(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

const COMPILED: { category: ScamCategory; phrase: string; re: RegExp }[] = (
  Object.entries(SCAM_PHRASES) as [ScamCategory, string[]][]
).flatMap(([category, phrases]) =>
  phrases.map((phrase) => ({
    category,
    phrase,
    re: new RegExp(`\\b${escapeRegExp(phrase)}\\b`, 'gi'),
  })),
);

/** All matches, sorted by position, overlapping matches merged (the longer phrase wins). */
export function findScamHits(transcript: string): ScamHit[] {
  const hits: ScamHit[] = [];
  for (const { category, phrase, re } of COMPILED) {
    re.lastIndex = 0;
    for (const m of transcript.matchAll(re)) {
      const start = m.index ?? 0;
      hits.push({ category, phrase, start, end: start + m[0].length });
    }
  }
  hits.sort((a, b) => a.start - b.start || b.end - b.start - (a.end - a.start));
  const merged: ScamHit[] = [];
  for (const h of hits) {
    const last = merged[merged.length - 1];
    if (last && h.start < last.end) continue;
    merged.push(h);
  }
  return merged;
}

export interface Segment {
  text: string;
  hit?: ScamHit;
}

/** Splits the transcript into plain and flagged segments, for highlighting. */
export function segmentTranscript(transcript: string, hits: ScamHit[]): Segment[] {
  const out: Segment[] = [];
  let pos = 0;
  for (const h of hits) {
    if (h.start > pos) out.push({ text: transcript.slice(pos, h.start) });
    out.push({ text: transcript.slice(h.start, h.end), hit: h });
    pos = h.end;
  }
  if (pos < transcript.length) out.push({ text: transcript.slice(pos) });
  return out;
}

export function categoriesOf(hits: ScamHit[]): ScamCategory[] {
  return [...new Set(hits.map((h) => h.category))];
}
