// Word error rate against the task 1 test scripts. A port of src/vdetect/eval/wer.py (normalize +
// align), so the app shows the same numbers as the report: lowercase, punctuation removed (hyphens
// and apostrophes inside words kept), numbers NOT spelled out ("5" vs "lima" is a substitution).
// WER = (S + D + I) / N, N = words in the script.

export type ScriptKey = 'A' | 'B';

export const SCRIPTS: Record<ScriptKey, { lang: 'id' | 'en'; text: string }> = {
  A: {
    lang: 'id',
    text:
      'Halo Ma, ini aku. Aku lagi di kantor polisi karena kecelakaan motor. Tolong segera transfer ' +
      'lima juta ke rekening teman aku, nanti aku kirim nomornya. Jangan bilang Papa dulu ya, aku malu.',
  },
  B: {
    lang: 'en',
    text:
      "Hi Mom, it's me. I'm at the police station because I had a motorbike accident. Please transfer " +
      "five million to my friend's account right away, I'll send you the number later. Don't tell Dad " +
      "yet, I'm embarrassed.",
  },
};

export type Op = 'C' | 'S' | 'D' | 'I';
export type AlignedWord = [Op, string | null, string | null]; // (op, script word, transcript word)

export interface WerResult {
  ops: AlignedWord[];
  n: number;
  c: number;
  s: number;
  d: number;
  i: number;
  errors: number;
  wer: number;
}

const PUNCT = /[^\p{L}\p{N}\p{M}_\s'-]/gu;
const EDGE = /(?<![\p{L}\p{N}\p{M}_])['-]+|['-]+(?![\p{L}\p{N}\p{M}_])/gu;

export function normalize(text: string): string[] {
  let t = (text || '').normalize('NFKC').toLowerCase();
  t = t.replace(/[’‘]/g, "'").replace(/–/g, '-').replace(/—/g, ' ');
  t = t.replace(PUNCT, ' ').replace(EDGE, ' ');
  return t.split(/\s+/).filter(Boolean);
}

/** Levenshtein alignment with unit costs; ties prefer match/substitution, then deletion, then insertion. */
export function align(ref: string[], hyp: string[]): AlignedWord[] {
  const n = ref.length;
  const m = hyp.length;
  const dp: number[][] = Array.from({ length: n + 1 }, (_, a) => {
    const row = new Array<number>(m + 1).fill(0);
    row[0] = a;
    return row;
  });
  for (let b = 0; b <= m; b++) dp[0][b] = b;
  for (let a = 1; a <= n; a++)
    for (let b = 1; b <= m; b++)
      dp[a][b] = Math.min(dp[a - 1][b - 1] + (ref[a - 1] !== hyp[b - 1] ? 1 : 0), dp[a - 1][b] + 1, dp[a][b - 1] + 1);
  const ops: AlignedWord[] = [];
  let a = n;
  let b = m;
  while (a > 0 || b > 0) {
    if (a > 0 && b > 0 && dp[a][b] === dp[a - 1][b - 1] + (ref[a - 1] !== hyp[b - 1] ? 1 : 0)) {
      ops.push([ref[a - 1] === hyp[b - 1] ? 'C' : 'S', ref[a - 1], hyp[b - 1]]);
      a--;
      b--;
    } else if (a > 0 && dp[a][b] === dp[a - 1][b] + 1) {
      ops.push(['D', ref[a - 1], null]);
      a--;
    } else {
      ops.push(['I', null, hyp[b - 1]]);
      b--;
    }
  }
  return ops.reverse();
}

export function wordErrorRate(refText: string, hypText: string): WerResult {
  const ref = normalize(refText);
  const ops = align(ref, normalize(hypText));
  const count = (o: Op) => ops.filter((x) => x[0] === o).length;
  const [c, s, d, i] = [count('C'), count('S'), count('D'), count('I')];
  const errors = s + d + i;
  const n = ref.length;
  return { ops, n, c, s, d, i, errors, wer: n ? errors / n : errors > 0 ? 1 : 0 };
}

export type SpanKind = 'S' | 'D' | 'I' | 'mixed';

/** Consecutive errors grouped into spans, for the error list (same as error_spans in wer.py). */
export function errorSpans(ops: AlignedWord[]): { ref: string; hyp: string; kind: SpanKind }[] {
  const spans: { ref: string; hyp: string; kind: SpanKind }[] = [];
  let cur: AlignedWord[] = [];
  const close = () => {
    if (!cur.length) return;
    const kinds = new Set(cur.map((x) => x[0]));
    spans.push({
      ref: cur.map((x) => x[1]).filter(Boolean).join(' ') || '–',
      hyp: cur.map((x) => x[2]).filter(Boolean).join(' ') || '–',
      kind: kinds.size > 1 ? 'mixed' : ([...kinds][0] as SpanKind),
    });
    cur = [];
  };
  for (const op of ops) {
    if (op[0] === 'C') close();
    else cur.push(op);
  }
  close();
  return spans;
}
