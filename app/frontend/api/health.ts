// Vercel Function: GET /api/health -> the Hugging Face Space's GET /health (which model is loaded).
// The Space address comes from the server-only env var SPACE_URL. See api/analyze.ts.

// Read through globalThis so this compiles with or without @types/node.
const env = (globalThis as { process?: { env: Record<string, string | undefined> } }).process?.env ?? {};

const json = (status: number, body: unknown) =>
  new Response(JSON.stringify(body), {
    status,
    headers: { 'content-type': 'application/json', 'cache-control': 'no-store' },
  });

export async function GET(): Promise<Response> {
  const base = (env.SPACE_URL ?? '').trim().replace(/\/+$/, '');
  if (!base) return json(500, { status: 'unconfigured', message: 'SPACE_URL is not set on the server.' });
  try {
    const res = await fetch(`${base}/health`, { signal: AbortSignal.timeout(15_000) });
    if (!(res.headers.get('content-type') ?? '').includes('application/json')) {
      return json(503, { status: 'starting' });
    }
    return json(res.status, await res.json());
  } catch {
    return json(502, { status: 'unreachable' });
  }
}
