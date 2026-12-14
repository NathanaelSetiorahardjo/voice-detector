// Vercel Function: POST /api/analyze -> the Hugging Face Space's POST /analyze.
//
// The browser sends the audio as the raw request body (as for app/backend); this function passes
// it on unchanged and returns the Space's JSON. The Space address comes from the server-only env
// var SPACE_URL (Vercel project settings), never from the code or the client bundle.
// Privacy: the audio only passes through memory. Nothing here logs or stores it.
// Vercel limits a function's request body to 4.5 MB: the frontend caps uploads with
// VITE_MAX_UPLOAD_MB=4 so users get the "file too large" screen instead of a bare 413.

// Read through globalThis so this compiles with or without @types/node.
const env = (globalThis as { process?: { env: Record<string, string | undefined> } }).process?.env ?? {};

export const config = { maxDuration: 300 };

const json = (status: number, body: unknown) =>
  new Response(JSON.stringify(body), {
    status,
    headers: { 'content-type': 'application/json', 'cache-control': 'no-store' },
  });

const unreachable = (message: string) => json(502, { error: { code: 'network', message } });

export async function POST(request: Request): Promise<Response> {
  const base = (env.SPACE_URL ?? '').trim().replace(/\/+$/, '');
  if (!base) {
    return json(500, { error: { code: 'server_error', message: 'SPACE_URL is not set on the server.' } });
  }
  const body = await request.arrayBuffer();
  let res: Response;
  try {
    res = await fetch(`${base}/analyze`, {
      method: 'POST',
      body,
      headers: { 'content-type': request.headers.get('content-type') || 'application/octet-stream' },
      signal: AbortSignal.timeout(290_000),
    });
  } catch {
    return unreachable('The model server could not be reached. It may be waking up: try again in a minute.');
  }
  const text = await res.text();
  if (!(res.headers.get('content-type') ?? '').includes('application/json')) {
    // A sleeping or restarting Space answers with an HTML page, not the backend's JSON.
    return unreachable('The model server is starting. Try again in a minute or two.');
  }
  return new Response(text, {
    status: res.status,
    headers: { 'content-type': 'application/json', 'cache-control': 'no-store' },
  });
}
