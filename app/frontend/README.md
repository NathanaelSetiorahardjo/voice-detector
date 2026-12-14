# App frontend (realtime workstream)

Phone-first web page for the demo. Placeholder name: **CekSuara**. Bahasa Indonesia by default,
English with the ID/EN toggle. Vite + React + TypeScript; runtime dependencies are only `react`,
`react-dom` and the self-hosted font package `@fontsource-variable/plus-jakarta-sans`.

Flow: Home (upload, record, sample clips) -> Recording (live meter every 2 s) or Analysing (4 steps)
-> Result. Error screens: too short, too noisy (with "Analyse anyway"), no speech found, plus
file too large, unsupported format, microphone denied/unavailable, server unreachable.

## Run it

```bash
cd app/frontend
npm install
npm run dev          # http://localhost:5173
npm run build        # typecheck + production build
npm run check:no-audio
```

For the demo you do not need this: `scripts\start_demo.bat` builds the page once and the backend
serves it on port 8000 (docs/RUN_DEMO.md). The built page calls the API on its own origin.

It talks to the real backend (`BACKEND = 'real'` in `src/api/client.ts`), so start `app/backend` first.
For a UI-only preview set `BACKEND = 'mock'`: a purple banner then says so, and nothing it shows is a real detection.
In mock mode, force a case with a URL parameter: `?mock=real|unclear|synthetic|too_short|too_noisy|no_speech|server_error`.
`?dummy=0` hides the "placeholder model" banner.

## Switching from mock to the real backend

Every API call is in `src/api/client.ts`. Change one line there:

```ts
export const BACKEND = 'real' as 'mock' | 'real';
```

Then start the backend as described in `app/backend/README.md` and, if it is not on
`http://127.0.0.1:8000`, copy `.env.example` to `.env` and set `VITE_API_BASE`. The backend allows
any origin by default (its env var `VDETECT_CORS_ORIGINS` defaults to `*`); list the frontend
origin there for anything beyond local testing.

The frontend follows the backend README (PR #11): `POST /analyze` with the audio as the **raw
request body**, and `WebSocket /stream` with `start` / binary Float32 frames / `stop`.

**Phones:** the microphone only works on `https` or `localhost`. A phone opening
`http://<laptop-ip>:5173` can upload files but cannot record; use an https tunnel or the laptop.

## Sample clips

Clips are never committed. Put them in `public/samples/` (git-ignored) with a `manifest.json`;
see `public/samples/README.md` for the allowed sources and the format. Without a manifest, mock
mode shows three fake samples without audio, and real mode shows no samples.

## Privacy and ethics (CLAUDE.md hard rules, ethics rules)

- Audio stays in the browser's memory and goes only to the backend. No storage, no analytics, no
  third-party requests (the font is self-hosted).
- The waveform keeps only coarse peak levels (one number per 50 ms), never the audio.
- Wording: "likely synthetic" and "this is an estimate, not proof", always shown with the score.
- The microphone starts only after a tap.
- `.gitignore` blocks audio extensions here; `npm run check:no-audio` fails if one is tracked.

## What is verified and what is not

Checked in a cloud container without Vite and without network:

- Type check (strict) with loose stand-ins for the React types; esbuild bundle.
- Every screen at 360 px in Chromium: no horizontal scroll, touch targets >= 44 px, focus moves to
  each screen's heading, no console errors; palette contrast checked against WCAG AA.
- The real-backend code path (`BACKEND = 'real'`) against a stand-in server written from the
  backend README: raw-body upload, error shapes, WebSocket start/ready/window/stop/end, ~100 ms
  Float32 frames from Chromium's fake microphone, cancel, dropped connection, mic denied.

Not verified:

- `npm install`, `npm run dev` and `vite build` (Vite could not be installed there).
- The real FastAPI backend (PR #11) and a real microphone; phones and Safari/iOS.
- The Plus Jakarta Sans font (screenshots used a fallback font, so line breaks at 360 px can differ).
- Screen readers; only the markup (landmarks, headings, table, aria-live) was checked.

## Needs a human

- The Indonesian texts and the advice panel are drafts: review by a native speaker.
- The scam-phrase list in `src/lib/scam.ts` is a draft ID/EN keyword list: review and extend.
- `threshold` and the `too_noisy` cut-off are still placeholders in the backend; the UI shows
  bands only, never `above_threshold`.
