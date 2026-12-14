// Fails if an audio or video file is tracked by git anywhere under app/frontend.
// CLAUDE.md hard rule 6: no audio is committed. Run: npm run check:no-audio
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { dirname, resolve } from 'node:path';

const here = dirname(fileURLToPath(import.meta.url));
const root = resolve(here, '..');
const AUDIO = /\.(wav|mp3|flac|ogg|oga|opus|m4a|aac|amr|3gp|webm|wma|aif|aiff|mp4|mov)$/i;

const out = execFileSync('git', ['ls-files', '-z', '--', '.'], { cwd: root }).toString('utf8');
const bad = out.split('\0').filter((f) => f && AUDIO.test(f));

if (bad.length > 0) {
  console.error('Audio/video files are tracked by git (not allowed):');
  for (const f of bad) console.error('  ' + f);
  process.exit(1);
}
console.log('check:no-audio OK, no audio files are tracked under app/frontend.');
