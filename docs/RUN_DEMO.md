# Running the CekSuara demo (Windows laptop)

One double-click starts everything: a single server on port 8000 serves both the web page and the
API, and the browser opens at http://127.0.0.1:8000 once the model has loaded.

## Every time

1. Open the repo folder and double-click `scripts\start_demo.bat`
   (or in cmd: `scripts\start_demo.bat`).
2. Wait for the browser to open. The first start of the day takes about a minute while the model loads.
3. Check the line "Detection model: E2-frozen" on the result screen. If a purple
   "placeholder model" banner shows instead, the checkpoint is missing (see below).
4. Stop: close the "CekSuara server" window.

Variants:

| Command | When |
| --- | --- |
| `scripts\start_demo.bat offline` | Venue Wi-Fi is bad. Uses only the local model cache; the models must have loaded once before on this laptop. |
| `scripts\start_demo.bat rebuild` | After pulling a frontend change: rebuilds the web page first. |

## One-time setup (already done on the dev laptop)

```bat
py -3.10 -m venv .venv
.venv\Scripts\activate
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e .
winget install --id Gyan.FFmpeg -e
```

Node.js LTS is needed only for the first start (it builds the web page into `app\frontend\dist`).
Keep model caches off a full C: drive with `setx HF_HOME D:\whisper-cache\hf`.

The model: put `best.pt` and its `calibration.json` in `checkpoints\E2-frozen\seed0\`
(docs/APP_MODEL.md). Do not put full E2, E3 or E3-frozen checkpoints in `checkpoints\`: the app
prefers them, but they are slower on a CPU and not calibrated, so the false-alarm rate would change.

## Before presenting

- Run the app once with internet the day before, so every model is cached; then `offline` works.
- Use the laptop's own browser for the live microphone: browsers allow the mic only on
  `localhost`/`127.0.0.1` or https. A phone on the same Wi-Fi at `http://<laptop-ip>:8000` can
  upload files but cannot record (and needs `--host 0.0.0.0` in the bat file).
- Close heavy apps: one 4 s window takes about 1 to 2 s on the laptop CPU.
- Say what the score means: "likely synthetic" plus a confidence, an estimate and not proof.
  Calibrated so that about 1 in 10 real Indonesian clips is flagged (10% false alarms).
  No audio is stored.

## If something goes wrong

| What you see | Fix |
| --- | --- |
| "No .venv" | Do the one-time setup above. |
| "Node.js is missing" | Install Node.js LTS once, or copy a built `app\frontend\dist` folder from a teammate. |
| Purple "placeholder model" banner | No checkpoint found: put `best.pt` in `checkpoints\E2-frozen\seed0\`. |
| Server window shows an ffmpeg error | `winget install --id Gyan.FFmpeg -e`, open a new terminal, or set `VDETECT_FFMPEG`. |
| "Server unreachable" in the page | The server window closed or crashed: read its last lines, start again. |
| Port 8000 already in use | The demo is probably already running; the bat file then just opens the browser. |
| `offline` fails to start | A model was never cached: run once without `offline` while online. |

Developers who change the frontend can still run it with hot reload: start the server as above,
then `cd app\frontend && npm run dev` and open http://localhost:5173.
