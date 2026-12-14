@echo off
rem Start the CekSuara demo on Windows with one double-click: one server on port 8000 serves the
rem web page AND the API, then the browser opens http://127.0.0.1:8000 once the model is loaded.
rem   scripts\start_demo.bat            normal start
rem   scripts\start_demo.bat offline    no internet needed (models must have loaded once before)
rem   scripts\start_demo.bat rebuild    rebuild the web page first (after a frontend change)
rem Stop: close the "CekSuara server" window. Run guide: docs\RUN_DEMO.md
rem The model is the first checkpoint found in checkpoints\ (docs\APP_MODEL.md).
setlocal
cd /d "%~dp0.."
set "URL=http://127.0.0.1:8000"
if /i "%~1"=="offline" (
  set HF_HUB_OFFLINE=1
  set TRANSFORMERS_OFFLINE=1
  echo Offline mode: models come from the local cache only.
)
if not exist ".venv\Scripts\python.exe" (
  echo No .venv in %CD%. Create it first: py -3.10 -m venv .venv, then pip install -r requirements.txt and pip install -e .
  pause
  exit /b 1
)

rem Already running? Then only open the browser.
curl -s %URL%/health 2>nul | findstr /c:"\"status\":\"ok\"" >nul && (
  echo The demo is already running.
  start "" %URL%
  exit /b 0
)

rem Build the web page once (needs Node.js only for this step).
if /i "%~1"=="rebuild" if exist "app\frontend\dist" rmdir /s /q "app\frontend\dist"
if not exist "app\frontend\dist\index.html" (
  where npm >nul 2>nul || (
    echo The web page is not built yet and Node.js is missing. Install Node.js LTS, then run this again.
    pause
    exit /b 1
  )
  echo Building the web page once...
  pushd app\frontend
  if not exist node_modules call npm install --no-audit --no-fund
  call npm run build
  popd
  if not exist "app\frontend\dist\index.html" (
    echo The web page build failed; see the messages above.
    pause
    exit /b 1
  )
)

start "CekSuara server" cmd /k ".venv\Scripts\python -m uvicorn app.backend.main:app --host 127.0.0.1 --port 8000"
echo Waiting for the model to load (the first start may download model weights)...
set /a tries=0
:wait
timeout /t 3 /nobreak >nul
set /a tries+=1
curl -s %URL%/health > "%TEMP%\ceksuara_health.json" 2>nul
findstr /c:"\"status\":\"ok\"" "%TEMP%\ceksuara_health.json" >nul && goto ready
if %tries% geq 300 (
  echo The server did not come up in 15 minutes. Look at the "CekSuara server" window for the error.
  pause
  exit /b 1
)
goto wait
:ready
echo Server ready:
type "%TEMP%\ceksuara_health.json"
echo.
endlocal & start "" http://127.0.0.1:8000
