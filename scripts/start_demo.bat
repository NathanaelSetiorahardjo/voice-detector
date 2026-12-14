@echo off
rem Start the CekSuara demo on Windows: backend (port 8000) and frontend (port 5173), each in its
rem own window, then open the browser once the backend has loaded its model.
rem   scripts\start_demo.bat          (from anywhere; close the two windows to stop)
rem The model is the first checkpoint found in checkpoints\ (docs\APP_MODEL.md).
setlocal
cd /d "%~dp0.."
if not exist ".venv\Scripts\python.exe" (
  echo No .venv in %CD%. Create it first: py -3.10 -m venv .venv, then pip install -r requirements.txt and pip install -e .
  exit /b 1
)
start "CekSuara backend" cmd /k ".venv\Scripts\python -m uvicorn app.backend.main:app --host 127.0.0.1 --port 8000"
if not exist "app\frontend\node_modules" (
  echo Installing frontend packages once...
  pushd app\frontend
  call npm install --no-audit --no-fund
  popd
)
start "CekSuara frontend" cmd /k "cd /d app\frontend && npm run dev"
echo Waiting for the backend to load the model (the first start may download model weights)...
set /a tries=0
:wait
timeout /t 3 /nobreak >nul
set /a tries+=1
curl -s http://127.0.0.1:8000/health > "%TEMP%\ceksuara_health.json" 2>nul
findstr /c:"\"status\":\"ok\"" "%TEMP%\ceksuara_health.json" >nul && goto ready
if %tries% geq 300 (
  echo The backend did not come up in 15 minutes. Look at the "CekSuara backend" window for the error.
  exit /b 1
)
goto wait
:ready
echo Backend ready:
type "%TEMP%\ceksuara_health.json"
echo.
endlocal & start "" http://localhost:5173
