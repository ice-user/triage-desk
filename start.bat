@echo off
rem Double-click to start the triage app on http://localhost:8010
rem The first time, it asks for your free Groq key and saves it in .env (kept out of git).
cd /d "%~dp0"

if exist .env goto run
echo.
echo Get a free key at https://console.groq.com/keys  (it starts with gsk_)
echo Leave it blank and press Enter to run without the AI assistant.
echo.
set "KEY="
set /p "KEY=Paste your Groq API key here and press Enter: "
if not "%KEY%"=="" (echo GROQ_API_KEY=%KEY%)> .env

:run
if exist .env for /f "usebackq eol=# tokens=1,* delims==" %%a in (".env") do set "%%a=%%b"

if not exist artifacts\model.joblib if not exist artifacts\metrics.json (
  echo First run: training the model, about a minute...
  python -m triage.train
)

rem Local demo: show a "Try the demo" button on the login page so no account is needed.
rem Remove this line (and set ADMIN_EMAIL / ADMIN_PASSWORD in .env) to require real accounts.
if not defined DEMO_MODE set "DEMO_MODE=true"

echo.
echo Starting... the page opens in your browser in a few seconds.
echo Keep this window open. Close it to stop the app.
start "" /b cmd /c "timeout /t 5 >nul & start "" http://localhost:8010"
python -m uvicorn api.main:app --port 8010
pause
