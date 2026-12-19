@echo off
rem Demo mode: simulated prices that trend up, so BUY proposals appear and you can
rem show the approval step and the ethics checks. Real mode is start.bat.
cd /d "%~dp0"
set SENTINEL_DEMO=1
where python >nul 2>nul
if errorlevel 1 (
  echo Python 3.10 or newer is required. Install it from https://www.python.org/downloads/ and tick "Add python.exe to PATH".
  pause
  exit /b 1
)
if not exist venv (
  echo Creating virtual environment...
  python -m venv venv
)
call venv\Scripts\activate
echo Installing requirements (first time takes a few minutes)...
pip install -q -r requirements.txt
if errorlevel 1 (
  echo Installing requirements failed. Check your internet connection.
  pause
  exit /b 1
)
echo.
echo DEMO MODE: prices are simulated, not real. Data is kept apart from the real-data version.
echo.
python -m sentinel.cli setup
python -m sentinel.cli serve --open
pause
