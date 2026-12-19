@echo off
cd /d "%~dp0"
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
python -m sentinel.cli setup
python -m sentinel.cli serve --open
pause
