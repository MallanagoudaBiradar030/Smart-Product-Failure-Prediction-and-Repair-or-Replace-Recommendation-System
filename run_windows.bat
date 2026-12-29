@echo off
title SmartRepair - Setup and Web App
if not exist .venv (
  py -m venv .venv
)
call .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python main.py --download
python main.py --train
if errorlevel 1 (
  echo.
  echo Setup or training failed. Read the error above.
  pause
  exit /b 1
)
echo.
echo SmartRepair is starting at http://127.0.0.1:8000
uvicorn webapp:app --host 127.0.0.1 --port 8000
pause
