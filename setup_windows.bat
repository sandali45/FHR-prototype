@echo off
title FHR_I Web Setup
echo ==========================================
echo FHR_I - Flask Web Application Setup
echo ==========================================

py -3.11 --version
if errorlevel 1 (
  echo Python 3.11 was not found.
  echo Install Python 3.11 and try again.
  pause
  exit /b 1
)

if not exist .venv (
  py -3.11 -m venv .venv
)

call .venv\Scripts\activate.bat

python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt

echo.
echo Setup complete.
echo Copy best_forensic_htr_adaptive_model_v3.pth into model\checkpoints\
echo Then run:
echo python verify_model.py
echo python app.py
echo.
pause
