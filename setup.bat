@echo off
echo.
echo ╔══════════════════════════════════════════╗
echo ║   Exoplanet Detector — Environment Setup ║
echo ╚══════════════════════════════════════════╝
echo.

echo ▶ Creating virtual environment (.venv)...
python -m venv .venv

echo ▶ Upgrading pip...
.venv\Scripts\python.exe -m pip install --upgrade pip -q

echo ▶ Installing dependencies (this takes ~2 minutes)...
.venv\Scripts\pip.exe install -r requirements.txt

echo.
echo ✓ Setup complete!
echo.
echo To activate the environment and run:
echo   .venv\Scripts\activate
echo   python main.py
echo.
pause
