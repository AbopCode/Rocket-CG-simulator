@echo off
rem Rocket CG Simulator - Windows launcher.
rem First run: creates .venv and installs the requirements (needs internet once).
rem Later runs: start the app straight away, offline.
rem Extra arguments are passed through, e.g.  run_windows.bat --safe
cd /d "%~dp0"

if exist ".venv\installed.ok" goto run

echo === First run: setting up the Python environment (needs internet, 2-5 minutes) ===
rem Prefer 3.12 / 3.13 / 3.11: the 3D library (VTK) has ready-made wheels for these.
if not exist ".venv\Scripts\python.exe" py -3.12 -m venv .venv 2>nul
if not exist ".venv\Scripts\python.exe" py -3.13 -m venv .venv 2>nul
if not exist ".venv\Scripts\python.exe" py -3.11 -m venv .venv 2>nul
if not exist ".venv\Scripts\python.exe" python -m venv .venv 2>nul
if not exist ".venv\Scripts\python.exe" (
    echo.
    echo Could not find Python. Install Python 3.12 from https://www.python.org
    echo and tick "Add python.exe to PATH" during installation.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)"
if errorlevel 1 (
    echo.
    echo Python 3.11 or newer is required. Delete the .venv folder, install a newer Python and try again.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo Package installation failed - check the internet connection and run this file again.
    pause
    exit /b 1
)
echo ok> ".venv\installed.ok"

:run
".venv\Scripts\python.exe" -m rocketcg %*
if errorlevel 1 pause
