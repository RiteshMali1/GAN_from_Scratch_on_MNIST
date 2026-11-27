@echo off
cd /d "%~dp0"
py -3.11 --version >nul 2>nul
if errorlevel 1 (
    python --version >nul 2>nul
    if errorlevel 1 (
        echo Python 3.11 or a compatible Python installation is required.
        exit /b 1
    )
    python -m venv .venv
) else (
    py -3.11 -m venv .venv
)
if errorlevel 1 exit /b 1
.venv\Scripts\python.exe -m pip install --upgrade pip || exit /b 1
.venv\Scripts\python.exe -m pip install -r requirements.txt || exit /b 1
echo Setup completed.
pause
