@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
    echo Brak srodowiska .venv. Utworz je i zainstaluj zaleznosci zgodnie z README.
    pause
    exit /b 1
)
set "PYTHONPATH=%~dp0src"
start "" ".venv\Scripts\pythonw.exe" -m moralnosc.gui
