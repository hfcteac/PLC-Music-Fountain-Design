@echo off
chcp 65001 >nul
cd /d "%~dp0"

set "PY=D:\venv_oscilloscope\Scripts\python.exe"
if not exist "%PY%" (
    echo Python not found: %PY%
    echo Edit run.bat and set PY to your python.exe
    pause
    exit /b 1
)

"%PY%" main.py %*
if errorlevel 1 pause
