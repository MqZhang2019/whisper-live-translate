@echo off
chcp 65001 >nul
cd /d "%~dp0"
set HF_ENDPOINT=https://hf-mirror.com
echo Starting Whisper Live Translate...
".venv\Scripts\python.exe" main.py
pause
