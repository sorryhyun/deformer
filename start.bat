@echo off
rem DeFormer web UI: http://127.0.0.1:8000, opened in the browser. Double-click to start.
cd /d "%~dp0"
".venv\Scripts\python.exe" tasks.py start
if errorlevel 1 pause
