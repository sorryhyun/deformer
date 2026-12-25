@echo off
rem DeFormer web UI: http://127.0.0.1:8417 (next free port if busy), opened in the browser. Double-click to start.
cd /d "%~dp0"
rem One block, which cmd reads as a whole: an update from the page replaces this file while it runs.
(
  ".venv\Scripts\python.exe" tasks.py start
  if errorlevel 1 pause
  exit /b
)
