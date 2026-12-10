@echo off
rem First run creates .venv and installs, then opens the demo. Usage: run_demo.bat [perp^|parallel] [--boxes]
cd /d "%~dp0"
if not exist .venv (
  python -m venv .venv
  .venv\Scripts\pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
  .venv\Scripts\pip install -r requirements.txt
)
set SCENE=%1
if "%SCENE%"=="" set SCENE=perp
.venv\Scripts\python run_final.py --scene %SCENE% --render %2 %3
