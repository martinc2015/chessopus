@echo off
REM Levanta el monitor de la etapa 2 en http://localhost:5001 (solo lectura)
cd /d "%~dp0.."
if not exist ".venv\Scripts\pythonw.exe" (.venv\Scripts\python.exe -m dashboard.server & goto :eof)
start "" /min ".venv\Scripts\pythonw.exe" -m dashboard.server --port 5001
