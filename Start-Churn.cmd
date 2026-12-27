@echo off
cd /d "%~dp0"
echo Open http://127.0.0.1:8502
".venv\Scripts\python.exe" -m streamlit run app.py
if errorlevel 1 pause
