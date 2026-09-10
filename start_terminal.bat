@echo off
title Echelnet Deriv Unified Terminal
echo =========================================================
echo   Starting Echelnet Deriv Unified Terminal
echo   URL: http://localhost:5000
echo =========================================================
cd /d "%~dp0"
.\venv\Scripts\python.exe run_web.py
pause
