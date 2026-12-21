@echo off
rem Opens the one-read experts window. Needs Python 3 (python.org).
where py >nul 2>nul
if %errorlevel%==0 (
  py -3 "%~dp0moepack.py" %*
) else (
  python "%~dp0moepack.py" %*
)
if errorlevel 1 pause
