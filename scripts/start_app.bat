@echo off
REM ---------------------------------------------------------------------------
REM ML Studio - Windows startup script
REM Starts the Flask application at http://127.0.0.1:5000 with no retraining.
REM Set FLASK_PORT / FLASK_HOST before running to change the binding.
REM ---------------------------------------------------------------------------
setlocal
cd /d "%~dp0.."

if not exist ".venv\Scripts\python.exe" (
    echo ERROR: .venv not found. Run scripts\setup_windows.bat first.
    exit /b 1
)

if not defined FLASK_HOST set "FLASK_HOST=127.0.0.1"
if not defined FLASK_PORT set "FLASK_PORT=5000"

echo ML Studio starting on http://%FLASK_HOST%:%FLASK_PORT%
echo Press Ctrl+C to stop the server.
echo.
".venv\Scripts\python.exe" app.py
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
    echo.
    echo The application exited with code %RC%.
    echo Check the console output above, then try scripts\verify_install.py.
)
endlocal & exit /b %RC%
