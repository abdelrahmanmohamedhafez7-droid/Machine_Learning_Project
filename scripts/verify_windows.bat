@echo off
REM ---------------------------------------------------------------------------
REM ML Studio - Windows verification script
REM Runs the full combined test suite and the installation self-check.
REM Usage:  scripts\verify_windows.bat
REM ---------------------------------------------------------------------------
setlocal
cd /d "%~dp0.."

if not exist ".venv\Scripts\python.exe" (
    echo ERROR: .venv not found. Run scripts\setup_windows.bat first.
    exit /b 1
)

echo === Combined test suite ===
".venv\Scripts\python.exe" -m pytest tests -q
if errorlevel 1 (
    echo.
    echo TESTS FAILED - see the output above.
    endlocal
    exit /b 1
)

echo.
echo === Installation self-check ===
".venv\Scripts\python.exe" scripts\verify_install.py
if errorlevel 1 (
    echo.
    echo VERIFICATION FAILED - see the output above.
    endlocal
    exit /b 1
)

echo.
echo All checks passed.
endlocal
exit /b 0
