@echo off
REM ---------------------------------------------------------------------------
REM ML Studio - Windows setup (Python 3.11)
REM Creates .venv, installs the unified requirements and verifies the checkout.
REM Usage (from anywhere):  scripts\setup_windows.bat
REM ---------------------------------------------------------------------------
setlocal
cd /d "%~dp0.."

echo === ML Studio setup: %CD% ===

where py >nul 2>nul
if %ERRORLEVEL%==0 (
    py -3.11 --version >nul 2>nul
    if errorlevel 1 (
        echo ERROR: Python 3.11 was not found via "py -3.11".
        echo Install Python 3.11 from https://www.python.org/downloads/ and retry.
        exit /b 1
    )
    set "PY=py -3.11"
) else (
    python --version >nul 2>nul
    if errorlevel 1 (
        echo ERROR: Python was not found on PATH. Install Python 3.11 and retry.
        exit /b 1
    )
    set "PY=python"
)

if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment .venv ...
    %PY% -m venv .venv
    if errorlevel 1 goto :failed
) else (
    echo Reusing existing virtual environment .venv
)

echo Upgrading pip ...
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto :failed

echo Installing unified requirements ^(this downloads TensorFlow, please wait^) ...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto :failed

echo Running pip check ...
".venv\Scripts\python.exe" -m pip check
if errorlevel 1 goto :failed

echo Verifying the checkout ...
".venv\Scripts\python.exe" scripts\verify_install.py
if errorlevel 1 goto :failed

echo.
echo Setup finished.
echo   1^) Install the owner-local image handoff when you have it:
echo        .venv\Scripts\python.exe scripts\install_image_artifacts.py A3-Verified-Handoff.zip
echo   2^) Run the tests:
echo        scripts\verify_windows.bat
echo   3^) Start the app:
echo        scripts\start_app.bat
endlocal
exit /b 0

:failed
echo.
echo SETUP FAILED - see the messages above.
endlocal
exit /b 1
