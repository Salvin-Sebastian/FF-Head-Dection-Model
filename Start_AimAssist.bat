@echo off
echo ========================================
echo   Free Fire Headshot Aim Assist
echo   By Salvin Sebastian (@Salvin-Sebastian)
echo   LLM-Powered Aim Assist for MSI Game Booster
echo ========================================
echo.
echo Starting aim assist...
echo.
echo Keyboard Shortcuts:
echo   CTRL + Shift + Q - Quit
echo   CTRL + Shift + A - Toggle Aim Assist
echo   CTRL + Shift + P - Pause/Resume
echo.
echo Press any key to start, or CTRL+C to cancel...
pause >nul

cd /d "%~dp0"

REM Silently sync latest cloud-trained weights if git is configured
where git >nul 2>&1
if not errorlevel 1 (
    git pull --rebase >nul 2>&1
)

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo Python not found! Please install Python 3.9+
    pause
    exit /b 1
)

REM Check if dependencies are installed
python -c "import cv2, numpy, pyautogui, mss" >nul 2>&1
if errorlevel 1 (
    echo Installing dependencies...
    pip install -r requirements.txt
    if errorlevel 1 (
        echo Failed to install dependencies!
        pause
        exit /b 1
    )
)

REM Start aim assist
python aim_assist.py %*

pause
