@echo off
REM Author: Salvin Sebastian (https://github.com/Salvin-Sebastian)
cd /d "%~dp0"
echo === Pulling latest 24/7 cloud-trained model weights ===
git pull --rebase
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Git pull failed. Make sure this folder is connected to your GitHub remote.
    pause
    exit /b 1
)
echo.
echo Latest model synced to models\head_detector.pth!
echo You can now launch: python aim_assist.py --auto-train
pause
