@echo off
REM Author: Salvin Sebastian (https://github.com/Salvin-Sebastian)
REM One-time setup for Windows Task Scheduler: automatically runs Auto_Harvest_And_Sync.bat
REM in the background at logon and every 3 hours whenever your PC is on, then GitHub Actions
REM trains HeadDetectorCNN in the cloud even after you turn off your laptop.
cd /d "%~dp0"

echo ========================================
echo   FF AimAssist - Automatic Trainer Setup
echo   By Salvin Sebastian
echo ========================================
echo.
set /p COOKIE_SRC="Enter full path to cookies.txt (or press Enter if cookies.txt is already in this folder): "
if not "%COOKIE_SRC%"=="" (
    if exist "%COOKIE_SRC%" (
        copy /Y "%COOKIE_SRC%" "%~dp0cookies.txt" >nul
        echo Copied cookies into gitignored cookies.txt.
    ) else (
        echo [WARN] File not found: %COOKIE_SRC% (continuing without copying)
    )
)

set "TASK_NAME=FF_AimAssist_AutoHarvest"
set "RUNNER_VBS=%~dp0Run_Auto_Harvest_Hidden.vbs"
echo Set WshShell = CreateObject("WScript.Shell") > "%RUNNER_VBS%"
echo WshShell.Run Chr(34) ^& "%~dp0Auto_Harvest_And_Sync.bat" ^& Chr(34), 0, False >> "%RUNNER_VBS%"

schtasks /Create /F /TN "%TASK_NAME%" /SC HOURLY /MO 3 /TR "wscript.exe \"%RUNNER_VBS%\""
schtasks /Create /F /TN "%TASK_NAME%_Logon" /SC ONLOGON /DELAY 0002:00 /TR "wscript.exe \"%RUNNER_VBS%\""

echo.
echo Installed scheduled tasks: %TASK_NAME% (every 3h) and %TASK_NAME%_Logon.
echo Next: You can test it once now with: Auto_Harvest_And_Sync.bat
pause
