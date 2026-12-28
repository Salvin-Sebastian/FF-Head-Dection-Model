@echo off
REM Author: Salvin Sebastian (https://github.com/Salvin-Sebastian)
REM Silently harvests new YouTube clips on your home IP (--harvest-only) and pushes
REM training_data/ so GitHub Actions trains HeadDetectorCNN even after you shut down your PC.
cd /d "%~dp0"

git pull --rebase >nul 2>&1

set "COOKIE_ARG="
if defined FF_COOKIES_FILE (
    if exist "%FF_COOKIES_FILE%" set "COOKIE_ARG=--cookies "%FF_COOKIES_FILE%""
)
if not defined COOKIE_ARG (
    if exist "%~dp0cookies.txt" set "COOKIE_ARG=--cookies "%~dp0cookies.txt""
)

python youtube_train.py %COOKIE_ARG% --harvest-only --max-videos 4 --clip-seconds 45 --segments-per-video 3 --max-stored-frames 480
if errorlevel 1 exit /b %errorlevel%

git add -A -- training_data/youtube/ training_data/auto_live/ >nul 2>&1
git diff --cached --quiet
if %ERRORLEVEL% NEQ 0 (
    git commit -m "chore(data): auto-harvested gameplay frames for cloud training"
    git pull --rebase origin main
    git push origin main
)
