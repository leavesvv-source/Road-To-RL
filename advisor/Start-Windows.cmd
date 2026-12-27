@echo off
cd /d "%~dp0"
chcp 65001 >nul
if not exist "runtime\python.exe" (
    echo Please unpack the whole zip file into a folder first, then run this file from that folder.
    pause
    exit /b 1
)
"runtime\python.exe" -I -B -u -X utf8 "app\start.py" %*
set "rc=%errorlevel%"
if not "%rc%"=="0" (
    echo Advisor stopped with error %rc%. See details above.
    pause
)
exit /b %rc%
