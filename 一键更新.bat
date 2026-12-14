@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1

echo ==========================================
echo   Personal Investment Compass
echo ==========================================
echo.

python -m compass all
if errorlevel 1 (
  echo.
  echo Update failed. Check the output above.
  pause
  exit /b 1
)

echo.
echo Opening local Web Workbench...
python -m compass web
pause
