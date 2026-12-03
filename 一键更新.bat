@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
echo ==========================================
echo   Personal Investment Compass - Update
echo ==========================================
echo.

python -X utf8 invest_system\run.py update
if errorlevel 1 (
  echo.
  echo Update failed. Check the error above.
  pause
  exit /b 1
)

echo.
echo Opening dashboard...
set "DASH="
for %%F in ("%~dp0*.html") do (
  findstr /m /c:"renderSector" "%%~fF" >nul 2>&1 && set "DASH=%%~fF"
)
if defined DASH (
  start "" "%DASH%"
) else (
  echo Dashboard HTML not found.
  pause
  exit /b 1
)
echo.
echo Done. Double-click this file again next quarter to update.
pause
