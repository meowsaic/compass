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
rem 结束仍在占用 8765 的旧 Web 进程，避免继续服务旧代码/旧路由
for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":8765 " ^| findstr "LISTENING"') do (
  taskkill /F /PID %%a >nul 2>&1
)
timeout /t 1 /nobreak >nul
python -m compass web
pause
