@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -c "import sys" >nul 2>&1
  if not errorlevel 1 goto ready
)
if exist ".venv\Lib\site-packages\mediapipe" if exist "%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" (
  "%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" run.py
  goto done
)
if not exist ".asl-env\Scripts\python.exe" (
  py -3.12 -m venv .asl-env || goto failed
)
".asl-env\Scripts\python.exe" -m pip install -r requirements.txt || goto failed
".asl-env\Scripts\python.exe" run.py
goto done
:ready
".venv\Scripts\python.exe" run.py
:done
if errorlevel 1 goto failed
exit /b 0
:failed
echo Check Python 3.12 and the error above.
pause
exit /b 1
