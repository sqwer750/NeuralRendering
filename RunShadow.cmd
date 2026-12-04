@echo off
setlocal
pushd "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Prepare the Python environment described in neural_shadow\docs\reproduction.md.
  exit /b 1
)
".venv\Scripts\python.exe" -B -m neural_shadow.v14 %*
set "SHADOW_EXIT=%ERRORLEVEL%"
popd
exit /b %SHADOW_EXIT%
