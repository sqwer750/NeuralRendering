@echo off
setlocal
set "SHADOW_PLAYER=%~dp0neural_shadow\releases\v3_player\ShadowV3.exe"
if not exist "%SHADOW_PLAYER%" (
  echo Keep the complete V3 player directory.
  exit /b 1
)
start "" "%SHADOW_PLAYER%" -force-d3d11 -screen-fullscreen 0
