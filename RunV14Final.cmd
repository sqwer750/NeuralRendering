@echo off
setlocal
set "SHADOW_PLAYER=%~dp0output\v14\demo_player\NeuralShadowV14.exe"
if not exist "%SHADOW_PLAYER%" (
  echo Build the current V14 demo as described in neural_shadow\docs\reproduction.md.
  exit /b 1
)
start "" "%SHADOW_PLAYER%" -force-d3d11 -screen-fullscreen 0
