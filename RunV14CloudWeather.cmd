@echo off
setlocal
set "SHADOW_PLAYER=%~dp0neural_shadow\releases\v14_cloudweather_player\CloudWeatherV14.exe"
if not exist "%SHADOW_PLAYER%" (
  echo Keep the complete frozen CloudWeather V14 player directory.
  exit /b 1
)
start "" "%SHADOW_PLAYER%" -force-d3d11 -screen-fullscreen 0
