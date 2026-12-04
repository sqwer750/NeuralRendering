@echo off
setlocal
if "%~1"=="" (echo Usage: RunV14Performance.cmd NEW_OUTPUT_DIRECTORY& exit /b 1)
"%~dp0output\v14\demo_player\NeuralShadowV14.exe" -force-d3d11 -screen-fullscreen 0 -assetPresented "%~f1"
exit /b %errorlevel%
