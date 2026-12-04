@echo off
setlocal
if "%~1"=="" (echo Pass the Visual Studio root as argument 1.& exit /b 1)
if "%~2"=="" (echo Pass the Unity Editor root as argument 2.& exit /b 1)
call "%~1\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
if not exist "%~dp0..\..\tmp\native" mkdir "%~dp0..\..\tmp\native"
cl /nologo /utf-8 /LD /MT /O2 /EHsc /I "%~2\Data\PluginAPI" "%~dp0camera_gpu_timer.cpp" /Fo:"%~dp0..\..\tmp\native\camera_gpu_timer.obj" /Fe:"%~dp0..\..\NeuralRendering\Assets\NeuralShadow\Plugins\x86_64\NeuralShadowGpuTimer.dll" /link /IMPLIB:"%~dp0..\..\tmp\native\camera_gpu_timer.lib"
exit /b %errorlevel%
