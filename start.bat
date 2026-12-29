@echo off
setlocal EnableExtensions
cd /d "%~dp0"

rem ============================================================
rem  Z-Image-Turbo one-click launcher
rem  Double-click this file. First run installs deps + models.
rem ============================================================
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "HF_ENDPOINT=https://hf-mirror.com"
set "PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple"
set "GRADIO_ANALYTICS_ENABLED=False"
set "MODELSCOPE_CACHE=%CD%\.cache\modelscope"
title Z-Image-Turbo Local WebUI

set "PY=%CD%\.venv\Scripts\python.exe"

if not exist "%PY%" (
    echo [1/3] First run: setting up Python environment, please wait ...
    call scripts\setup.bat
    if errorlevel 1 goto :error
)

"%PY%" -c "import torch, diffusers, transformers, gradio, gguf, bitsandbytes, modelscope" >nul 2>nul
if errorlevel 1 (
    echo [1/3] Python environment is incomplete, repairing ...
    call scripts\setup.bat
    if errorlevel 1 goto :error
)

set "NEED_DOWNLOAD=0"
if not exist "models\Z-Image-Turbo\vae\diffusion_pytorch_model.safetensors" set "NEED_DOWNLOAD=1"
if not exist "models\Z-Image-Turbo\text_encoder\model-00003-of-00003.safetensors" set "NEED_DOWNLOAD=1"
if not exist "models\Z-Image-Turbo\transformer\config.json" set "NEED_DOWNLOAD=1"
if not exist "models\controlnet\Z-Image-Turbo-Fun-Controlnet-Union\diffusion_pytorch_model.safetensors" set "NEED_DOWNLOAD=1"
if defined ZIMAGE_GGUF goto :skip_gguf_check
if not exist "models\gguf\z-image-turbo-Q6_K.gguf" set "NEED_DOWNLOAD=1"
:skip_gguf_check
if "%NEED_DOWNLOAD%"=="1" (
    echo [2/3] First run: downloading model files from ModelScope, please wait ...
    "%PY%" scripts\download_models.py
    if errorlevel 1 goto :error
)

echo [3/3] Starting Z-Image-Turbo WebUI. Keep this window open while generating.
echo       The browser will open automatically. Press Ctrl+C to stop.
"%PY%" app.py %*
if errorlevel 1 goto :error
exit /b 0

:error
echo.
echo [ERROR] Startup failed. Check the messages above.
pause
exit /b 1
