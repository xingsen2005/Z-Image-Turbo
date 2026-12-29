@echo off
setlocal EnableExtensions
cd /d "%~dp0.."

rem ============================================================
rem  Z-Image-Turbo local environment setup (Windows, Python 3.12)
rem  Mirrors: NJU for PyTorch cu128, Tsinghua TUNA for PyPI
rem ============================================================
set "PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "TORCH_WHEEL=https://mirrors.nju.edu.cn/pytorch/whl/cu128/torch-2.11.0%%2Bcu128-cp312-cp312-win_amd64.whl"

echo [setup] Project directory: %CD%
where py >nul 2>nul
if errorlevel 1 goto :no_py312
py -3.12 -c "import sys" >nul 2>nul
if errorlevel 1 goto :no_py312

if not exist ".venv\Scripts\python.exe" (
    echo [setup] Creating Python 3.12 virtual environment .venv ...
    py -3.12 -m venv .venv
    if errorlevel 1 exit /b 1
)
set "PY=%CD%\.venv\Scripts\python.exe"

echo [setup] Upgrading pip from Tsinghua mirror ...
"%PY%" -m pip install --upgrade pip -i %PIP_INDEX_URL%
if errorlevel 1 exit /b 1

echo [setup] Installing PyTorch 2.11.0+cu128 from NJU mirror ...
"%PY%" -m pip install "torch @ %TORCH_WHEEL%" -i %PIP_INDEX_URL%
if errorlevel 1 exit /b 1

echo [setup] Installing diffusers / transformers / Gradio from Tsinghua mirror ...
"%PY%" -m pip install -r requirements.txt -i %PIP_INDEX_URL%
if errorlevel 1 exit /b 1

echo [setup] Verifying CUDA ...
"%PY%" -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'; print('[setup] CUDA ready:', torch.cuda.get_device_name(0))"
if errorlevel 1 exit /b 1

echo [setup] Environment is ready.
exit /b 0

:no_py312
echo [setup] Python 3.12 was not found. Please install 64-bit Python 3.12 and check "py -3.12 --version".
exit /b 1
