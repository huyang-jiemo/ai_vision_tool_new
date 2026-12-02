@echo off
REM Windows 开发模式一键
cd /d %~dp0

REM 运行时依赖固定 numpy<2.0：优先 Python 3.11，避免默认 Python 3.13+
REM 在 pip 安装阶段找不到 numpy 1.x wheel。
set "PY=python"
py -3.11 --version >nul 2>&1 && set "PY=py -3.11"
%PY% -m venv .venv
call .venv\Scripts\activate.bat
pip install -q -r requirements.txt -r requirements-build.txt
python models/download_models.py || REM 模型已存在则跳过
python app.py
